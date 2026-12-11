"""
    pipeline.jl

End-to-end habitat characterization: assemble the design matrix from captures
and covariates, fit the requested model, predict suitability over the domain,
evaluate it, and register the product in the habitat repository.
"""

"""
    _json_table(table::NamedTuple) -> String

Serialize a coefficient or metric table to a JSON object of columns.
"""
_json_table(table::NamedTuple) = JSON.json(
    Dict(string(k) => [v isa AbstractString ? v : string(v) for v in values]
         for (k, values) in pairs(table)))

"""
    assimilate_habitat(repo; captures = nothing, captures_path = nothing,
                       covariates, config, verbose = true) -> NamedTuple

Characterize habitat for a spatial domain from capture records.

Captures are given either as a `DataFrame` or as the path to a capture CSV
(exactly one of the two).

Steps:

1. Validate the capture table and configuration.
2. Build the design matrix by sampling every requested covariate at each
   capture position and time (log effort is an offset for count families).
3. Fit the model named by `config.model`.
4. Predict suitability over the domain grid and dates.
5. Score the fit on the training observations and, when `cv_folds >= 2`,
   with spatially blocked cross-validation.
6. Store the suitability field as a Tethys dataset at `config.key` and return
   `(product, model, prediction, metrics, cv, design)`.

The stored attributes carry the model kind, family, predictors, capture count,
training metrics, cross-validation summary, coefficient table, and creation
time as JSON records.
"""
function assimilate_habitat(
    repo::HabitatRepository;
    captures::Union{Nothing, DataFrame} = nothing,
    captures_path::Union{Nothing, AbstractString} = nothing,
    covariates::CovariateStack,
    config::HabitatConfig,
    verbose::Bool = true,
)
    if captures === nothing
        captures_path === nothing && throw(ArgumentError(
            "Pass captures or captures_path."))
        captures = read_captures(captures_path)
    elseif captures_path !== nothing
        throw(ArgumentError("Pass either captures or captures_path, not both."))
    end
    validate_config(config)
    if config.model.kind === :areal_bayes
        return assimilate_areal_habitat(
            repo; captures = captures, covariates = covariates,
            config = config, verbose = verbose)
    end
    table = validate_captures(captures)
    isempty(config.covariates) || _covariate_names(covariates, config.covariates)

    offset_requested = config.model.family !== :binomial
    intercept = !(config.model.kind in (:forest, :knn))
    design = design_matrix(
        table, covariates;
        covariates = config.covariates,
        intercept = intercept,
        family = config.model.family,
        presence_threshold = config.presence_threshold,
        offset = offset_requested,
    )
    verbose && println("TethysHabitat: $(length(design.y)) captures, " *
                       "$(length(design.names)) covariates " *
                       "($(join(string.(design.names), ", ")))")

    model = fit_habitat_model(
        config.model, design.X, design.y;
        names = design.names, offset = design.offset)
    verbose && println("TethysHabitat: fitted ", model_summary(model))

    prediction = predict_habitat(
        model, covariates, config.domain; covariates = design.names)
    training_predictions = if model isa GLMHabitatModel && model.offset_used
        predict_suitability(model, design.X, design.offset)
    else
        predict_suitability(model, design.X)
    end
    metrics = evaluate_predictions(
        design.y, training_predictions;
        family = config.model.family)

    cv = if config.cv_folds >= 2
        coords = hcat(Float64.(table.lon), Float64.(table.lat))
        try
            cross_validate(
                config.model, design.X, design.y;
                folds = config.cv_folds, coords = coords, names = design.names,
                offset = design.offset, family = config.model.family)
        catch err
            verbose && @warn "Cross-validation skipped: $(sprint(showerror, err))"
            nothing
        end
    else
        nothing
    end

    attrs = Dict{String, Any}(
        "title" => "Habitat suitability $(config.key)",
        "model_kind" => string(config.model.kind),
        "model_family" => string(config.model.family),
        "covariates" => join(string.(design.names), ","),
        "n_captures" => nrow(table),
        "capture_region" => join((minimum(table.lon), maximum(table.lon),
                                  minimum(table.lat), maximum(table.lat)), ","),
        "metrics" => _json_table(metrics),
        "cv_summary" => cv === nothing ? "" : _json_table(cv.mean),
        "coefficients" => _json_table(model_coefficients(model)),
        "created" => string(Dates.now()),
    )

    data = habitat_dataset(prediction; attrs = attrs)
    meta = BathyProductMeta(
        key = config.key, source = :habitat_model, kind = :gridded,
        tier = resolve_tier(config.tier), variables = ["suitability"],
        region = normalize_region(config.domain.region),
        resolution_deg = config.domain.resolution_deg,
        vertical_datum = "not applicable", provider = "TethysHabitat.jl",
        license = "See contributing data sources",
        derived_from = design.names,
        attrs = Dict{String, Any}(
            "notes" => "Habitat suitability from $(model_summary(model)).",
            "model_kind" => string(config.model.kind),
            "model_family" => string(config.model.family),
        ),
    )
    product = store_product!(repo, BathyProduct(meta, data);
                             overwrite = true, priority = 1000)
    verbose && println("TethysHabitat: stored $(config.key) at $(product.meta.location)")
    return (product = product, model = model, prediction = prediction,
            metrics = metrics, cv = cv, design = design)
end

"""
    _areal_prediction_dataset(prediction) -> TethysDataset

Package an areal-temporal prediction table as a Tethys dataset over a `:st`
axis: unit centroid coordinates, time in seconds since 1970, and the posterior
mean and interval of suitability.
"""
function _areal_prediction_dataset(prediction::DataFrame)
    n = nrow(prediction)
    axis_dim = Dimension(name = :st, size = n)
    crs = CoordinateSystem(crs = "EPSG:4326")
    column(name, values, units) = TethysArray(
        collect(values), (axis_dim,), crs, Dict{String, Any}("units" => units))
    variables = Dict{String, TethysArray}(
        "centroid_lon" => column(:centroid_lon, Float64.(prediction.lon), "degrees_east"),
        "centroid_lat" => column(:centroid_lat, Float64.(prediction.lat), "degrees_north"),
        "time_seconds" => column(:time_seconds, epoch_seconds.(prediction.time),
                                 "seconds since 1970-01-01"),
        "suitability_mean" => column(:suitability_mean, Float64.(prediction.mean), "probability"),
        "suitability_lower" => column(:suitability_lower, Float64.(prediction.lower), "probability"),
        "suitability_upper" => column(:suitability_upper, Float64.(prediction.upper), "probability"),
    )
    return TethysDataset(
        variables = variables,
        coords = Dict{Symbol, TethysArray}(),
        dims = Dict{Symbol, Dimension}(:st => axis_dim),
        crs = crs,
        attrs = Dict{String, Any}(
            "time_iso" => join(string.(sort!(unique(prediction.time))), ","),
            "long_name" => "Areal-temporal habitat suitability",
        ),
    )
end

"""
    assimilate_areal_habitat(repo; captures, covariates, config, draws = 300,
                             chains = 1, warmup = 200, prior_scale = 5.0,
                             rng = Random.default_rng(), verbose = true) -> NamedTuple

Characterize habitat on aggregated areal and temporal units with the
hierarchical Bayesian model of `fit_areal_temporal`.

Captures are discretized with `build_areal_temporal` (hexagonal units by
default, monthly time bins), the model is sampled through TethysBayes, and
the unit-time posterior summaries are stored as a Tethys dataset at
`config.key`. Returns `(product, model, prediction, data)`.
"""
function assimilate_areal_habitat(
    repo::HabitatRepository;
    captures::DataFrame,
    covariates::CovariateStack,
    config::HabitatConfig,
    draws::Int = 300,
    chains::Int = 1,
    warmup::Int = 200,
    prior_scale::Real = 5.0,
    rng::AbstractRNG = Random.default_rng(),
    verbose::Bool = true,
)
    validate_config(config)
    table = validate_captures(captures)
    data = build_areal_temporal(
        table, covariates;
        covariates = config.covariates,
        area_method = config.area_method,
        target_units = config.target_units,
        time_bin = config.time_bin,
    )
    verbose && println("TethysHabitat: $(nrow(data.cells)) occupied cells on " *
                       "$(data.S) areal units x $(data.T) time bins")
    model = fit_areal_temporal(
        data; family = config.model.family, draws = draws, chains = chains,
        warmup = warmup, prior_scale = prior_scale, rng = rng)
    prediction = predict_areal_temporal(model)
    dataset = _areal_prediction_dataset(prediction)
    region = normalize_region((
        minimum(table.lon), maximum(table.lon),
        minimum(table.lat), maximum(table.lat),
    ))
    meta = BathyProductMeta(
        key = config.key, source = :habitat_model, kind = :areal,
        tier = resolve_tier(config.tier), variables = dataset_variables(dataset),
        region = region, resolution_deg = config.domain.resolution_deg,
        vertical_datum = "not applicable", provider = "TethysHabitat.jl",
        license = "See contributing data sources",
        derived_from = data.covariate_names,
        attrs = Dict{String, Any}(
            "notes" => "Areal-temporal habitat suitability (BYM2 spatial, " *
                       "RW1 temporal, iid interaction).",
            "model_kind" => "areal_bayes",
            "model_family" => string(config.model.family),
            "n_spatial_units" => data.S,
            "n_time_bins" => data.T,
        ),
    )
    product = store_product!(repo, BathyProduct(meta, dataset);
                             overwrite = true, priority = 1000)
    verbose && println("TethysHabitat: stored $(config.key) at $(product.meta.location)")
    return (product = product, model = model, prediction = prediction, data = data)
end
