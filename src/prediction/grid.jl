"""
    grid.jl

Spatio-temporal prediction: evaluate a fitted habitat model over a
`HabitatDomain` and package the result as a Tethys dataset for storage.
"""

"""
    predict_habitat(model, stack, domain; covariates = Symbol[],
                    intercept = true, time_method = :nearest,
                    varname = "suitability") -> NamedTuple

Predict suitability over every cell of the domain and, when the domain has a
time range, every requested date.

Returns `(suitability, lon, lat, times, names)`: a `(lon, lat)` matrix for a
static domain or a `(lon, lat, time)` cube otherwise. Dynamic covariates
require a time range; there is no implicit "first time slice".
"""
function predict_habitat(model::AbstractHabitatModel, stack::CovariateStack,
                         domain::HabitatDomain;
                         covariates = Symbol[], intercept::Bool = true,
                         time_method::Symbol = :nearest,
                         varname::String = "suitability")
    lon, lat = domain_axes(domain)
    times = domain_times(domain)
    requested = isempty(covariates) ? model_covariates(model) : covariates
    names = _covariate_names(stack, requested)

    if isempty(times)
        dynamic = filter(n -> haskey(stack.dynamic, n), names)
        isempty(dynamic) || throw(ArgumentError(
            "Covariates $(dynamic) vary in time; give the domain a time_range."))
        matrix = prediction_matrix(stack, lon, lat, DateTime(1970, 1, 1), names;
                                   intercept = intercept, time_method = time_method)
        suitability = reshape(predict_suitability(model, matrix.X), matrix.shape)
        return (suitability = suitability, lon = lon, lat = lat,
                times = DateTime[], names = names)
    end

    cube = Array{Float64}(undef, length(lon), length(lat), length(times))
    for (k, instant) in enumerate(times)
        matrix = prediction_matrix(stack, lon, lat, instant, names;
                                   intercept = intercept, time_method = time_method)
        cube[:, :, k] = reshape(predict_suitability(model, matrix.X), matrix.shape)
    end
    return (suitability = cube, lon = lon, lat = lat, times = times, names = names)
end

"""
    epoch_seconds(time::DateTime) -> Float64

Seconds since 1970-01-01T00:00:00, the conventional numeric time coordinate.
"""
epoch_seconds(time::DateTime) = Dates.value(time - DateTime(1970, 1, 1)) / 1000.0

"""
    habitat_dataset(result; varname = "suitability", units = "probability",
                    attrs = Dict{String, Any}()) -> TethysDataset

Package a `predict_habitat` result as a `TethysDataset`: `elevation`-style
dims on `:lon`/`:lat` (plus `:time` for a cube) with one data variable. Time
coordinates are seconds since 1970 and the ISO dates are kept in the
`time_iso` attribute.
"""
function habitat_dataset(result;
                         varname::AbstractString = "suitability",
                         units::AbstractString = "probability",
                         attrs = Dict{String, Any}())
    lon = result.lon
    lat = result.lat
    times = result.times
    values = result.suitability
    crs = CoordinateSystem(crs = "EPSG:4326")
    d_lon = Dimension(name = :lon, size = length(lon), coords = collect(lon),
                      units = "degrees_east", dim_type = DIM_SPATIAL)
    d_lat = Dimension(name = :lat, size = length(lat), coords = collect(lat),
                      units = "degrees_north", dim_type = DIM_SPATIAL)
    dims = Dict{Symbol, Dimension}(:lon => d_lon, :lat => d_lat)
    coordinates = Dict{Symbol, TethysArray}(
        :lon => TethysArray(collect(lon); dims = [d_lon]),
        :lat => TethysArray(collect(lat); dims = [d_lat]),
    )
    variable_dims = Dimension[d_lon, d_lat]
    if !isempty(times)
        d_time = Dimension(
            name = :time, size = length(times),
            coords = collect(Float64, epoch_seconds.(times)),
            units = "seconds since 1970-01-01", dim_type = DIM_TEMPORAL)
        dims[:time] = d_time
        coordinates[:time] = TethysArray(collect(Float64, epoch_seconds.(times));
                                        dims = [d_time])
        push!(variable_dims, d_time)
    end
    merged = Dict{String, Any}("units" => String(units),
                               "long_name" => "Habitat suitability")
    isempty(times) || (merged["time_iso"] = join(string.(times), ","))
    for (k, v) in attrs
        merged[String(k)] = v
    end
    variable = TethysArray(Array(values), Tuple(variable_dims), crs,
                           Dict{String, Any}("units" => String(units)))
    return TethysDataset(
        variables = Dict{String, TethysArray}(String(varname) => variable),
        coords = coordinates,
        dims = dims,
        crs = crs,
        attrs = merged,
    )
end
