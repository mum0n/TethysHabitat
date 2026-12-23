"""
    hsi.jl

The Habitat Suitability Index (HSI) series: the probability metric of the
ocean bottom produced by habitat models and consumed by movement, drift, and
individual-based projects.

This file is the canonical representation, repository access, and legacy
conversion layer. An HSI bundle is a `(unit, step, draw)` array with unit
identifiers and calendar steps; older projects stored the same content as
JLD2, Zarr, Arrow, or RDS files.
"""

# ==============================================================================
# Series type
# ==============================================================================

"""
    HSISeries

Habitat suitability over areal units and time, with posterior draws.

# Fields
- `values::Array{Float64, 3}`: `(unit, step, draw)`; a single draw is kept as
  a length-1 third dimension.
- `unit_ids::Vector{Int}`: areal unit identifiers, one per first dimension.
- `years::Vector{Int}`: calendar year of each step (empty when unknown).
- `steps::Vector{DateTime}`: date label of each step.
- `attrs::Dict{String, Any}`: provenance (source path, converter, notes).
"""
struct HSISeries
    values::Array{Float64, 3}
    unit_ids::Vector{Int}
    years::Vector{Int}
    steps::Vector{DateTime}
    attrs::Dict{String, Any}
end

n_units(series::HSISeries) = size(series.values, 1)
n_steps(series::HSISeries) = size(series.values, 2)
n_draws(series::HSISeries) = size(series.values, 3)

"""
    hsi_series(values, unit_ids; years = nothing, steps = nothing,
               attrs = Dict{String, Any}(), allow_out_of_range = false) -> HSISeries

Construct and validate an HSI series from a `(unit, step)` matrix or a
`(unit, step, draw)` array.

HSI is a probability metric, so finite values must lie in \$[0, 1]\$; values
outside raise unless `allow_out_of_range` is set (legacy conversion only).
When `years` is supplied, steps without explicit dates are labelled January 1
of each year; otherwise they are consecutive days from 1970.
"""
function hsi_series(values::AbstractArray{<:Real}, unit_ids::AbstractVector{<:Integer};
                    years = nothing, steps = nothing,
                    attrs = Dict{String, Any}(),
                    allow_out_of_range::Bool = false)
    array = Float64.(values)
    ndims(array) == 2 &&
        (array = reshape(array, size(array, 1), size(array, 2), 1))
    ndims(array) == 3 || throw(ArgumentError(
        "HSI values must be (unit, step) or (unit, step, draw); got $(ndims(array)) dimensions."))
    size(array, 1) == length(unit_ids) || throw(ArgumentError(
        "HSI has $(size(array, 1)) units but $(length(unit_ids)) identifiers."))

    n_t = size(array, 2)
    year_vector = years === nothing ? Int[] : Int.(collect(years))
    !isempty(year_vector) && length(year_vector) != n_t && throw(ArgumentError(
        "years has $(length(year_vector)) entries for $(n_t) steps."))
    step_vector = if steps !== nothing
        DateTime.(collect(steps))
    elseif !isempty(year_vector)
        [DateTime(y, 1, 1) for y in year_vector]
    else
        [DateTime(1970, 1, 1) + Day(k - 1) for k in 1:n_t]
    end
    length(step_vector) == n_t || throw(ArgumentError(
        "steps has $(length(step_vector)) entries for $(n_t) steps."))

    finite = filter(isfinite, vec(array))
    if !allow_out_of_range
        outside = count(v -> v < 0.0 || v > 1.0, finite)
        outside == 0 || throw(ArgumentError(
            "HSI is a probability metric in [0, 1]; $(outside) finite values lie " *
            "outside. Pass allow_out_of_range = true only when converting legacy data."))
    end

    metadata = Dict{String, Any}()
    for (k, v) in attrs
        metadata[String(k)] = v
    end
    return HSISeries(array, Int.(collect(unit_ids)), year_vector, step_vector,
                     metadata)
end

"""
    hsi_mean(series) -> Matrix{Float64}

Posterior mean HSI, `(unit, step)`.
"""
hsi_mean(series::HSISeries) =
    dropdims(mean(series.values; dims = 3), dims = 3)

"""
    hsi_sd(series) -> Matrix{Float64}

Posterior standard deviation HSI, `(unit, step)`.
"""
hsi_sd(series::HSISeries) =
    dropdims(std(series.values; dims = 3), dims = 3)

# ==============================================================================
# Dataset representation
# ==============================================================================

"""
    hsi_dataset(series; varname = "hsi") -> TethysDataset

Package an HSI series as a Tethys dataset over `:unit`, `:step`, and `:draw`
axes. Unit coordinates are the identifiers, step coordinates are seconds since
1970, and the ISO step dates plus calendar years are stored as attributes.
"""
function hsi_dataset(series::HSISeries; varname::AbstractString = "hsi")
    crs = CoordinateSystem()
    d_unit = Dimension(name = :unit, size = n_units(series),
                       coords = Float64.(series.unit_ids),
                       standard_name = "spatial unit id")
    d_step = Dimension(name = :step, size = n_steps(series),
                       coords = epoch_seconds.(series.steps),
                       units = "seconds since 1970-01-01",
                       dim_type = DIM_TEMPORAL)
    d_draw = Dimension(name = :draw, size = n_draws(series),
                       coords = Float64.(1:n_draws(series)),
                       dim_type = DIM_PARAMETRIC)
    attrs = Dict{String, Any}(
        "long_name" => "Habitat Suitability Index",
        "units" => "probability",
        "time_iso" => join(string.(series.steps), ","),
    )
    !isempty(series.years) && (attrs["years"] = series.years)
    for (k, v) in series.attrs
        haskey(attrs, k) || (attrs[k] = v)
    end
    return TethysDataset(
        variables = Dict{String, TethysArray}(
            String(varname) => TethysArray(series.values, (d_unit, d_step, d_draw),
                                          crs, Dict{String, Any}("units" => "probability"))),
        coords = Dict{Symbol, TethysArray}(
            :unit => TethysArray(Float64.(series.unit_ids); dims = [d_unit]),
            :step => TethysArray(epoch_seconds.(series.steps); dims = [d_step]),
            :draw => TethysArray(Float64.(1:n_draws(series)); dims = [d_draw]),
        ),
        dims = Dict{Symbol, Dimension}(:unit => d_unit, :step => d_step,
                                       :draw => d_draw),
        crs = crs,
        attrs = attrs,
    )
end

"""
    _series_layout(dims) -> (unit, step, draw)

Positions of the unit, step (time), and draw axes in a variable's dimensions,
resolved by canonical dimension name.
"""
function _series_layout(dims)
    names = [Tethys.standardize_dimension_name(d.name) for d in dims]
    find_position(candidates) = findfirst(n -> n in candidates, names)
    unit = find_position((:unit, :units, :auid, :auids, :polygon, :site))
    step = find_position((:step, :month, :time, :date, :year))
    unit === nothing && throw(ArgumentError(
        "HSI variable has no unit axis; dimensions are $(names)."))
    step === nothing && throw(ArgumentError(
        "HSI variable has no time axis; dimensions are $(names)."))
    draw = find_position((:draw, :draws, :sim, :sims, :iteration, :sample))
    if draw === nothing
        remaining = setdiff(1:length(names), (unit, step))
        draw = isempty(remaining) ? nothing : first(remaining)
    end
    draw === nothing && throw(ArgumentError(
        "HSI variable has no draw axis; dimensions are $(names)."))
    return (unit = unit, step = step, draw = draw)
end

"""
    hsi_series(ds::TethysDataset; hsi_key = "hsi") -> HSISeries

Reconstruct a series from a Tethys dataset, accepting the legacy value names
`sims` and `predictions`. Dimensions are reordered to `(unit, step, draw)`;
unit identifiers come from the `:unit` coordinate (or 1-based indices), step
dates from a time coordinate when present, and years from the `years`
attribute.
"""
function hsi_series(ds::TethysDataset; hsi_key::AbstractString = "hsi")
    value_name = hsi_key
    if !haskey(ds.variables, value_name)
        for candidate in ("sims", "predictions")
            haskey(ds.variables, candidate) && (value_name = candidate; break)
        end
    end
    haskey(ds.variables, value_name) || throw(ArgumentError(
        "Dataset has none of hsi, sims, predictions. Declared: $(dataset_variables(ds))."))
    variable = ds.variables[value_name]
    layout = _series_layout(variable.dims)
    permutation = (layout.unit, layout.step, layout.draw)
    values = permutedims(Array(variable.data), permutation)

    unit_dim = variable.dims[layout.unit]
    unit_ids = unit_dim.coords === nothing ?
        collect(1:size(values, 1)) : Int.(round.(collect(unit_dim.coords)))
    years = let y = get(ds.attrs, "years", nothing)
        y === nothing ? Int[] : Int.(collect(y))
    end
    step_dim = variable.dims[layout.step]
    steps = if step_dim.coords !== nothing && step_dim.units !== nothing &&
               occursin("1970", String(step_dim.units))
        [DateTime(1970, 1, 1) + Millisecond(round(Int, 1000 * s))
         for s in step_dim.coords]
    elseif !isempty(years)
        [DateTime(y, 1, 1) for y in years]
    else
        nothing
    end
    return hsi_series(values, unit_ids; years = years, steps = steps,
                      allow_out_of_range = true, attrs = Dict(ds.attrs))
end

# ==============================================================================
# Repository access
# ==============================================================================

"""
    store_hsi!(repo, series; key = :hsi_series, tier = :derived,
               priority = 1000) -> BathyProduct

Store an HSI series in the habitat repository.
"""
function store_hsi!(repo::HabitatRepository, series::HSISeries;
                    key::Symbol = :hsi_series, tier = :derived,
                    priority::Int = 1000)
    data = hsi_dataset(series)
    meta = BathyProductMeta(
        key = key, source = :habitat_model, kind = :hsi, tier = resolve_tier(tier),
        variables = dataset_variables(data), region = (0.0, 0.0, 0.0, 0.0),
        resolution_deg = nothing, vertical_datum = "not applicable",
        provider = "TethysHabitat.jl", license = "See contributing data sources",
        attrs = Dict{String, Any}(
            "notes" => "Habitat Suitability Index series (unit x step x draw).",
            "n_units" => n_units(series), "n_steps" => n_steps(series),
            "n_draws" => n_draws(series),
        ),
    )
    return store_product!(repo, BathyProduct(meta, data); overwrite = true,
                          priority = priority)
end

"""
    load_hsi(repo; key = :hsi_series) -> HSISeries

Load an HSI series from the habitat repository.
"""
load_hsi(repo::HabitatRepository; key::Symbol = :hsi_series) =
    hsi_series(load_product(repo, key).data)

# Temporary bridge while `lakehouse/TethysHabitat` is unpopulated: locate an
# existing Zarr HSI bundle in the sibling workspace so consumers such as
# TethysPath can proceed until TethysHabitat completes production runs.
function _bridge_hsi_entry(key::Symbol)
    key === :hsi_series || return nothing
    pkg_root = Base.pkgdir(@__MODULE__)
    candidates = String[
        joinpath(Tethys.lakehouse_dir("TethysPath"), "hsi.zarr"),
        joinpath(dirname(pkg_root), "TethysPath", "inputs", "hsi.zarr"),
    ]
    for path in candidates
        if ispath(path)
            return TethysClimateData.DatasetEntry(
                key = key,
                name = "HSI series (bridge)",
                variables = ["sims", "years", "auids"],
                source = "bridge",
                location = abspath(path),
                format = :zarr,
                tier = :modelled,
                producer = "TethysHabitat (bridge)",
            )
        end
    end
    return nothing
end

"""
    hsi_repository_product(repo = nothing; key = :hsi_series) -> Union{DatasetEntry, Nothing}

The catalog entry for a stored HSI series, or `nothing` when the repository
does not hold one. Consumers use it to decide between the canonical store and
a run-local file. When `repo` is omitted the habitat store is opened
read-only, so a query does not create it.

Until `lakehouse/TethysHabitat` holds a canonical `:hsi_series` product, an
omitted `repo` falls back to a temporary bridge `DatasetEntry` pointing to an
existing `hsi.zarr` bundle (`lakehouse/TethysPath/hsi.zarr` or
`TethysPath/inputs/hsi.zarr`) when present.
"""
function hsi_repository_product(repo = nothing; key::Symbol = :hsi_series)
    store = repo === nothing ?
        HabitatRepository(root = habitat_store_root(), create = false) : repo
    has_product(store, key) && return product_entry(store, key)
    return repo === nothing ? _bridge_hsi_entry(key) : nothing
end

# ==============================================================================
# Legacy bundles
# ==============================================================================

"""
    read_hsi_bundle(path; hsi_key = "hsi", years_key = "years",
                    auids_key = "auids") -> NamedTuple

Read a legacy HSI bundle from Zarr, Arrow, or a Tethys dataset at `path`.
Returns `(hsi, years, auids, attrs)` where `hsi` is `(unit, step, draw)`.

JLD2 bundles are rejected: they are no longer readable by the current Tethys
stack and must be converted once (`Tethys.read_data` on a JLD2-capable install,
or the RDS converter when the origin was R).
"""
function read_hsi_bundle(path::AbstractString;
                         hsi_key::AbstractString = "hsi",
                         years_key::AbstractString = "years",
                         auids_key::AbstractString = "auids")
    ispath(path) || throw(ArgumentError("HSI bundle not found: $(path)"))
    endswith(lowercase(path), ".jld2") && throw(ArgumentError(
        "Legacy .jld2 HSI bundles are no longer supported ($(path)). Convert " *
        "once to .zarr/.arrow with `Tethys.write_data`, or use " *
        "`convert_hsi_rds!` when the origin was an RDS file."))
    payload = Tethys.read_data(path)
    if payload isa TethysDataset
        series = hsi_series(payload; hsi_key = hsi_key)
        return (hsi = series.values, years = series.years,
                auids = series.unit_ids, attrs = series.attrs)
    end
    payload isa AbstractDict || throw(ArgumentError(
        "Unsupported HSI bundle type $(typeof(payload)) at $(path)."))
    value_key = if haskey(payload, hsi_key)
        hsi_key
    elseif haskey(payload, "sims")
        "sims"
    elseif haskey(payload, "predictions")
        "predictions"
    else
        hsi_key
    end
    hsi = Float64.(payload[value_key])
    years = haskey(payload, years_key) ? Int.(vec(payload[years_key])) : Int[]
    auids = haskey(payload, auids_key) ? Int.(vec(payload[auids_key])) :
        collect(1:size(hsi, 1))
    attrs = Dict{String, Any}("legacy_path" => abspath(path))
    return (hsi = hsi, years = years, auids = auids, attrs = attrs)
end

"""
    convert_hsi_bundle!(repo, path; key = :hsi_series) -> BathyProduct

Read a legacy Zarr/Arrow HSI bundle and store it in the habitat repository.
"""
function convert_hsi_bundle!(repo::HabitatRepository, path::AbstractString;
                             key::Symbol = :hsi_series)
    bundle = read_hsi_bundle(path)
    series = hsi_series(bundle.hsi, bundle.auids;
                        years = bundle.years, attrs = bundle.attrs,
                        allow_out_of_range = true)
    return store_hsi!(repo, series; key = key)
end

"""
    _rscript_executable(rscript) -> String

Resolve the Rscript command: the argument when given, else `\$RSCRIPT`, else
`Rscript` from `PATH`. Raises with guidance when none is executable.
"""
function _rscript_executable(rscript)
    candidate = rscript === nothing ?
        get(ENV, "RSCRIPT", "Rscript") : String(rscript)
    found = Sys.which(candidate)
    found === nothing && throw(ArgumentError(
        "Rscript was not found ($(candidate)). Set the RSCRIPT environment " *
        "variable to the full path of Rscript, or convert the RDS file with R " *
        "once (readRDS -> CSV/Arrow)."))
    return found
end

"""
    convert_hsi_rds!(repo, path; key = :hsi_series, rscript = nothing) -> BathyProduct

Convert an RDS HSI bundle through Rscript and store it in the habitat
repository.

The R object is expected to be a numeric array, or a list holding one of
`sims`, `hsi`, or `predictions` together with optional `years` and `auids`.
The R side writes a long table (`unit, step, draw, value`) that is read back
here. `rscript` defaults to `\$RSCRIPT`, then `Rscript` on `PATH`.
"""
function convert_hsi_rds!(repo::HabitatRepository, path::AbstractString;
                          key::Symbol = :hsi_series, rscript = nothing)
    isfile(path) || throw(ArgumentError("RDS file not found: $(path)"))
    executable = _rscript_executable(rscript)
    work = mktempdir()
    r_file = joinpath(work, "convert_hsi.R")
    r_path = replace(abspath(path), '\\' => '/')
    r_out = replace(abspath(work), '\\' => '/')
    write(r_file, """
x <- readRDS("$(r_path)")
out <- "$(r_out)"
emit <- function(name, v) {
  if (is.list(v)) {
    for (nm in names(v)) emit(paste0(name, "_", nm), v[[nm]])
  } else if (is.numeric(v) && (is.array(v) || is.vector(v))) {
    d <- dim(v)
    if (is.null(d)) { d <- length(v) }
    if (length(d) == 1) {
      write.csv(data.frame(index = seq_along(v), value = as.numeric(v)),
                file.path(out, paste0(name, ".csv")), row.names = FALSE)
    } else if (length(d) == 2) {
      grid <- expand.grid(unit = seq_len(d[1]), step = seq_len(d[2]))
      write.csv(data.frame(grid, value = as.numeric(v)),
                file.path(out, paste0(name, ".csv")), row.names = FALSE)
    } else if (length(d) >= 3) {
      grid <- expand.grid(unit = seq_len(d[1]), step = seq_len(d[2]),
                          draw = seq_len(d[3]))
      arr <- as.numeric(v)[seq_len(prod(d[1:3]))]
      write.csv(data.frame(grid, value = arr),
                file.path(out, paste0(name, ".csv")), row.names = FALSE)
    }
  }
}
emit("object", x)
""")
    run(`$(executable) --vanilla $(r_file)`)

    files = readdir(work; join = true)
    # Prefer the HSI value component; a list bundle also writes years/auids
    # tables whose names would otherwise match first alphabetically.
    value_file = nothing
    for preferred in ("sims", "hsi", "predictions")
        index = findfirst(f -> endswith(f, ".csv") &&
                               occursin(preferred, basename(f)), files)
        if index !== nothing
            value_file = index
            break
        end
    end
    value_file === nothing &&
        (value_file = findfirst(f -> endswith(f, ".csv"), files))
    value_file === nothing && throw(ArgumentError(
        "The RDS file produced no numeric HSI component. Inspect its structure " *
        "in R (str(readRDS(...))) and convert it to a numeric array or a list " *
        "with sims/hsi/predictions."))
    table = CSV.read(files[value_file], DataFrame)
    hasproperty(table, :value) || throw(ArgumentError(
        "Converted table has no value column: $(names(table))."))
    n_unit = hasproperty(table, :unit) ? maximum(table.unit) : 1
    n_step = hasproperty(table, :step) ? maximum(table.step) : 1
    n_draw = hasproperty(table, :draw) ? maximum(table.draw) : 1
    values = fill(NaN, n_unit, n_step, n_draw)
    for row in eachrow(table)
        u = hasproperty(row, :unit) ? Int(row.unit) : 1
        s = hasproperty(row, :step) ? Int(row.step) : 1
        d = hasproperty(row, :draw) ? Int(row.draw) : 1
        values[u, s, d] = Float64(row.value)
    end

    years = Int[]
    for f in files
        occursin("years", basename(f)) || continue
        table_y = CSV.read(f, DataFrame)
        hasproperty(table_y, :value) && (years = Int.(round.(table_y.value)); break)
    end
    series = hsi_series(values, collect(1:n_unit); years = years,
                        allow_out_of_range = true,
                        attrs = Dict{String, Any}("legacy_path" => abspath(path),
                                                  "converter" => "Rscript"))
    return store_hsi!(repo, series; key = key)
end

# ==============================================================================
# Suitability kernel
# ==============================================================================

"""
    habitat_suitability(temperature, depth; temp_pref_min = nothing,
                        temp_half = 5.0, temp_steepness = 1.0,
                        depth_opt = 200.0, depth_sigma = 100.0,
                        depth_min = 20.0, depth_max = Inf,
                        depth_taper_max = 40.0,
                        temp_zero_threshold = 10.0) -> Float64

Composite benthic Habitat Suitability Index,
\$\\mathrm{HSI}(T, z) = S_T(T)\\,S_z(z) \\in [0, 1]\$, the probability metric
shared by the movement, drift, and individual-based projects.

The thermal factor is a logistic
\$S_T = [1 + e^{k(T - T_{50})}]^{-1}\$ with a warm-side cosine taper to zero.
When `temp_pref_min` is given, a cold-side cosine taper to zero over two
degrees is added and the warm taper ends at
\$\\max(T_{50} + 0.1, T_{\\text{zero}})\$; otherwise the response is zero at
`temp_zero_threshold` directly.

The depth factor is Gaussian around `depth_opt` with `depth_sigma`, a shallow
cosine taper from `depth_min`, and -- when `depth_max` is finite -- a deep
cosine taper to zero at `depth_max`. With an open deep tail
(`depth_max = Inf`) the shallow taper spans
\$\\min(\\text{depth\\_taper\\_max}, \\max(1, z_{\\text{opt}} - z_{\\min}))\$.

`depth` is taken in absolute value. A product outside \$[0, 1]\$ raises.
"""
function habitat_suitability(temperature::Real, depth::Real;
                             temp_pref_min = nothing,
                             temp_half::Real = 5.0,
                             temp_steepness::Real = 1.0,
                             depth_opt::Real = 200.0,
                             depth_sigma::Real = 100.0,
                             depth_min::Real = 20.0,
                             depth_max::Real = Inf,
                             depth_taper_max::Real = 40.0,
                             temp_zero_threshold::Real = 10.0)::Float64
    T = Float64(temperature)
    z = abs(Float64(depth))
    t_half = Float64(temp_half)
    t_max = max(t_half + 0.1, Float64(temp_zero_threshold))
    t_min = temp_pref_min === nothing ? nothing : Float64(temp_pref_min)

    s_t = if (t_min !== nothing && T <= t_min - 2.0) || T >= t_max
        0.0
    elseif t_min !== nothing && T < t_min
        0.5 * (1.0 + cos(π * (t_min - T) / 2.0))
    else
        raw = 1.0 / (1.0 + exp(Float64(temp_steepness) * (T - t_half)))
        if T > t_half
            w = 0.5 * (1.0 + cos(π * (T - t_half) / (t_max - t_half)))
            raw * w
        else
            raw
        end
    end

    z_min = Float64(depth_min)
    z_max = Float64(depth_max)
    z_opt = Float64(depth_opt)
    s_z = if z <= z_min || z >= z_max
        0.0
    else
        g = exp(-0.5 * ((z - z_opt) / Float64(depth_sigma))^2)
        if isinf(z_max)
            taper = min(Float64(depth_taper_max), max(1.0, z_opt - z_min))
            w = z < z_min + taper ?
                0.5 * (1.0 - cos(π * (z - z_min) / taper)) : 1.0
            g * w
        else
            w = z < z_opt ?
                0.5 * (1.0 - cos(π * (z - z_min) / (z_opt - z_min))) :
                0.5 * (1.0 + cos(π * (z - z_opt) / (z_max - z_opt)))
            g * w
        end
    end

    value = s_t * s_z
    0.0 <= value <= 1.0 || error(
        "Analytical bounds violated in habitat_suitability: value $(value) " *
        "outside [0.0, 1.0]")
    return value
end

# ==============================================================================
# Temporal expansion
# ==============================================================================

"""
    interpolate_hsi(hsi_matrix, years, unit, decimal_year; ref_doy = 244.0) -> Float64

Linear interpolation of the annual HSI for spatial unit `unit` at continuous
time `decimal_year`, anchored at day of year `ref_doy`. Requires at least two
years and raises when the year is outside the series.
"""
function interpolate_hsi(
    hsi_2d::AbstractMatrix{Float64},
    years::AbstractVector{<:Integer},
    unit::Integer,
    decimal_year::Real;
    ref_doy::Real = 244.0,
)::Float64
    length(years) >= 2 || throw(ArgumentError(
        "HSI interpolation requires at least 2 years, got $(length(years))."))
    y_min = first(years)
    y_max = last(years)
    (y_min <= decimal_year < y_max + 1) || throw(DomainError(
        decimal_year,
        "Decimal year $(decimal_year) is outside HSI range [$(y_min), $(y_max + 1))."))
    t_off = (ref_doy - 1.0) / 365.25
    u = Float64(decimal_year) - t_off
    u <= y_min && return hsi_2d[unit, 1]
    u >= y_max && return hsi_2d[unit, length(years)]
    y1 = floor(Int, u)
    a = u - Float64(y1)
    t1 = y1 - y_min + 1
    t2 = t1 + 1
    return (1.0 - a) * hsi_2d[unit, t1] + a * hsi_2d[unit, t2]
end

"""
    monthly_hsi_matrix(hsi_mean, years; ref_doy = 244.0) -> (matrix, lookup)

Discretize multi-year spatial HSI surfaces onto a monthly grid (12 calendar
months per year, evaluated at mid-month, day 15). Returns the `(unit, month)`
matrix and a `(year, month) -> column` lookup.
"""
function monthly_hsi_matrix(
    hsi_mean::AbstractMatrix{Float64},
    years::AbstractVector{<:Integer};
    ref_doy::Real = 244.0,
)
    S, T = size(hsi_mean)
    T == length(years) || throw(ArgumentError(
        "hsi_mean has $(T) columns but years has length $(length(years))"))
    issorted(years) || throw(ArgumentError("years must be sorted ascending"))

    n_months = 12 * T
    matrix = Matrix{Float64}(undef, S, n_months)
    lookup = Dict{Tuple{Int, Int}, Int}()
    sizehint!(lookup, n_months)

    column = 0
    for year in years
        year_int = Int(year)
        n_days = Dates.isleapyear(year_int) ? 366.0 : 365.0
        for month in 1:12
            column += 1
            lookup[(year_int, month)] = column
            doy = Float64(Dates.dayofyear(Date(year_int, month, 15)))
            decimal = year_int + (doy - 1.0) / n_days
            for unit in 1:S
                matrix[unit, column] = interpolate_hsi(
                    hsi_mean, years, unit, decimal; ref_doy = ref_doy)
            end
        end
    end
    return matrix, lookup
end
