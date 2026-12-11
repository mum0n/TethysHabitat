"""
    types.jl

Core records of TethysHabitat: capture observations, the spatial domain, the
covariate stack, model specifications, and run configuration.
"""

# ==============================================================================
# Captures
# ==============================================================================

"""
    CaptureRecord

One animal capture or survey observation.

# Fields
- `lon::Float64`, `lat::Float64`: position in degrees East/North.
- `time::DateTime`: when the capture occurred.
- `count::Int`: number of animals captured (or positive trials for presence).
- `effort::Float64`: sampling effort associated with the record, in units
  chosen by the survey (tow-hours, trap-days, ...). Must be positive.
- `species::String`: optional taxon label.
"""
struct CaptureRecord
    lon::Float64
    lat::Float64
    time::DateTime
    count::Int
    effort::Float64
    species::String

    function CaptureRecord(lon::Real, lat::Real, time::DateTime,
                           count::Integer, effort::Real,
                           species::AbstractString)
        count >= 0 || throw(ArgumentError("Capture count must be non-negative; got $(count)."))
        effort > 0 || throw(ArgumentError("Effort must be positive; got $(effort)."))
        return new(Float64(lon), Float64(lat), time, Int(count), Float64(effort),
                   String(species))
    end
end

"""
    CaptureRecord(lon, lat, time; count = 1, effort = 1.0, species = "") -> CaptureRecord

Keyword form of the constructor.
"""
CaptureRecord(lon::Real, lat::Real, time::DateTime;
              count::Integer = 1, effort::Real = 1.0,
              species::AbstractString = "") =
    CaptureRecord(lon, lat, time, count, effort, species)

"""
    CaptureRecord(lon, lat, year, month, day; kwargs...) -> CaptureRecord

Convenience constructor from calendar components.
"""
CaptureRecord(lon::Real, lat::Real, year::Integer, month::Integer, day::Integer;
              kwargs...) =
    CaptureRecord(lon, lat, DateTime(year, month, day); kwargs...)

"""
    CAPTURE_COLUMNS

Canonical capture table columns: `lon`, `lat`, `time`, `count`, `effort`,
`species`.
"""
const CAPTURE_COLUMNS = (:lon, :lat, :time, :count, :effort, :species)

"""
    capture_table(records) -> DataFrame

Tabular form of a capture record collection.
"""
function capture_table(records)
    return DataFrame(
        lon = [r.lon for r in records],
        lat = [r.lat for r in records],
        time = [r.time for r in records],
        count = [r.count for r in records],
        effort = [r.effort for r in records],
        species = [r.species for r in records],
    )
end

"""
    _parse_datetime(value) -> DateTime

Coerce a capture time: `DateTime`/`Date` pass through, ISO strings are parsed.
Anything else raises with the offending value.
"""
function _parse_datetime(value)
    value isa DateTime && return value
    value isa Date && return DateTime(value)
    if value isa AbstractString
        text = strip(value)
        parsed = tryparse(DateTime, text)
        parsed === nothing || return parsed
    end
    throw(ArgumentError(
        "Cannot parse capture time $(repr(value)); expected a DateTime, Date, " *
        "or ISO-8601 string."))
end

"""
    validate_captures(df) -> DataFrame

Normalize a capture table to `CAPTURE_COLUMNS`.

`lon`, `lat`, and either `time` or `year`/`month`/`day` are required; `count`
defaults to 1, `effort` to 1.0, and `species` to the empty string. A textual
`time` column is parsed as ISO-8601. Rows with a non-finite coordinate, a
negative count, or non-positive effort raise with their row index rather than
being dropped.
"""
function validate_captures(df::DataFrame)
    table = copy(df)
    for required in (:lon, :lat)
        hasproperty(table, required) || throw(ArgumentError(
            "Capture table is missing column $(required). Columns: $(names(table))."))
    end
    if !hasproperty(table, :time)
        hasproperty(table, :year) || throw(ArgumentError(
            "Capture table needs a time column or year/month/day columns."))
        month = hasproperty(table, :month) ? Int.(table.month) : fill(1, nrow(table))
        day = hasproperty(table, :day) ? Int.(table.day) : fill(1, nrow(table))
        table.time = [DateTime(Int(y), m, d)
                      for (y, m, d) in zip(table.year, month, day)]
    elseif !(eltype(table.time) <: DateTime)
        table.time = [_parse_datetime(v) for v in table.time]
    end
    hasproperty(table, :count) || (table.count = ones(Int, nrow(table)))
    hasproperty(table, :effort) || (table.effort = ones(Float64, nrow(table)))
    hasproperty(table, :species) || (table.species = fill("", nrow(table)))

    for (i, row) in enumerate(eachrow(table))
        isfinite(row.lon) && isfinite(row.lat) || throw(ArgumentError(
            "Capture row $(i) has a non-finite position ($(row.lon), $(row.lat))."))
        row.count >= 0 || throw(ArgumentError(
            "Capture row $(i) has a negative count $(row.count)."))
        row.effort > 0 || throw(ArgumentError(
            "Capture row $(i) has non-positive effort $(row.effort)."))
    end
    return select(table, collect(CAPTURE_COLUMNS))
end

"""
    read_captures(path; kwargs...) -> DataFrame

Read and validate a capture table from CSV.
"""
function read_captures(path::AbstractString; kwargs...)
    isfile(path) || throw(ArgumentError("Capture file does not exist: $(path)"))
    return validate_captures(CSV.read(path, DataFrame; kwargs...))
end

# ==============================================================================
# Spatial domain
# ==============================================================================

"""
    HabitatDomain

The spatio-temporal window a habitat model is evaluated over.

# Fields
- `region::BathyRegion`: `(lon_min, lon_max, lat_min, lat_max)`.
- `resolution_deg::Float64`: prediction grid spacing in degrees.
- `time_range::Union{Nothing, Tuple{DateTime, DateTime}}`: prediction dates;
  `nothing` yields a single static prediction.
- `time_step::Dates.Period`: spacing of prediction dates inside `time_range`.
"""
@kwdef struct HabitatDomain
    region::BathyRegion
    resolution_deg::Float64 = 1.0 / 60.0
    time_range::Union{Nothing, Tuple{DateTime, DateTime}} = nothing
    time_step::Dates.Period = Dates.Day(1)
end

"""
    domain_axes(domain) -> (lon, lat)

Prediction grid coordinates of a domain, through
`TethysBathy.region_axes`.
"""
domain_axes(domain::HabitatDomain) =
    region_axes(normalize_region(domain.region), domain.resolution_deg)

"""
    domain_times(domain) -> Vector{DateTime}

Prediction dates of a domain: an empty vector for a static domain, otherwise
the inclusive range from `time_range` at `time_step`.
"""
function domain_times(domain::HabitatDomain)
    domain.time_range === nothing && return DateTime[]
    start_time, stop_time = domain.time_range
    start_time <= stop_time || throw(ArgumentError(
        "Domain time range is inverted: $(start_time) > $(stop_time)."))
    return collect(start_time:domain.time_step:stop_time)
end

# ==============================================================================
# Covariates
# ==============================================================================

"""
    AbstractCovariate

Supertype of habitat predictors: static layers (`StaticCovariate`) and
time-varying layers (`DynamicCovariate`).
"""
abstract type AbstractCovariate end

"""
    StaticCovariate

A predictor that does not vary in time.

# Fields
- `name::Symbol`
- `values::Matrix{Float64}`: `(lon, lat)` ordered field.
- `lon::Vector{Float64}`, `lat::Vector{Float64}`: ascending axes.
- `units::String`
"""
struct StaticCovariate <: AbstractCovariate
    name::Symbol
    values::Matrix{Float64}
    lon::Vector{Float64}
    lat::Vector{Float64}
    units::String

    function StaticCovariate(name::Symbol, values::AbstractMatrix,
                             lon::AbstractVector, lat::AbstractVector,
                             units::AbstractString = "")
        size(values) == (length(lon), length(lat)) || throw(ArgumentError(
            "Covariate $(name): field $(size(values)) does not match axes " *
            "($(length(lon)), $(length(lat)))."))
        issorted(lon) && issorted(lat) || throw(ArgumentError(
            "Covariate $(name): axes must be ascending."))
        return new(name, Float64.(values), Float64.(collect(lon)),
                   Float64.(collect(lat)), String(units))
    end
end

"""
    DynamicCovariate

A predictor that varies in time.

# Fields
- `name::Symbol`
- `values::Array{Float64, 3}`: `(lon, lat, time)` ordered field.
- `lon::Vector{Float64}`, `lat::Vector{Float64}`, `times::Vector{DateTime}`
- `units::String`
"""
struct DynamicCovariate <: AbstractCovariate
    name::Symbol
    values::Array{Float64, 3}
    lon::Vector{Float64}
    lat::Vector{Float64}
    times::Vector{DateTime}
    units::String

    function DynamicCovariate(name::Symbol, values::AbstractArray{<:Real, 3},
                              lon::AbstractVector, lat::AbstractVector,
                              times::AbstractVector{<:DateTime},
                              units::AbstractString = "")
        size(values) == (length(lon), length(lat), length(times)) ||
            throw(ArgumentError(
                "Covariate $(name): field $(size(values)) does not match axes " *
                "($(length(lon)), $(length(lat)), $(length(times)))."))
        issorted(lon) && issorted(lat) && issorted(times) || throw(ArgumentError(
            "Covariate $(name): axes must be ascending."))
        return new(name, Float64.(values), Float64.(collect(lon)),
                   Float64.(collect(lat)), collect(times), String(units))
    end
end

"""
    CovariateStack

The predictors available to a habitat model, split by their time dependence.

# Fields
- `static::Dict{Symbol, StaticCovariate}`
- `dynamic::Dict{Symbol, DynamicCovariate}`
"""
struct CovariateStack
    static::Dict{Symbol, StaticCovariate}
    dynamic::Dict{Symbol, DynamicCovariate}
end

CovariateStack() = CovariateStack(Dict{Symbol, StaticCovariate}(),
                                  Dict{Symbol, DynamicCovariate}())

"""
    covariate_names(stack) -> Vector{Symbol}

All predictor names, static first then dynamic, each group sorted.
"""
covariate_names(stack::CovariateStack) =
    vcat(sort!(collect(keys(stack.static)); by = string),
         sort!(collect(keys(stack.dynamic)); by = string))

"""
    has_covariate(stack, name) -> Bool

Whether a predictor is present in either group.
"""
has_covariate(stack::CovariateStack, name::Symbol) =
    haskey(stack.static, name) || haskey(stack.dynamic, name)

"""
    add_covariate!(stack, covariate) -> CovariateStack

Insert or replace a covariate in the stack in place and return it.
"""
function add_covariate!(stack::CovariateStack, covariate::StaticCovariate)
    stack.static[covariate.name] = covariate
    return stack
end
function add_covariate!(stack::CovariateStack, covariate::DynamicCovariate)
    stack.dynamic[covariate.name] = covariate
    return stack
end

# ==============================================================================
# Substrate classes
# ==============================================================================

"""
    SubstrateClass

Physical characteristics attributed to a seabed substrate class.

# Fields
- `name::Symbol`
- `hardness::Float64`: relative hardness in \$[0, 1]\$.
- `grain_size_mm::Float64`: characteristic grain diameter in millimetres.
- `phi::Float64`: Krumbein phi scale, \$\\phi = -\\log_2(d_{\\mathrm{mm}})\$.
"""
@kwdef struct SubstrateClass
    name::Symbol
    hardness::Float64
    grain_size_mm::Float64
    phi::Float64
end

"""
    SUBSTRATE_CLASSES

Declared substrate classes and their hardness and grain size. Classes are a
convention: a survey maps its own codes onto these names.
"""
const SUBSTRATE_CLASSES = Dict{Symbol, SubstrateClass}(
    :mud => SubstrateClass(name = :mud, hardness = 0.10, grain_size_mm = 0.06, phi = 4.0),
    :silt => SubstrateClass(name = :silt, hardness = 0.15, grain_size_mm = 0.02, phi = 5.6),
    :sand => SubstrateClass(name = :sand, hardness = 0.30, grain_size_mm = 0.50, phi = 1.0),
    :gravel => SubstrateClass(name = :gravel, hardness = 0.55, grain_size_mm = 8.0, phi = -3.0),
    :cobble => SubstrateClass(name = :cobble, hardness = 0.75, grain_size_mm = 100.0, phi = -6.6),
    :boulder => SubstrateClass(name = :boulder, hardness = 0.90, grain_size_mm = 500.0, phi = -9.0),
    :bedrock => SubstrateClass(name = :bedrock, hardness = 1.00, grain_size_mm = 1000.0, phi = -10.0),
)

"""
    substrate_characteristics(name) -> SubstrateClass

Look up a substrate class by name, raising with the declared classes when it
is unknown.
"""
function substrate_characteristics(name)
    key = Symbol(lowercase(string(name)))
    haskey(SUBSTRATE_CLASSES, key) || throw(ArgumentError(
        "Unknown substrate class $(repr(name)). Declared: " *
        join(sort!(string.(collect(keys(SUBSTRATE_CLASSES)))), ", ") * "."))
    return SUBSTRATE_CLASSES[key]
end

# ==============================================================================
# Model specification
# ==============================================================================

"""
    HabitatModelSpec

What model to fit.

# Fields
- `kind::Symbol`: `:glm`, `:bayes`, `:forest`, `:knn`, or `:user`.
- `family::Symbol`: `:binomial`, `:poisson`, or `:negative_binomial`
  (GLM and Bayes).
- `n_trees::Int`, `max_depth::Int`, `min_leaf::Int`, `mtry`: forest controls.
- `k::Int`: neighbours for `:knn`.
- `draws::Int`, `chains::Int`, `warmup::Int`, `prior_scale::Float64`:
  Bayesian sampling controls.
- `theta::Union{Nothing, Float64}`: fixed negative-binomial dispersion;
  `nothing` profiles it.
- `user_fit`, `user_predict`: closures for `:user`.
- `name::String`: free label stored with the fitted model.
"""
@kwdef struct HabitatModelSpec
    kind::Symbol = :glm
    family::Symbol = :binomial
    n_trees::Int = 100
    max_depth::Int = 8
    min_leaf::Int = 5
    mtry::Union{Nothing, Int} = nothing
    k::Int = 10
    draws::Int = 500
    chains::Int = 2
    warmup::Int = 250
    prior_scale::Float64 = 5.0
    theta::Union{Nothing, Float64} = nothing
    user_fit::Union{Nothing, Function} = nothing
    user_predict::Union{Nothing, Function} = nothing
    name::String = ""
end

const HABITAT_MODEL_KINDS = (:glm, :bayes, :forest, :knn, :user, :areal_bayes)
const HABITAT_FAMILIES = (:binomial, :poisson, :negative_binomial)

"""
    validate_model_spec(spec) -> HabitatModelSpec

Check the model specification and return it. Unknown kinds or families,
non-positive sampling or forest sizes, and a `:user` spec without both
closures are errors.
"""
function validate_model_spec(spec::HabitatModelSpec)
    spec.kind in HABITAT_MODEL_KINDS || throw(ArgumentError(
        "Unknown model kind $(repr(spec.kind)). Accepted: " *
        join(HABITAT_MODEL_KINDS, ", ") * "."))
    spec.family in HABITAT_FAMILIES || throw(ArgumentError(
        "Unknown model family $(repr(spec.family)). Accepted: " *
        join(HABITAT_FAMILIES, ", ") * "."))
    spec.kind === :user && (spec.user_fit === nothing || spec.user_predict === nothing) &&
        throw(ArgumentError(
            "A :user model needs both user_fit and user_predict closures."))
    spec.kind === :forest && (spec.n_trees < 1 || spec.max_depth < 1 || spec.min_leaf < 1) &&
        throw(ArgumentError("Forest controls must be positive."))
    spec.kind === :knn && spec.k < 1 && throw(ArgumentError("k must be positive."))
    spec.kind === :bayes && (spec.draws < 1 || spec.chains < 1) &&
        throw(ArgumentError("Bayesian draws and chains must be positive."))
    return spec
end

# ==============================================================================
# Run configuration
# ==============================================================================

"""
    HabitatConfig

Settings for one habitat assimilation run.

# Fields
- `domain::HabitatDomain`: spatial and temporal window.
- `captures::String`: path to the capture CSV, empty when captures are passed
  directly.
- `covariates::Vector{Symbol}`: predictor names, in model order. Empty uses
  every covariate in the stack.
- `model::HabitatModelSpec`
- `key::Symbol`: repository key of the stored suitability product.
- `tier::Symbol`: lakehouse tier, one of `LAKEHOUSE_TIERS` spellings.
- `presence_threshold::Float64`: count above which a record is a presence for
  binomial fitting.
- `cv_folds::Int`: spatial block folds for evaluation; 0 disables it.
- `force::Bool`: refit and replace existing products.
- `area_method::Symbol`, `target_units::Int`, `time_bin::Dates.Period`:
  discretization controls for areal-temporal models.
"""
@kwdef mutable struct HabitatConfig
    domain::HabitatDomain = HabitatDomain(region = (-64.0, -62.0, 43.0, 45.0))
    captures::String = ""
    covariates::Vector{Symbol} = Symbol[]
    model::HabitatModelSpec = HabitatModelSpec()
    key::Symbol = :habitat_suitability
    tier::Symbol = :derived
    presence_threshold::Float64 = 0.0
    cv_folds::Int = 5
    force::Bool = false
    area_method::Symbol = :hexagonal
    target_units::Int = 20
    time_bin::Dates.Period = Dates.Month(1)
end

"""
    validate_config(config) -> HabitatConfig

Check domain, model, and evaluation settings. Raises on a degenerate region, a
non-positive resolution, an unknown tier, or a negative presence threshold.
"""
function validate_config(config::HabitatConfig)
    normalize_region(config.domain.region)
    domain_axes(config.domain)
    config.domain.resolution_deg > 0 || throw(ArgumentError(
        "Domain resolution must be positive; got $(config.domain.resolution_deg)."))
    if config.domain.time_range !== nothing
        first(config.domain.time_range) <= last(config.domain.time_range) ||
            throw(ArgumentError("Domain time range is inverted."))
    end
    validate_model_spec(config.model)
    resolve_tier(config.tier)
    config.presence_threshold >= 0.0 || throw(ArgumentError(
        "presence_threshold must be non-negative; got $(config.presence_threshold)."))
    config.cv_folds >= 0 || throw(ArgumentError(
        "cv_folds must be non-negative; got $(config.cv_folds)."))
    return config
end
