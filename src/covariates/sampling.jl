"""
    sampling.jl

Sampling covariates at observation points and on prediction grids, and
assembling the design matrices the models consume.
"""

# ==============================================================================
# Point sampling
# ==============================================================================

"""
    _interpolator(lon, lat, values)

Bilinear interpolator over a `(lon, lat)` field with flat extrapolation.
"""
function _interpolator(lon, lat, values)
    itp = Interpolations.interpolate(
        (collect(lon), collect(lat)), Float64.(values),
        Interpolations.Gridded(Interpolations.Linear()))
    return Interpolations.extrapolate(itp, Interpolations.Flat())
end

"""
    sample_covariate(cov::StaticCovariate, lon, lat) -> Float64

Bilinear value of a static covariate at one point.
"""
sample_covariate(cov::StaticCovariate, lon::Real, lat::Real) =
    Float64(_interpolator(cov.lon, cov.lat, cov.values)(Float64(lon), Float64(lat)))

"""
    _time_bracket(times, time) -> (i0, i1, weight)

Indices of the time slices bracketing `time` and the linear weight of the
second one. Outside the range the nearest slice is used with weight zero.
"""
function _time_bracket(times::Vector{DateTime}, time::DateTime)
    n = length(times)
    n == 1 && return (1, 1, 0.0)
    time <= times[1] && return (1, 1, 0.0)
    time >= times[n] && return (n, n, 0.0)
    i = searchsortedlast(times, time)
    span = Dates.value(times[i + 1] - times[i])
    weight = span == 0 ? 0.0 : Dates.value(time - times[i]) / span
    return (i, i + 1, weight)
end

"""
    sample_covariate(cov::DynamicCovariate, lon, lat, time;
                     method = :nearest) -> Float64

Sample a time-varying covariate at a point and instant. `method = :nearest`
takes the closest time slice; `:linear` interpolates between the two bracketing
slices and in space.
"""
function sample_covariate(cov::DynamicCovariate, lon::Real, lat::Real,
                          time::DateTime; method::Symbol = :nearest)
    method in (:nearest, :linear) || throw(ArgumentError(
        "Unknown temporal sampling method $(repr(method)). Accepted: :nearest, :linear."))
    i0, i1, weight = _time_bracket(cov.times, time)
    if method === :nearest || i0 == i1
        k = weight >= 0.5 ? i1 : i0
        return Float64(_interpolator(cov.lon, cov.lat,
                                     @view cov.values[:, :, k])(Float64(lon), Float64(lat)))
    end
    z0 = _interpolator(cov.lon, cov.lat, @view cov.values[:, :, i0])(Float64(lon), Float64(lat))
    z1 = _interpolator(cov.lon, cov.lat, @view cov.values[:, :, i1])(Float64(lon), Float64(lat))
    return Float64((1 - weight) * z0 + weight * z1)
end

"""
    _covariate_names(stack, requested) -> Vector{Symbol}

Resolve a requested predictor list against a stack. An empty request means
every covariate; an unknown name raises with the available names.
"""
function _covariate_names(stack::CovariateStack, requested)
    isempty(requested) && return covariate_names(stack)
    names = Symbol.(requested)
    for name in names
        has_covariate(stack, name) || throw(ArgumentError(
            "Covariate $(repr(name)) is not available. Available: " *
            join(covariate_names(stack), ", ") * "."))
    end
    return names
end

"""
    sample_stack(stack, lon, lat, time, names; method = :nearest) -> Vector{Float64}

One value per requested predictor at a point and instant.
"""
function sample_stack(stack::CovariateStack, lon::Real, lat::Real,
                      time::DateTime, names::AbstractVector{Symbol};
                      method::Symbol = :nearest)
    out = Vector{Float64}(undef, length(names))
    for (k, name) in enumerate(names)
        out[k] = if haskey(stack.static, name)
            sample_covariate(stack.static[name], lon, lat)
        else
            sample_covariate(stack.dynamic[name], lon, lat, time; method = method)
        end
    end
    return out
end

# ==============================================================================
# Design matrices
# ==============================================================================

"""
    design_matrix(table, stack; covariates = Symbol[], intercept = true,
                  family = :binomial, presence_threshold = 0.0,
                  offset = false, time_method = :nearest) -> NamedTuple

Assemble the model matrix from a capture table and a covariate stack.

Rows are captures; columns are the requested predictors in order, preceded by
an intercept column when `intercept = true`. The response is presence
(`count > presence_threshold`) for the binomial family and the raw count
otherwise. With `offset = true` the log effort is returned for use as a GLM
offset.

A covariate that is undefined at a capture row (for example a point on land
where depth is `NaN`) raises with the row and predictor name: silently
dropping or imputing it would change the fitted sample without a record.

Returns `(X, y, names, offset, table)`.
"""
function design_matrix(
    table::DataFrame,
    stack::CovariateStack;
    covariates = Symbol[],
    intercept::Bool = true,
    family::Symbol = :binomial,
    presence_threshold::Real = 0.0,
    offset::Bool = false,
    time_method::Symbol = :nearest,
)
    captures = validate_captures(table)
    names = _covariate_names(stack, covariates)
    n = nrow(captures)
    n_cols = length(names) + (intercept ? 1 : 0)
    X = Matrix{Float64}(undef, n, n_cols)
    for (row, record) in enumerate(eachrow(captures))
        values = sample_stack(stack, record.lon, record.lat, record.time, names;
                              method = time_method)
        for (k, value) in enumerate(values)
            isfinite(value) || throw(ArgumentError(
                "Covariate $(names[k]) is undefined at capture row $(row) " *
                "($(record.lon), $(record.lat), $(record.time))."))
            X[row, k + (intercept ? 1 : 0)] = value
        end
        intercept && (X[row, 1] = 1.0)
    end
    y = family === :binomial ?
        Float64.(captures.count .> presence_threshold) :
        Float64.(captures.count)
    offset_values = offset ? log.(Float64.(captures.effort)) : Float64[]
    return (X = X, y = y, names = names, offset = offset_values, table = captures)
end

"""
    prediction_matrix(stack, lon, lat, time, names; intercept = true,
                      time_method = :nearest) -> NamedTuple

Model matrix for every cell of a regular grid at one instant, ordered
column-major over `(lon, lat)` so a prediction vector reshapes to
`(length(lon), length(lat))` directly. Returns `(X, names, shape)`.
"""
function prediction_matrix(
    stack::CovariateStack,
    lon::AbstractVector,
    lat::AbstractVector,
    time::DateTime,
    names::AbstractVector{Symbol};
    intercept::Bool = true,
    time_method::Symbol = :nearest,
)
    n_lon = length(lon)
    n_lat = length(lat)
    n_cols = length(names) + (intercept ? 1 : 0)
    X = Matrix{Float64}(undef, n_lon * n_lat, n_cols)
    for (j, φ) in enumerate(lat), (i, λ) in enumerate(lon)
        row = i + (j - 1) * n_lon
        values = sample_stack(stack, λ, φ, time, names; method = time_method)
        for (k, value) in enumerate(values)
            X[row, k + (intercept ? 1 : 0)] = value
        end
        intercept && (X[row, 1] = 1.0)
    end
    return (X = X, names = names, shape = (n_lon, n_lat))
end
