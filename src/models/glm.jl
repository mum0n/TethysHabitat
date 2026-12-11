"""
    glm.jl

Generalized linear habitat models: binomial (presence/absence), Poisson, and
negative binomial (counts), fitted with GLM.jl and optionally offset by effort.
"""

"""
    GLMHabitatModel

A fitted generalized linear habitat model.

# Fields
- `family::Symbol`: `:binomial`, `:poisson`, or `:negative_binomial`.
- `model::GLM.GeneralizedLinearModel`
- `term_names::Vector{Symbol}`: coefficient names, including `:intercept`
  when the model matrix had one.
- `theta::Union{Nothing, Float64}`: negative-binomial dispersion (shape).
- `offset_used::Bool`: whether log effort entered as an offset.
"""
struct GLMHabitatModel <: AbstractHabitatModel
    family::Symbol
    model::GLM.GeneralizedLinearModel
    term_names::Vector{Symbol}
    theta::Union{Nothing, Float64}
    offset_used::Bool
end

"""
    _term_names(names, n_coefficients) -> Vector{Symbol}

Coefficient names matching `n_coefficients`: `names` prefixed by `:intercept`
when there is one more coefficient than names.
"""
function _term_names(names, n_coefficients::Int)
    if n_coefficients == length(names) + 1
        return vcat([:intercept], Symbol.(names))
    elseif n_coefficients == length(names)
        return Symbol.(names)
    end
    return vcat([Symbol("coef_", i) for i in 1:n_coefficients])
end

"""
    fit_glm(X, y; family = :binomial, names = Symbol[], offset = Float64[],
            theta = nothing) -> GLMHabitatModel

Fit a generalized linear habitat model.

The response is presence probability for `:binomial` and a count for the
count families. `offset`, when non-empty, enters as log effort. For the
negative-binomial family, a fixed `theta` is honoured; otherwise the
dispersion is profiled over a candidate grid (including a Pearson moment
estimate) and the maximizer of the log likelihood is kept. If every candidate
fails to converge the error lists each failure.
"""
function fit_glm(
    X::AbstractMatrix,
    y::AbstractVector;
    family::Symbol = :binomial,
    names = Symbol[],
    offset::AbstractVector = Float64[],
    theta::Union{Nothing, Real} = nothing,
)
    Xc, yc = _check_matrix(X, y)
    family in HABITAT_FAMILIES || throw(ArgumentError(
        "Unknown family $(repr(family)). Accepted: $(join(HABITAT_FAMILIES, ", "))."))
    off = isempty(offset) ? nothing : Float64.(offset)
    if off !== nothing
        length(off) == length(yc) || throw(ArgumentError(
            "Offset has $(length(off)) values for $(length(yc)) observations."))
    end
    family === :binomial && any(v -> v != 0.0 && v != 1.0, yc) && throw(ArgumentError(
        "Binomial responses must be 0 or 1; got $(sort!(unique(yc)))."))

    if family === :binomial
        model = GLM.glm(Xc, yc, GLM.Binomial())
        terms = _term_names(names, length(GLM.coef(model)))
        return GLMHabitatModel(:binomial, model, terms, nothing, false)
    elseif family === :poisson
        model = off === nothing ? GLM.glm(Xc, yc, GLM.Poisson()) :
            GLM.glm(Xc, yc, GLM.Poisson(); offset = off)
        terms = _term_names(names, length(GLM.coef(model)))
        return GLMHabitatModel(:poisson, model, terms, nothing, off !== nothing)
    end

    model, chosen_theta = _fit_negative_binomial(Xc, yc; offset = off, theta = theta)
    terms = _term_names(names, length(GLM.coef(model)))
    return GLMHabitatModel(:negative_binomial, model, terms, chosen_theta,
                           off !== nothing)
end

"""
    _fit_negative_binomial(X, y; offset = nothing, theta = nothing)

Fit the negative-binomial GLM, profiling theta when it is not given.
Returns `(model, theta)`.
"""
function _fit_negative_binomial(X, y; offset = nothing, theta = nothing)
    if theta !== nothing
        model = offset === nothing ?
            GLM.glm(X, y, GLM.NegativeBinomial(Float64(theta))) :
            GLM.glm(X, y, GLM.NegativeBinomial(Float64(theta)); offset = offset)
        return (model, Float64(theta))
    end

    candidates = Float64[0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0,
                         500.0, 1000.0]
    poisson = offset === nothing ? GLM.glm(X, y, GLM.Poisson()) :
        GLM.glm(X, y, GLM.Poisson(); offset = offset)
    μ = GLM.predict(poisson, X)
    pearson = sum(((y .- μ) .^ 2) ./ max.(μ, eps()))
    dof = max(1, length(y) - size(X, 2))
    α = max(1e-3, (pearson - dof) / dof)
    push!(candidates, 1.0 / α)

    best = nothing
    best_ll = -Inf
    failures = String[]
    for candidate in sort!(unique(candidates))
        fit = try
            offset === nothing ?
                GLM.glm(X, y, GLM.NegativeBinomial(candidate)) :
                GLM.glm(X, y, GLM.NegativeBinomial(candidate); offset = offset)
        catch err
            push!(failures, "theta = $(candidate): $(sprint(showerror, err))")
            continue
        end
        ll = loglikelihood(fit)
        if isfinite(ll) && ll > best_ll
            best_ll = ll
            best = (fit, candidate)
        end
    end
    best === nothing && throw(ArgumentError(
        "Negative-binomial fit failed for every dispersion candidate:\n" *
        join(failures, "\n")))
    return best
end

"""
    predict_suitability(model::GLMHabitatModel, X) -> Vector{Float64}
    predict_suitability(model::GLMHabitatModel, X, offset) -> Vector{Float64}

Response-scale prediction: presence probability for binomial models, expected
count for the count families.

A model fitted with an effort offset needs the offset of the rows being
predicted; the two-argument form raises rather than silently predicting a rate
per unit effort.
"""
function predict_suitability(model::GLMHabitatModel, X::AbstractMatrix)
    model.offset_used && throw(ArgumentError(
        "Model was fitted with an effort offset; call " *
        "predict_suitability(model, X, offset)."))
    return GLM.predict(model.model, Float64.(X))
end

function predict_suitability(model::GLMHabitatModel, X::AbstractMatrix,
                             offset::AbstractVector)
    length(offset) == size(X, 1) || throw(ArgumentError(
        "Offset has $(length(offset)) values for $(size(X, 1)) rows."))
    return GLM.predict(model.model, Float64.(X); offset = Float64.(offset))
end

"""
    model_covariates(model) -> Vector{Symbol}

Predictor names the model was fitted with, excluding the intercept.
"""
model_covariates(model::GLMHabitatModel) =
    filter(!=(:intercept), model.term_names)

"""
    model_coefficients(model::GLMHabitatModel) -> NamedTuple

Coefficient table with `name`, `estimate`, `stderr`, `z`, and `p_value`.
"""
function model_coefficients(model::GLMHabitatModel)
    m = model.model
    names = model.term_names
    estimates = GLM.coef(m)
    errors = GLM.stderror(m)
    z = estimates ./ errors
    p = 2 .* (1 .- cdf.(Normal(), abs.(z)))
    return (name = names, estimate = estimates, stderr = errors, z = z, p_value = p)
end

"""
    fit_statistics(model::GLMHabitatModel) -> NamedTuple

`(loglikelihood, aic, deviance, null_deviance, explained_deviance, n)`.
The AIC counts the dispersion parameter when one was estimated.
"""
function fit_statistics(model::GLMHabitatModel)
    m = model.model
    ll = loglikelihood(m)
    n_params = length(GLM.coef(m)) + (model.theta === nothing ? 0 : 1)
    dev = GLM.deviance(m)
    null_dev = GLM.nulldeviance(m)
    return (
        loglikelihood = ll,
        aic = -2ll + 2n_params,
        deviance = dev,
        null_deviance = null_dev,
        explained_deviance = null_dev > 0 ? 1 - dev / null_dev : NaN,
        n = GLM.nobs(m),
    )
end

model_summary(model::GLMHabitatModel) =
    string(model.family, " GLM with ", length(model.term_names), " coefficients",
           model.theta === nothing ? "" : ", theta = $(round(model.theta; digits = 4))")
