"""
    base.jl

The habitat model interface. Every fitted model supports suitability
prediction and a coefficient or importance summary; the concrete families are
defined in `glm.jl`, `ml.jl`, and `bayes.jl`.
"""

"""
    AbstractHabitatModel

Supertype of fitted habitat models. Subtypes implement
[`predict_suitability`](@ref) and [`model_coefficients`](@ref).
"""
abstract type AbstractHabitatModel end

"""
    predict_suitability(model, X) -> Vector{Float64}

Predicted habitat suitability for each row of the model matrix `X`. For
binomial models this is a probability in \$[0, 1]\$; for count models it is the
expected count (per unit effort when an offset was used).
"""
function predict_suitability end

"""
    model_coefficients(model) -> NamedTuple

Coefficient estimates (GLM, Bayes) or feature importances (forest, k-NN has
none), as a table with a `name` column.
"""
function model_coefficients end

"""
    model_summary(model) -> String

One-line description of a fitted model.
"""
function model_summary end

"""
    model_covariates(model) -> Vector{Symbol}

Predictor names the model was fitted with, excluding any intercept. Used by
`predict_habitat` to assemble the same covariates the model saw.
"""
function model_covariates end

"""
    _chain_draws(chain, name) -> Matrix{Float64} or Vector{Float64}

Flatten one sampled parameter across chains into rows of draws. Works for both
scalar and vector parameters regardless of the chain backend's nesting.
"""
function _chain_draws(chain, name)
    values = vec(collect(chain[name]))
    if !isempty(values) && first(values) isa AbstractVector
        return reduce(vcat, [permutedims(Float64.(v)) for v in values])
    end
    return Float64.(values)
end

"""
    _check_matrix(X, y) -> (X, y)

Validate a model matrix and response: equal row counts, at least one row, all
values finite.
"""
function _check_matrix(X::AbstractMatrix, y::AbstractVector)
    size(X, 1) == length(y) || throw(ArgumentError(
        "X has $(size(X, 1)) rows but y has $(length(y)) entries."))
    size(X, 1) >= 1 || throw(ArgumentError("At least one observation is required."))
    all(isfinite, X) || throw(ArgumentError("X contains non-finite values."))
    all(isfinite, y) || throw(ArgumentError("y contains non-finite values."))
    return (Float64.(X), Float64.(y))
end
