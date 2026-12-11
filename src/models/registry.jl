"""
    registry.jl

Dispatch from a `HabitatModelSpec` to a concrete fitted model.
"""

"""
    UserHabitatModel

A model supplied by the caller as two closures.

# Fields
- `fitted::Any`: whatever `user_fit(X, y)` returned.
- `predict_fn::Function`: maps `(fitted, X)` to a suitability vector.
- `term_names::Vector{Symbol}`
"""
struct UserHabitatModel <: AbstractHabitatModel
    fitted::Any
    predict_fn::Function
    term_names::Vector{Symbol}
end

predict_suitability(model::UserHabitatModel, X::AbstractMatrix) =
    Float64.(model.predict_fn(model.fitted, Float64.(X)))

model_coefficients(model::UserHabitatModel) =
    (name = model.term_names, importance = fill(NaN, length(model.term_names)))

model_summary(model::UserHabitatModel) = "User-defined habitat model"

"""
    fit_habitat_model(spec, X, y; names = Symbol[], offset = Float64[]) -> AbstractHabitatModel

Validate `spec` and fit the corresponding model:

- `:glm` -> `fit_glm`
- `:bayes` -> `fit_bayes`
- `:forest` -> `fit_forest`
- `:knn` -> `fit_knn`
- `:user` -> `UserHabitatModel`

`names` labels the covariate columns (without the intercept); `offset` is the
log-effort vector for count models.
"""
function fit_habitat_model(spec::HabitatModelSpec, X::AbstractMatrix, y::AbstractVector;
                           names = Symbol[], offset = Float64[])
    spec = validate_model_spec(spec)
    if spec.kind === :glm
        return fit_glm(X, y; family = spec.family, names = names,
                       offset = offset, theta = spec.theta)
    elseif spec.kind === :bayes
        return fit_bayes(X, y; family = spec.family, names = names,
                         offset = offset, draws = spec.draws,
                         chains = spec.chains, warmup = spec.warmup,
                         prior_scale = spec.prior_scale)
    elseif spec.kind === :forest
        return fit_forest(X, y; n_trees = spec.n_trees, max_depth = spec.max_depth,
                          min_leaf = spec.min_leaf, mtry = spec.mtry,
                          names = names, family = spec.family)
    elseif spec.kind === :knn
        return fit_knn(X, y; k = spec.k, names = names)
    elseif spec.kind === :areal_bayes
        throw(ArgumentError(
            "Areal-temporal models are fitted by assimilate_areal_habitat, not " *
            "fit_habitat_model."))
    end
    return UserHabitatModel(spec.user_fit(X, y), spec.user_predict,
                            Symbol.(names))
end

model_covariates(model::UserHabitatModel) = model.term_names
