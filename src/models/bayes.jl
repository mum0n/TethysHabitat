"""
    bayes.jl

Bayesian habitat models, specified with the Turing language re-exported by
TethysBayes and sampled with NUTS. The posterior predictive suitability is the
posterior mean of the linear predictor mapped through the inverse link.
"""

# ==============================================================================
# Model definitions
# ==============================================================================

"""
    bayes_binomial_model(y, X, prior_scale)

Bernoulli-logit habitat model with a zero-mean multivariate-normal prior on
the coefficients, \$\\beta \\sim \\mathcal{N}(0, \\sigma_p^2 I)\$.
"""
@model function bayes_binomial_model(y, X, prior_scale)
    p = size(X, 2)
    Σ = prior_scale^2 * Matrix{Float64}(I, p, p)
    β ~ MvNormal(zeros(p), Σ)
    η = X * β
    for i in eachindex(y)
        y[i] ~ BernoulliLogit(η[i])
    end
end

"""
    bayes_count_model(y, X, offset, prior_scale)

Negative-binomial log-link habitat model with a half-normal-ish
\$\\mathrm{LogNormal}(0, 1)\$ prior on the dispersion shape and an optional log
effort offset.
"""
@model function bayes_count_model(y, X, offset, prior_scale)
    p = size(X, 2)
    Σ = prior_scale^2 * Matrix{Float64}(I, p, p)
    β ~ MvNormal(zeros(p), Σ)
    η = offset === nothing ? X * β : X * β .+ offset
    μ = exp.(η)
    ϕ ~ LogNormal(0.0, 1.0)
    for i in eachindex(y)
        y[i] ~ NegativeBinomial(ϕ, ϕ / (ϕ + μ[i]))
    end
end

# ==============================================================================
# Fitted model
# ==============================================================================

"""
    BayesHabitatModel

Posterior draws of a Bayesian habitat model.

# Fields
- `family::Symbol`
- `beta_draws::Matrix{Float64}`: posterior coefficient draws, one row per
  draw.
- `term_names::Vector{Symbol}`
- `chain`: the sampled chain object for diagnostics.
- `n_samples::Int`: number of retained draws across chains.
"""
struct BayesHabitatModel <: AbstractHabitatModel
    family::Symbol
    beta_draws::Matrix{Float64}
    term_names::Vector{Symbol}
    chain::Any
    n_samples::Int
    centre::Vector{Float64}
    scale::Vector{Float64}
end

"""
    fit_bayes(X, y; family = :binomial, names = Symbol[], offset = Float64[],
              draws = 500, chains = 2, warmup = 250, prior_scale = 5.0,
              rng = Random.default_rng()) -> BayesHabitatModel

Sample a Bayesian habitat model with NUTS. Binomial responses must be 0/1;
count families use the negative-binomial model with integer responses and an
optional log-effort offset. Posterior draws of the coefficient vector are
flattened across chains.
"""
function fit_bayes(
    X::AbstractMatrix,
    y::AbstractVector;
    family::Symbol = :binomial,
    names = Symbol[],
    offset::AbstractVector = Float64[],
    draws::Int = 500,
    chains::Int = 2,
    warmup::Int = 250,
    prior_scale::Real = 5.0,
    rng::AbstractRNG = Random.default_rng(),
)
    Xc, yc = _check_matrix(X, y)
    family in (:binomial, :poisson, :negative_binomial) || throw(ArgumentError(
        "Bayesian habitat models support :binomial, :poisson, and " *
        ":negative_binomial; got $(repr(family))."))
    draws >= 1 && chains >= 1 || throw(ArgumentError(
        "draws and chains must be positive."))
    prior_scale > 0 || throw(ArgumentError("prior_scale must be positive."))
    terms = _term_names(names, size(Xc, 2))

    # Standardize non-intercept columns: depths of hundreds of metres with
    # unit-scale coefficients put the sampler outside the logistic's range.
    centre = zeros(Float64, size(Xc, 2))
    spread = ones(Float64, size(Xc, 2))
    scaled = copy(Xc)
    first_column = size(Xc, 2) == length(names) ? 1 : 2
    for column in first_column:size(Xc, 2)
        m = mean(Xc[:, column])
        s = std(Xc[:, column])
        centre[column] = m
        spread[column] = s == 0 ? 1.0 : s
        scaled[:, column] = (Xc[:, column] .- m) ./ spread[column]
    end

    model = if family === :binomial
        any(v -> v != 0.0 && v != 1.0, yc) && throw(ArgumentError(
            "Binomial responses must be 0 or 1."))
        bayes_binomial_model(yc, scaled, Float64(prior_scale))
    else
        off = isempty(offset) ? nothing : Float64.(offset)
        counts = Int.(round.(yc))
        bayes_count_model(counts, scaled, off, Float64(prior_scale))
    end

    chain = sample(model, NUTS(), draws; chains = chains, warmup = warmup,
                   progress = false, rng = rng)
    beta = _chain_draws(chain, :β)
    return BayesHabitatModel(family, beta, terms, chain, size(beta, 1),
                             centre, spread)
end

# ==============================================================================
# Prediction and summary
# ==============================================================================

"""
    predict_suitability(model::BayesHabitatModel, X) -> Vector{Float64}

Posterior mean suitability: `mean_draws σ(X β)` for binomial models and
`mean_draws exp(X β)` for count models.
"""
function predict_suitability(model::BayesHabitatModel, X::AbstractMatrix)
    Xc = Float64.(X)
    size(Xc, 2) == size(model.beta_draws, 2) || throw(ArgumentError(
        "Query has $(size(Xc, 2)) features; the model has " *
        "$(size(model.beta_draws, 2))."))
    scaled = (Xc .- model.centre') ./ model.scale'
    linear = scaled * model.beta_draws'          # cells x draws
    values = model.family === :binomial ?
        1.0 ./ (1.0 .+ exp.(-linear)) : exp.(linear)
    return vec(mean(values; dims = 2))
end

"""
    model_coefficients(model::BayesHabitatModel) -> NamedTuple

Posterior `mean`, `sd`, and equal-tailed 95% interval per coefficient.
"""
function model_coefficients(model::BayesHabitatModel)
    draws = model.beta_draws
    return (
        name = model.term_names,
        mean = vec(mean(draws; dims = 1)),
        sd = vec(std(draws; dims = 1)),
        q025 = [quantile(draws[:, i], 0.025) for i in axes(draws, 2)],
        q975 = [quantile(draws[:, i], 0.975) for i in axes(draws, 2)],
    )
end

model_summary(model::BayesHabitatModel) =
    "Bayesian $(model.family) habitat model ($(model.n_samples) posterior draws)"

model_covariates(model::BayesHabitatModel) =
    filter(!=(:intercept), model.term_names)
