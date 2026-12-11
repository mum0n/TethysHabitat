"""
    areal_temporal.jl

Aggregated areal-temporal habitat models: captures are discretized into
spatial units and time bins with `Tethys.assign_spatiotemporal_units`, and a
hierarchical Bayesian model with a BYM2-style spatial term, a random-walk
temporal term, and a space-time interaction is sampled with NUTS through
TethysBayes.
"""

# ==============================================================================
# Aggregation
# ==============================================================================

"""
    _bin_time(time, bin) -> DateTime

Round a capture time down to the bin it belongs to. `Month` and `Year` bins are
calendar-aware; other periods use `Dates.floor`.
"""
function _bin_time(time::DateTime, bin::Dates.Period)
    bin isa Dates.Month && return DateTime(year(time), month(time), 1)
    bin isa Dates.Year && return DateTime(year(time), 1, 1)
    return Dates.floor(time, bin)
end

"""
    ArealTemporalData

Captures aggregated to areal-temporal units, with the fixed-effect design and
graph priors the Bayesian model needs.

# Fields
- `cells::DataFrame`: one row per occupied unit-time cell with `s_idx`,
  `t_idx`, `st_idx`, `count`, `effort`, `n_records`, `presence`.
- `Z::Matrix{Float64}`: fixed-effect design, intercept first.
- `offset::Vector{Float64}`: log effort per cell.
- `s_idx`, `t_idx`: unit indices aligned with `Z`.
- `S`, `T`: numbers of spatial and temporal units.
- `W::Matrix{Float64}`: spatial adjacency.
- `spatial_cov`, `temporal_cov`: dense inverse-precision matrices of the
  scaled ICAR and random-walk priors.
- `scaling::Float64`: BYM2 scaling factor of the spatial graph.
- `centroids::Vector{Tuple{Float64, Float64}}`, `times::Vector{DateTime}`:
  unit centres and time-bin midpoints.
- `covariate_names::Vector{Symbol}`, `stack::CovariateStack`
- `centre::Vector{Float64}`, `scale::Vector{Float64}`: standardization of the
  design columns (intercept unchanged).
- `units::NamedTuple`: the full `assign_spatiotemporal_units` result.
"""
struct ArealTemporalData
    cells::DataFrame
    Z::Matrix{Float64}
    offset::Vector{Float64}
    s_idx::Vector{Int}
    t_idx::Vector{Int}
    S::Int
    T::Int
    W::Matrix{Float64}
    spatial_cov::Matrix{Float64}
    temporal_cov::Matrix{Float64}
    scaling::Float64
    centroids::Vector{Tuple{Float64, Float64}}
    times::Vector{DateTime}
    covariate_names::Vector{Symbol}
    stack::CovariateStack
    centre::Vector{Float64}
    scale::Vector{Float64}
    units::NamedTuple
end

"""
    _graph_covariance(W; ridge = 1e-6) -> Matrix{Float64}

Inverse of the graph Laplacian `D - W` with a small ridge, the proper
approximation of the intrinsic CAR precision used for sampling.
"""
function _graph_covariance(W::AbstractMatrix; ridge::Real = 1e-6)
    degree = vec(sum(W; dims = 2))
    Q = Matrix{Float64}(-W)
    for i in axes(Q, 1)
        Q[i, i] += degree[i]
    end
    Q = Q + Float64(ridge) * I
    return Matrix(inv(Symmetric(Q)))
end

"""
    _rw1_covariance(T; ridge = 1e-6) -> Matrix{Float64}

Inverse of the random-walk-1 precision (tridiagonal `-1`, diagonal 1 at the
ends and 2 inside) with a small ridge.
"""
function _rw1_covariance(T::Int; ridge::Real = 1e-6)
    Q = zeros(Float64, T, T)
    for t in 1:T
        Q[t, t] = (t == 1 || t == T) ? 1.0 : 2.0
        if t > 1
            Q[t, t - 1] = -1.0
            Q[t - 1, t] = -1.0
        end
    end
    Q = Q + Float64(ridge) * I
    return Matrix(inv(Symmetric(Q)))
end

"""
    build_areal_temporal(captures, stack; covariates = Symbol[],
                         area_method = :hexagonal, target_units = 20,
                         time_bin = Month(1), time_method = "unique",
                         t_N = nothing) -> ArealTemporalData

Discretize captures into spatial units and time bins, then aggregate counts,
effort, and covariate means per occupied cell.

Spatial units come from `Tethys.assign_spatial_units` (through
`assign_spatiotemporal_units`) and time bins from calendar-aware rounding
followed by unique-value assignment. Covariates are sampled at the original
capture positions and times, so binning the date does not move the
environment. The spatial and temporal priors are the graph Laplacian and
random-walk precision, inverted with a small ridge.
"""
function build_areal_temporal(
    captures::DataFrame,
    stack::CovariateStack;
    covariates = Symbol[],
    area_method::Symbol = :hexagonal,
    target_units::Int = 20,
    time_bin::Dates.Period = Dates.Month(1),
    time_method::String = "unique",
    t_N = nothing,
)
    table = validate_captures(captures)
    names = _covariate_names(stack, covariates)
    binned = DataFrame(
        lon = Float64.(table.lon),
        lat = Float64.(table.lat),
        time = [_bin_time(t, time_bin) for t in table.time],
    )
    units = assign_spatiotemporal_units(
        binned;
        space_x = :lon,
        space_y = :lat,
        time_var = :time,
        area_method = area_method,
        target_units = target_units,
        time_method = time_method,
        t_N = t_N,
    )

    n = nrow(table)
    cov_values = Matrix{Float64}(undef, n, length(names))
    for (row, record) in enumerate(eachrow(table))
        cov_values[row, :] = sample_stack(
            stack, record.lon, record.lat, record.time, names)
    end

    groups = Dict{Int, Vector{Int}}()
    for (row, st) in enumerate(units.st_idx)
        push!(get!(groups, st, Int[]), row)
    end
    order = sort!(collect(keys(groups)))

    s_idx = Int[]
    t_idx = Int[]
    counts = Int[]
    effort = Float64[]
    n_records = Int[]
    presence = Int[]
    means = Matrix{Float64}(undef, length(order), length(names))
    for (k, st) in enumerate(order)
        rows = groups[st]
        push!(s_idx, units.s_idx[rows[1]])
        push!(t_idx, units.t_idx[rows[1]])
        push!(counts, sum(table.count[rows]))
        push!(effort, sum(table.effort[rows]))
        push!(n_records, length(rows))
        push!(presence, count(>(0), table.count[rows]))
        for (c, _) in enumerate(names)
            means[k, c] = mean(cov_values[rows, c])
        end
    end

    cells = DataFrame(
        s_idx = s_idx, t_idx = t_idx, st_idx = order,
        count = counts, effort = effort, n_records = n_records,
        presence = presence,
    )
    Z = hcat(ones(length(order)), means)
    centre = zeros(size(Z, 2))
    scale = ones(size(Z, 2))
    for column in 2:size(Z, 2)
        m = mean(Z[:, column])
        s = std(Z[:, column])
        centre[column] = m
        scale[column] = s == 0 ? 1.0 : s
        Z[:, column] = (Z[:, column] .- m) ./ scale[column]
    end
    W = Matrix{Float64}(units.W_spatial)
    S = units.S
    T = units.T
    return ArealTemporalData(
        cells, Z, log.(effort), s_idx, t_idx, S, T, W,
        _graph_covariance(W), _rw1_covariance(T),
        Float64(units.scaling_factor_spatial),
        Tuple{Float64, Float64}.(units.au_spatial.centroids),
        DateTime.(units.au_temporal.mids),
        names, stack, centre, scale, units,
    )
end

# ==============================================================================
# Bayesian model
# ==============================================================================

"""
    bayes_areal_temporal(y, Z, s_idx, t_idx, spatial_cov, temporal_cov,
                         scaling, offset, trials, family, prior_scale)

Hierarchical areal-temporal habitat model.

The linear predictor is

```math
\\eta_{st} = \\mathbf{z}_{st}^\\top \\boldsymbol{\\beta}
+ b_s + v_t + \\sigma_{\\delta}\\,\\delta_{st},
```

with the BYM2-style spatial term

```math
b_s = \\sqrt{\\kappa}\\left(\\sqrt{\\rho}\\,u_s + \\sqrt{1-\\rho}\\,\\phi_s\\right),
\\quad u \\sim \\mathrm{ICAR}(W),\\; \\phi_s \\sim \\mathcal{N}(0,1),\\;
\\rho \\sim \\mathrm{Beta}(2,2),
```

where \$\\kappa\$ is the BYM2 scaling factor; \$v_t\$ a random walk; and
\$\\delta_{st}\$ an iid interaction. The binomial family uses
\$\\mathrm{Binomial}(n_{st}, \\operatorname{logit}^{-1}(\\eta))\$; the count
families use \$\\lambda_{st} = \\exp(\\eta_{st} + \\log e_{st})\$ with a Poisson or
negative-binomial likelihood.
"""
@model function bayes_areal_temporal(y, Z, s_idx, t_idx, spatial_cov,
                                    temporal_cov, scaling, offset, trials,
                                    family, prior_scale)
    n = length(y)
    S = size(spatial_cov, 1)
    T = size(temporal_cov, 1)
    p = size(Z, 2)

    β ~ MvNormal(zeros(p), prior_scale^2 * Matrix{Float64}(I, p, p))
    u ~ MvNormal(zeros(S), spatial_cov)
    φ ~ MvNormal(zeros(S), Matrix{Float64}(I, S, S))
    ρ ~ Beta(2.0, 2.0)
    b = sqrt(scaling) .* (sqrt(ρ) .* u .+ sqrt(1.0 - ρ) .* φ)

    v ~ MvNormal(zeros(T), temporal_cov)
    σ_st ~ LogNormal(0.0, 1.0)
    δ ~ MvNormal(zeros(n), Matrix{Float64}(I, n, n))

    η = Z * β .+ b[s_idx] .+ v[t_idx] .+ σ_st .* δ

    if family === :binomial
        for i in eachindex(y)
            y[i] ~ BinomialLogit(trials[i], η[i])
        end
    else
        λ = exp.(η .+ offset)
        if family === :poisson
            for i in eachindex(y)
                y[i] ~ Poisson(λ[i])
            end
        else
            ϕ ~ LogNormal(0.0, 1.0)
            for i in eachindex(y)
                y[i] ~ NegativeBinomial(ϕ, ϕ / (ϕ + λ[i]))
            end
        end
    end
end

"""
    ArealTemporalModel

Posterior draws of the areal-temporal model.

# Fields
- `family::Symbol`
- `β_draws::Matrix{Float64}`: draws x coefficients.
- `b_draws::Matrix{Float64}`: draws x spatial units.
- `v_draws::Matrix{Float64}`: draws x time bins.
- `δ_draws::Matrix{Float64}`: draws x occupied unit-time cells.
- `σ_st_draws::Vector{Float64}`
- `chain`: sampled chain.
- `data::ArealTemporalData`
"""
struct ArealTemporalModel <: AbstractHabitatModel
    family::Symbol
    β_draws::Matrix{Float64}
    b_draws::Matrix{Float64}
    v_draws::Matrix{Float64}
    δ_draws::Matrix{Float64}
    σ_st_draws::Vector{Float64}
    chain::Any
    data::ArealTemporalData
end

"""
    fit_areal_temporal(data::ArealTemporalData; family = :negative_binomial,
                       draws = 500, chains = 2, warmup = 250,
                       prior_scale = 5.0, rng = Random.default_rng()) -> ArealTemporalModel

Sample the hierarchical areal-temporal model with NUTS. The binomial family
uses the presence counts `presence` out of `n_records`; count families use
the aggregated `count` with a log-effort offset.
"""
function fit_areal_temporal(
    data::ArealTemporalData;
    family::Symbol = :negative_binomial,
    draws::Int = 500,
    chains::Int = 2,
    warmup::Int = 250,
    prior_scale::Real = 5.0,
    rng::AbstractRNG = Random.default_rng(),
)
    family in HABITAT_FAMILIES || throw(ArgumentError(
        "Unknown family $(repr(family)). Accepted: " *
        join(HABITAT_FAMILIES, ", ") * "."))
    y = family === :binomial ? Int.(data.cells.presence) : Int.(data.cells.count)
    trials = Int.(data.cells.n_records)
    model = bayes_areal_temporal(
        y, data.Z, data.s_idx, data.t_idx, data.spatial_cov, data.temporal_cov,
        data.scaling, data.offset, trials, family, Float64(prior_scale))
    chain = sample(model, NUTS(), draws; chains = chains, warmup = warmup,
                   progress = false, rng = rng)

    u = _chain_draws(chain, :u)
    φ = _chain_draws(chain, :φ)
    ρ = vec(_chain_draws(chain, :ρ))
    b = sqrt.(data.scaling) .* (sqrt.(ρ) .* u .+ sqrt.(1.0 .- ρ) .* φ)
    return ArealTemporalModel(
        family, _chain_draws(chain, :β), b, _chain_draws(chain, :v),
        _chain_draws(chain, :δ), vec(_chain_draws(chain, :σ_st)), chain, data)
end

# ==============================================================================
# Prediction
# ==============================================================================

"""
    predict_areal_temporal(model::ArealTemporalModel;
                           quantiles = (0.025, 0.975)) -> DataFrame

Posterior predictive summary for every spatial unit and time bin:
`(s_idx, t_idx, lon, lat, time, mean, lower, upper)`. Fixed effects use each
cell's covariates; the interaction contributes only to occupied cells, its
posterior mean being zero elsewhere under the iid prior.
"""
function predict_areal_temporal(model::ArealTemporalModel;
                                quantiles::Tuple{<:Real, <:Real} = (0.025, 0.975))
    data = model.data
    lookup = Dict((data.s_idx[i], data.t_idx[i]) => i
                  for i in eachindex(data.s_idx))
    rows = NamedTuple[]
    for s in 1:data.S, t in 1:data.T
        lon, lat = data.centroids[s]
        instant = data.times[t]
        z = sample_stack(data.stack, lon, lat, instant, data.covariate_names)
        row = vcat(1.0, (z .- data.centre[2:end]) ./ data.scale[2:end])
        η = model.β_draws * row .+ model.b_draws[:, s] .+ model.v_draws[:, t]
        cell = get(lookup, (s, t), 0)
        if cell > 0
            η .+= model.σ_st_draws .* model.δ_draws[:, cell]
        end
        values = model.family === :binomial ?
            1.0 ./ (1.0 .+ exp.(-η)) : exp.(η)
        push!(rows, (
            s_idx = s, t_idx = t, lon = lon, lat = lat, time = instant,
            mean = mean(values),
            lower = quantile(values, quantiles[1]),
            upper = quantile(values, quantiles[2]),
        ))
    end
    return DataFrame(rows)
end

model_covariates(model::ArealTemporalModel) = model.data.covariate_names
