"""
    evaluate.jl

Discrimination, calibration, and spatial cross-validation of habitat models.
Metrics are computed from predictions and observed responses; folds can be
random or spatially blocked through `Tethys.spatial_block_cv`.
"""

# ==============================================================================
# Metrics
# ==============================================================================

"""
    auc(y, p) -> Float64

Area under the receiver-operating characteristic curve, computed from
Mann-Whitney ranks with tie averaging. Returns `NaN` when only one class is
present.
"""
function auc(y::AbstractVector, p::AbstractVector)
    length(y) == length(p) || throw(ArgumentError(
        "y has $(length(y)) entries but p has $(length(p))."))
    n = length(y)
    positive = findall(>(0.5), y)
    negative = findall(<=(0.5), y)
    (isempty(positive) || isempty(negative)) && return NaN

    order = sortperm(p)
    ranks = zeros(Float64, n)
    i = 1
    while i <= n
        j = i
        while j < n && p[order[j + 1]] == p[order[i]]
            j += 1
        end
        average = (i + j) / 2
        for k in i:j
            ranks[order[k]] = average
        end
        i = j + 1
    end
    u = sum(ranks[positive]) - length(positive) * (length(positive) + 1) / 2
    return u / (length(positive) * length(negative))
end

const _PROB_EPS = 1e-12

"""
    _clip_probability(p)

Clip probabilities to `[eps, 1 - eps]` so logarithms stay finite.
"""
_clip_probability(p::Real) = min(max(Float64(p), _PROB_EPS), 1 - _PROB_EPS)

"""
    brier_score(y, p) -> Float64

Mean squared error of predicted probabilities.
"""
brier_score(y, p) = mean((Float64.(p) .- Float64.(y)) .^ 2)

"""
    log_loss(y, p) -> Float64

Mean binary log loss, `-mean(y log p + (1-y) log(1-p))`, with clipping.
"""
log_loss(y, p) = -mean(
    Float64.(y) .* log.(_clip_probability.(p)) .+
    (1 .- Float64.(y)) .* log.(1 .- _clip_probability.(p))
)

"""
    true_skill_statistic(y, p; threshold = 0.5) -> Float64

`sensitivity + specificity - 1` at a probability threshold.
"""
function true_skill_statistic(y, p; threshold::Real = 0.5)
    predicted = Float64.(p) .>= threshold
    observed = Float64.(y) .> 0.5
    tp = count(predicted .& observed)
    fn = count(.!(predicted) .& observed)
    fp = count(predicted .& .!observed)
    tn = count(.!(predicted) .& .!observed)
    sensitivity = tp + fn == 0 ? NaN : tp / (tp + fn)
    specificity = tn + fp == 0 ? NaN : tn / (tn + fp)
    return sensitivity + specificity - 1
end

"""
    confusion(y, p; threshold = 0.5) -> NamedTuple

Counts `(tp, fp, tn, fn)` at a probability threshold.
"""
function confusion(y, p; threshold::Real = 0.5)
    predicted = Float64.(p) .>= threshold
    observed = Float64.(y) .> 0.5
    return (
        tp = count(predicted .& observed),
        fp = count(predicted .& .!observed),
        tn = count(.!(predicted) .& .!observed),
        fn = count(.!(predicted) .& observed),
    )
end

"""
    evaluate_predictions(y, p; family = :binomial, threshold = 0.5) -> NamedTuple

Metric bundle: `(auc, brier, log_loss, tss, n)` for binomial responses and
`(rmse, mae, bias, n)` for counts.
"""
function evaluate_predictions(y::AbstractVector, p::AbstractVector;
                              family::Symbol = :binomial,
                              threshold::Real = 0.5)
    n = length(y)
    if family === :binomial
        return (
            auc = auc(y, p),
            brier = brier_score(y, p),
            log_loss = log_loss(y, p),
            tss = true_skill_statistic(y, p; threshold = threshold),
            n = n,
        )
    end
    residual = Float64.(p) .- Float64.(y)
    return (rmse = sqrt(mean(residual .^ 2)), mae = mean(abs.(residual)),
            bias = mean(residual), n = n)
end

# ==============================================================================
# Cross-validation
# ==============================================================================

"""
    cv_folds(n, folds; coords = nothing) -> Vector{Int}

Fold assignment for `n` observations: random balanced folds, or spatially
blocked folds from `Tethys.spatial_block_cv` when coordinates are supplied.
"""
function cv_folds(n::Int, folds::Int; coords = nothing,
                  rng::AbstractRNG = Random.default_rng())
    folds >= 2 || throw(ArgumentError("Cross-validation needs at least two folds."))
    effective = min(folds, n)
    if coords !== nothing
        return spatial_block_cv(collect(coords[:, 1]), collect(coords[:, 2]);
                                n_folds = effective)
    end
    assignment = Vector{Int}(undef, n)
    for (i, idx) in enumerate(randperm(rng, n))
        assignment[idx] = (i - 1) % effective + 1
    end
    return assignment
end

"""
    cross_validate(spec, X, y; folds = 5, coords = nothing, names = Symbol[],
                   offset = Float64[], family = :binomial,
                   threshold = 0.5, rng = Random.default_rng()) -> NamedTuple

Fit and score `spec` on each fold, returning `(fold_metrics, mean, folds)`.

With `coords` (an `n x 2` matrix of positions) the folds are spatially blocked
so neighbouring observations are not split across train and test; otherwise
the assignment is random. A fold whose test set has a single response class
yields `NaN` discrimination metrics, which the mean skips.
"""
function cross_validate(
    spec::HabitatModelSpec,
    X::AbstractMatrix,
    y::AbstractVector;
    folds::Int = 5,
    coords = nothing,
    names = Symbol[],
    offset::AbstractVector = Float64[],
    family::Symbol = :binomial,
    threshold::Real = 0.5,
    rng::AbstractRNG = Random.default_rng(),
)
    Xc, yc = _check_matrix(X, y)
    coords === nothing || size(coords, 1) == size(Xc, 1) || throw(ArgumentError(
        "coords has $(size(coords, 1)) rows for $(size(Xc, 1)) observations."))
    assignment = coords === nothing ?
        cv_folds(length(yc), folds; rng = rng) :
        cv_folds(length(yc), folds; coords = coords)

    metrics = NamedTuple[]
    for fold in sort!(unique(assignment))
        test = assignment .== fold
        train = .!test
        (count(train) < 2 || count(test) < 1) && continue
        model = fit_habitat_model(
            spec, Xc[train, :], yc[train]; names = names,
            offset = isempty(offset) ? Float64[] : Float64.(offset)[train])
        predictions = if model isa GLMHabitatModel && model.offset_used
            predict_suitability(model, Xc[test, :], Float64.(offset)[test])
        else
            predict_suitability(model, Xc[test, :])
        end
        push!(metrics, evaluate_predictions(yc[test], predictions;
                                            family = family, threshold = threshold))
    end
    isempty(metrics) && throw(ArgumentError(
        "No fold had both training and test observations."))

    keys_all = keys(first(metrics))
    averaged = NamedTuple{keys_all}(map(keys_all) do key
        values = [m[key] for m in metrics if isfinite(m[key])]
        isempty(values) ? NaN : mean(values)
    end)
    return (fold_metrics = metrics, mean = averaged, folds = assignment)
end

# ==============================================================================
# Partial dependence
# ==============================================================================

"""
    partial_dependence(model, X, feature, grid) -> NamedTuple

Average predicted suitability when column `feature` of `X` is fixed at each
value of `grid` while every other predictor keeps its observed value.

Returns `(x = grid, y = means)`; feed it to `TethysPlots.plot_partial_effect`.
"""
function partial_dependence(model::AbstractHabitatModel, X::AbstractMatrix,
                            feature::Int, grid::AbstractVector)
    1 <= feature <= size(X, 2) || throw(ArgumentError(
        "feature $(feature) is outside the $(size(X, 2)) columns of X."))
    means = Vector{Float64}(undef, length(grid))
    for (k, value) in enumerate(grid)
        Xp = Float64.(X)
        Xp[:, feature] .= value
        means[k] = mean(predict_suitability(model, Xp))
    end
    return (x = Float64.(collect(grid)), y = means)
end
