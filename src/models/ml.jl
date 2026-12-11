"""
    ml.jl

Non-parametric habitat models: distance-weighted k-nearest neighbours and a
bootstrap-aggregated regression forest. Both return a suitability in the
response scale they were trained on (probability for 0/1 responses, mean count
otherwise).
"""

# ==============================================================================
# k-nearest neighbours
# ==============================================================================

"""
    KNNHabitatModel

Distance-weighted k-nearest-neighbour habitat model. Training features are
stored standardized so predictors on different scales (metres of depth,
degrees of slope, millimetres of grain size) contribute comparably.

# Fields
- `train::Matrix{Float64}`: standardized training features.
- `response::Vector{Float64}`: training response.
- `k::Int`: number of neighbours.
- `term_names::Vector{Symbol}`
- `centre::Vector{Float64}`, `scale::Vector{Float64}`: standardization.
"""
struct KNNHabitatModel <: AbstractHabitatModel
    train::Matrix{Float64}
    response::Vector{Float64}
    k::Int
    term_names::Vector{Symbol}
    centre::Vector{Float64}
    scale::Vector{Float64}
end

"""
    fit_knn(X, y; k = 10, names = Symbol[]) -> KNNHabitatModel

Fit a k-nearest-neighbour habitat model. `k` is capped at the number of
observations.
"""
function fit_knn(X::AbstractMatrix, y::AbstractVector; k::Int = 10,
                 names = Symbol[])
    Xc, yc = _check_matrix(X, y)
    k >= 1 || throw(ArgumentError("k must be positive; got $(k)."))
    centre = vec(mean(Xc; dims = 1))
    spread = vec(std(Xc; dims = 1))
    scale = [s == 0 ? 1.0 : s for s in spread]
    train = (Xc .- centre') ./ scale'
    return KNNHabitatModel(train, yc, min(k, size(Xc, 1)), Symbol.(names), centre, scale)
end

function predict_suitability(model::KNNHabitatModel, X::AbstractMatrix)
    size(X, 2) == size(model.train, 2) || throw(ArgumentError(
        "Query has $(size(X, 2)) features; the model was fitted with " *
        "$(size(model.train, 2))."))
    query = (Float64.(X) .- model.centre') ./ model.scale'
    out = Vector{Float64}(undef, size(query, 1))
    for row in axes(query, 1)
        distances = [sum(abs2, view(query, row, :) .- view(model.train, i, :))
                     for i in axes(model.train, 1)]
        neighbours = partialsortperm(distances, 1:model.k)
        weights = [1.0 / (sqrt(distances[i]) + 1e-6) for i in neighbours]
        out[row] = sum(weights .* model.response[neighbours]) / sum(weights)
    end
    return out
end

model_coefficients(model::KNNHabitatModel) =
    (name = model.term_names, importance = fill(NaN, length(model.term_names)))

model_summary(model::KNNHabitatModel) =
    "k-NN habitat model (k = $(model.k), $(size(model.train, 1)) training rows)"

# ==============================================================================
# Regression forest
# ==============================================================================

"""
    TreeNode

One node of a regression tree. A leaf has `feature == 0` and carries `value`;
an internal node splits on `X[:, feature] <= threshold` into `left` and
`right` child indices.
"""
struct TreeNode
    feature::Int
    threshold::Float64
    left::Int
    right::Int
    value::Float64
end

"""
    RegressionTree

A regression tree stored as a flat node vector, root at index 1.
"""
struct RegressionTree
    nodes::Vector{TreeNode}
end

"""
    RandomForestHabitatModel

Bootstrap-aggregated regression forest.

# Fields
- `trees::Vector{RegressionTree}`
- `term_names::Vector{Symbol}`
- `importances::Vector{Float64}`: split-improvement importance, normalized to
  sum to one.
- `family::Symbol`: `:binomial` or `:count`, recorded for interpretation.
"""
struct RandomForestHabitatModel <: AbstractHabitatModel
    trees::Vector{RegressionTree}
    term_names::Vector{Symbol}
    importances::Vector{Float64}
    family::Symbol
end

"""
    _sse(y, indices) -> Float64

Sum of squared deviations from the mean over a subset.
"""
function _sse(y::AbstractVector, indices)
    n = length(indices)
    n == 0 && return 0.0
    s = 0.0
    s2 = 0.0
    for i in indices
        v = y[i]
        s += v
        s2 += v * v
    end
    return s2 - s * s / n
end

"""
    _best_split(X, y, indices, mtry, rng)

Best `(feature, threshold, gain)` over a random subset of features and up to
ten candidate thresholds per feature, or `nothing` when no split reduces the
error.
"""
function _best_split(X, y, indices, mtry::Int, rng)
    n_features = size(X, 2)
    parent = _sse(y, indices)
    parent <= 0 && return nothing
    features = randperm(rng, n_features)[1:min(mtry, n_features)]
    best = nothing
    best_gain = 0.0
    for feature in features
        values = sort!(unique(X[indices, feature]))
        length(values) < 2 && continue
        n_candidates = min(10, length(values) - 1)
        positions = round.(Int, range(1, length(values) - 1; length = n_candidates))
        for pos in positions
            threshold = (values[pos] + values[pos + 1]) / 2
            left = Int[]
            right = Int[]
            for i in indices
                (X[i, feature] <= threshold ? push!(left, i) : push!(right, i))
            end
            (isempty(left) || isempty(right)) && continue
            gain = parent - _sse(y, left) - _sse(y, right)
            if gain > best_gain
                best_gain = gain
                best = (feature = feature, threshold = threshold, gain = gain)
            end
        end
    end
    return best
end

"""
    _grow_tree!(nodes, X, y, indices, depth, max_depth, min_leaf, mtry, rng,
                importances)

Recursively append nodes and return the root index.
"""
function _grow_tree!(nodes, X, y, indices, depth::Int, max_depth::Int,
                     min_leaf::Int, mtry::Int, rng, importances)
    node_id = length(nodes) + 1
    push!(nodes, TreeNode(0, 0.0, 0, 0, mean(y[indices])))
    if depth >= max_depth || length(indices) < 2min_leaf
        return node_id
    end
    split = _best_split(X, y, indices, mtry, rng)
    split === nothing && return node_id
    left = [i for i in indices if X[i, split.feature] <= split.threshold]
    right = [i for i in indices if X[i, split.feature] > split.threshold]
    (isempty(left) || isempty(right)) && return node_id
    importances[split.feature] += split.gain
    left_id = _grow_tree!(nodes, X, y, left, depth + 1, max_depth, min_leaf,
                          mtry, rng, importances)
    right_id = _grow_tree!(nodes, X, y, right, depth + 1, max_depth, min_leaf,
                           mtry, rng, importances)
    nodes[node_id] = TreeNode(split.feature, split.threshold, left_id, right_id,
                              mean(y[indices]))
    return node_id
end

"""
    _tree_predict(tree, row) -> Float64

Leaf value reached by one feature row.
"""
function _tree_predict(tree::RegressionTree, row)
    node = 1
    while tree.nodes[node].feature != 0
        entry = tree.nodes[node]
        node = row[entry.feature] <= entry.threshold ? entry.left : entry.right
    end
    return tree.nodes[node].value
end

"""
    fit_forest(X, y; n_trees = 100, max_depth = 8, min_leaf = 5,
               mtry = nothing, names = Symbol[], family = :binomial,
               rng = Random.default_rng()) -> RandomForestHabitatModel

Fit a bootstrap-aggregated regression forest. Each tree is grown on a
bootstrap sample with `mtry` candidate features per split (default
\$\\lceil\\sqrt{p}\\rceil\$), stopping at `max_depth` or below `min_leaf`
observations.
"""
function fit_forest(X::AbstractMatrix, y::AbstractVector;
                    n_trees::Int = 100, max_depth::Int = 8, min_leaf::Int = 5,
                    mtry::Union{Nothing, Int} = nothing, names = Symbol[],
                    family::Symbol = :binomial,
                    rng::AbstractRNG = Random.default_rng())
    Xc, yc = _check_matrix(X, y)
    n, p = size(Xc)
    effective_mtry = mtry === nothing ? max(1, round(Int, sqrt(p))) : mtry
    1 <= effective_mtry <= p || throw(ArgumentError(
        "mtry must lie in [1, $(p)]; got $(effective_mtry)."))
    importances = zeros(Float64, p)
    trees = RegressionTree[]
    for _ in 1:n_trees
        sample = rand(rng, 1:n, n)
        nodes = TreeNode[]
        _grow_tree!(nodes, Xc, yc, sample, 0, max_depth, min_leaf,
                    effective_mtry, rng, importances)
        push!(trees, RegressionTree(nodes))
    end
    total = sum(importances)
    normalized = total > 0 ? importances ./ total : importances
    return RandomForestHabitatModel(trees, Symbol.(names), normalized, family)
end

function predict_suitability(model::RandomForestHabitatModel, X::AbstractMatrix)
    Xc = Float64.(X)
    out = zeros(Float64, size(Xc, 1))
    for (row, values) in enumerate(eachrow(Xc))
        out[row] = mean(_tree_predict(tree, values) for tree in model.trees)
    end
    return out
end

model_coefficients(model::RandomForestHabitatModel) =
    (name = model.term_names, importance = model.importances)

model_summary(model::RandomForestHabitatModel) =
    "Random forest habitat model ($(length(model.trees)) trees, " *
    "$(length(model.term_names)) predictors)"

model_covariates(model::KNNHabitatModel) = model.term_names
model_covariates(model::RandomForestHabitatModel) = model.term_names
