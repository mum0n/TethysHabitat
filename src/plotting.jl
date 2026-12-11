"""
    plotting.jl

Product- and model-level methods on the TethysPlots habitat graphics. The
drawing itself is `TethysPlots.plot_habitat_suitability` and
`TethysPlots.plot_partial_effect`; this file adds conveniences for products,
repositories, and fitted models.
"""

import TethysPlots: plot_habitat_suitability, plot_partial_effect

"""
    plot_habitat_suitability(product::BathyProduct; kwargs...) -> Plots.Plot

Plot a stored suitability product.
"""
function plot_habitat_suitability(product::BathyProduct; kwargs...)
    haskey(product.data.variables, "suitability") || throw(ArgumentError(
        "Product $(product.meta.key) carries no suitability variable. " *
        "Declared: $(dataset_variables(product.data))."))
    return TethysPlots.plot_habitat_suitability(product.data; kwargs...)
end

"""
    plot_habitat_suitability(repo::HabitatRepository, key::Symbol; kwargs...) -> Plots.Plot

Load a suitability product from the repository and plot it.
"""
plot_habitat_suitability(repo::HabitatRepository, key::Symbol; kwargs...) =
    plot_habitat_suitability(load_product(repo, key); kwargs...)

"""
    plot_partial_effect(model, X, feature, grid; ribbon = nothing, kwargs...) -> Plots.Plot

Partial-dependence curve of a fitted model: the average prediction as
covariate column `feature` of the design matrix `X` sweeps `grid`. `ribbon`
is forwarded to `TethysPlots.plot_partial_effect`.
"""
function plot_partial_effect(model::AbstractHabitatModel, X::AbstractMatrix,
                             feature::Int, grid::AbstractVector; kwargs...)
    dependence = partial_dependence(model, X, feature, grid)
    return TethysPlots.plot_partial_effect(dependence.x, dependence.y; kwargs...)
end
