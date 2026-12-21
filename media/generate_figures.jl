# =============================================================================
#  media/generate_figures.jl -- demonstration figures for TethysHabitat.md
#
#  Run from the TethysHabitat project root:
#      julia --project=. media/generate_figures.jl
#
#  Offline: synthetic shelf terrain from TethysBathy, captures driven by
#  depth, a binomial GLM through TethysHabitat, and two TethysPlots figures.
# =============================================================================

ENV["GKSwstype"] = "100"  # headless GR

using Tethys
using Tethys: TethysBathy, TethysPlots
using TethysHabitat
using DataFrames
using Dates
using Random

const FIGDIR = joinpath(@__DIR__, "figures")
mkpath(FIGDIR)

lon = collect(range(-64.0, -62.0, length = 81))
lat = collect(range(43.0, 45.0, length = 81))
elevation = [-(40.0 + 300.0 * exp(-((λ + 63.0)^2 + (φ - 44.0)^2) / 0.8) +
               1500.0 * exp(-((λ + 63.0)^2) / 0.05))
             for λ in lon, φ in lat]
bathy = elevation_dataset(elevation, lon, lat)
stack = terrain_covariates(bathy)

rng = MersenneTwister(42)
depth = stack.static[:depth]
rows = NamedTuple[]
for _ in 1:400
    i = rand(rng, eachindex(lon))
    j = rand(rng, eachindex(lat))
    time = DateTime(2020, 1, 1) + Day(rand(rng, 0:364))
    p = 1 / (1 + exp(-(-2.0 + 0.01 * (depth.values[i, j] - 120.0))))
    count = rand(rng, Binomial(5, p))
    push!(rows, (lon = lon[i], lat = lat[j], time = time, count = count,
                 effort = 1.0, species = "snowcrab"))
end
captures = DataFrame(rows)

design = design_matrix(captures, stack; covariates = [:depth, :slope],
                       family = :binomial)
model = fit_glm(design.X, design.y; family = :binomial, names = design.names)
prediction = predict_habitat(
    model, stack,
    HabitatDomain(region = (-64.0, -62.0, 43.0, 45.0), resolution_deg = 0.05);
    covariates = design.names)
suitability = habitat_dataset(
    prediction;
    attrs = Dict{String, Any}("model" => model_summary(model)),
)

p_map = plot_habitat_suitability(
    suitability; captures = captures,
    title = "Predicted snow crab habitat suitability",
    colorbar_title = "Probability",
)
save_plot(p_map, joinpath(FIGDIR, "fig_habitat_suitability.png"))

grid = collect(range(minimum(design.X[:, 2]), maximum(design.X[:, 2]);
                     length = 40))
p_effect = plot_partial_effect(
    model, design.X, 2, grid;
    title = "Partial effect of depth",
    xlabel = "Depth (m)", ylabel = "Presence probability",
)
save_plot(p_effect, joinpath(FIGDIR, "fig_partial_effect.png"))

println("Wrote figures to ", FIGDIR)
