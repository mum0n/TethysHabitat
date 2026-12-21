# =============================================================================
#  scripts/fit_demo.jl -- end-to-end habitat fit into the local repository
#
#  Usage, from the TethysHabitat project root:
#      julia --project=. scripts/fit_demo.jl
# =============================================================================

using Tethys
using Tethys: TethysBathy
using TethysHabitat
using DataFrames
using Dates
using Random

lon = collect(range(-64.0, -62.0, length = 41))
lat = collect(range(43.0, 45.0, length = 41))
bathy = elevation_dataset(
    [-(60.0 + 400.0 * exp(-((λ + 63.0)^2 + (φ - 44.0)^2) / 0.5))
     for λ in lon, φ in lat], lon, lat)
stack = terrain_covariates(bathy)

rng = MersenneTwister(7)
depth = stack.static[:depth]
captures = DataFrame([
    (lon = lon[i], lat = lat[j],
     time = DateTime(2020, 1, 1) + Day(rand(rng, 0:364)),
     count = rand(rng, Binomial(5, 1 / (1 + exp(-(0.01 * (depth.values[i, j] - 150.0))))),
     effort = 1.0, species = "snowcrab")
    for (i, j) in ((rand(rng, eachindex(lon)), rand(rng, eachindex(lat))) for _ in 1:200)
])

repo = habitat_repository()
config = HabitatConfig(
    domain = HabitatDomain(region = (-64.0, -62.0, 43.0, 45.0),
                           resolution_deg = 0.05),
    captures = "",
    covariates = [:depth, :slope],
    model = HabitatModelSpec(kind = :glm, family = :binomial),
    key = :demo_habitat,
    cv_folds = 3,
    force = true,
)

result = assimilate_habitat(repo; captures = captures, covariates = stack,
                            config = config)
println("Training metrics : ", result.metrics)
result.cv === nothing || println("Block CV summary  : ", result.cv.mean)
describe_habitat_repository(repo)
