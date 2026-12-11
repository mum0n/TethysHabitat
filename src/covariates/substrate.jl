"""
    substrate.jl

Substrate-derived predictors: hardness and grain size from a classified seabed
grid. The class table is a convention (`SUBSTRATE_CLASSES`); a survey maps its
own codes onto it.
"""

"""
    SUBSTRATE_COVARIATES

Declared substrate predictors: `:hardness` and `:grain_size`.
"""
const SUBSTRATE_COVARIATES = (:hardness, :grain_size)

"""
    substrate_covariates(class_grid; lon, lat, names = SUBSTRATE_COVARIATES) -> CovariateStack

Map a grid of substrate class labels (`Symbol` or `String`) to physical
predictors.

- `:hardness`: relative hardness in \$[0, 1]\$.
- `:grain_size`: characteristic grain diameter in millimetres.

Unknown class labels raise with the declared classes; an unknown predictor
name raises with the declared list.
"""
function substrate_covariates(
    class_grid::AbstractMatrix;
    lon::AbstractVector,
    lat::AbstractVector,
    names = SUBSTRATE_COVARIATES,
)
    size(class_grid) == (length(lon), length(lat)) || throw(ArgumentError(
        "Substrate grid $(size(class_grid)) does not match axes " *
        "($(length(lon)), $(length(lat)))."))
    requested = Tuple(Symbol.(names))
    for name in requested
        name in SUBSTRATE_COVARIATES || throw(ArgumentError(
            "Unknown substrate covariate $(repr(name)). Declared: " *
            join(SUBSTRATE_COVARIATES, ", ") * "."))
    end

    hardness = zeros(Float64, size(class_grid))
    grain = zeros(Float64, size(class_grid))
    for j in axes(class_grid, 2), i in axes(class_grid, 1)
        klass = substrate_characteristics(class_grid[i, j])
        hardness[i, j] = klass.hardness
        grain[i, j] = klass.grain_size_mm
    end

    stack = CovariateStack()
    :hardness in requested && add_covariate!(stack, StaticCovariate(
        :hardness, hardness, lon, lat, "relative"))
    :grain_size in requested && add_covariate!(stack, StaticCovariate(
        :grain_size, grain, lon, lat, "mm"))
    return stack
end
