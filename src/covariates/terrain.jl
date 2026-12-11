"""
    terrain.jl

Terrain-derived predictors for habitat models. The differential operators and
the derived fields live in TethysBathy (`terrain_derivatives`); this file only
wraps them as covariate layers.
"""

"""
    TERRAIN_COVARIATES

Terrain predictors exposed by default: `:depth`, `:slope`, `:curvature`. Any
other name declared by `TethysBathy.TERRAIN_VARIABLES` (`:roughness`,
`:relief`) may be requested explicitly.
"""
const TERRAIN_COVARIATES = (:depth, :slope, :curvature)

"""
    terrain_covariates(ds::TethysDataset; names = TERRAIN_COVARIATES,
                       window = 3, range_options = NamedTuple()) -> CovariateStack

Derive terrain predictors from a bathymetry dataset through
`TethysBathy.terrain_derivatives`:

- `:depth`: water depth in metres, positive down;
- `:slope`: seabed slope in degrees;
- `:curvature`: Laplacian of elevation in m⁻¹;
- `:roughness`: moving-window standard deviation of depth;
- `:relief`: moving-window depth range;
- `:range_km` and the other spatial-range fields.

`range_options` is forwarded to `local_spatial_range`. An unknown name raises
with the declared list.
"""
function terrain_covariates(ds::TethysDataset; names = TERRAIN_COVARIATES,
                            window::Int = 3,
                            range_options::NamedTuple = NamedTuple())
    requested = Tuple(Symbol.(names))
    derived = TethysBathy.terrain_derivatives(
        ds; variables = requested, window = window, range_options = range_options)
    lon, _ = axis(ds, :lon)
    lat, _ = axis(ds, :lat)
    stack = CovariateStack()
    for name in requested
        variable = derived.variables[string(name)]
        add_covariate!(stack, StaticCovariate(
            name, Array(variable.data), Float64.(lon), Float64.(lat),
            get(variable.attrs, "units", "")))
    end
    return stack
end
