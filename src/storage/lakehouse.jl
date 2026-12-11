"""
    lakehouse.jl

Location of the TethysHabitat repository inside the shared Tethys lakehouse,
following the same convention as TethysBathy: the root is read at call time
from `default_storage.toml` beside the package.
"""

const STORAGE_CONFIG_NAME = "default_storage.toml"

"""
    habitat_storage_config_path() -> String

Path of the user-editable storage configuration.
"""
habitat_storage_config_path() =
    normpath(joinpath(@__DIR__, "..", "..", STORAGE_CONFIG_NAME))

"""
    habitat_storage_config() -> Dict{String, Any}

The parsed `[storage]` table of `default_storage.toml`.
"""
function habitat_storage_config()::Dict{String, Any}
    path = habitat_storage_config_path()
    isfile(path) || throw(ArgumentError(
        "Storage configuration file not found: $(path). Create it with a " *
        "[storage] table to declare store_root."))
    parsed = try
        TOML.parsefile(path)
    catch err
        throw(ArgumentError("Failed to parse storage configuration $(path): $(err)"))
    end
    haskey(parsed, "storage") || throw(ArgumentError(
        "Storage configuration $(path) is missing the [storage] table."))
    return parsed["storage"]::Dict{String, Any}
end

"""
    habitat_store_root() -> String

Root of the TethysHabitat repository. Relative `store_root` values resolve
against the package directory, so the default `../lakehouse/TethysHabitat`
names `projects/lakehouse/TethysHabitat`.
"""
function habitat_store_root()::String
    path = habitat_storage_config_path()
    isfile(path) || return lakehouse_dir("TethysHabitat")
    config = habitat_storage_config()
    haskey(config, "store_root") || return lakehouse_dir("TethysHabitat")
    root = String(config["store_root"])
    isempty(strip(root)) && throw(ArgumentError(
        "[storage].store_root must not be empty in $(path)."))
    lowercase(strip(root)) == "default" && return lakehouse_dir("TethysHabitat")
    isabspath(root) && return normpath(root)
    return normpath(joinpath(dirname(path), root))
end

"""
    habitat_store_path(parts...) -> String

Path inside the habitat repository.
"""
habitat_store_path(parts...) = joinpath(habitat_store_root(), String.(parts)...)
