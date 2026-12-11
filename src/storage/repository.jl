"""
    repository.jl

The TethysHabitat product repository. It reuses the catalog-backed store of
TethysBathy -- the same `DatasetEntry` schema, checksum verification, tiers,
and query verbs -- rooted at the habitat lakehouse directory.
"""

"""
    HabitatRepository

Alias of `TethysBathy.BathyRepository` for the habitat store. The underlying
type is shared so a habitat product is catalogued exactly like a bathymetry
product: same tiers, checksum guard, lineage fields, and `find_datasets`
queries.
"""
const HabitatRepository = BathyRepository

"""
    habitat_repository(; root = habitat_store_root(), create = true) -> HabitatRepository

Open the habitat repository at `root`, creating it when `create` is true.
"""
habitat_repository(; root::AbstractString = habitat_store_root(),
                   create::Bool = true) = HabitatRepository(root = root, create = create)

"""
    describe_habitat_repository(repo = habitat_repository(); io = stdout) -> Nothing

Print the registered habitat products and a storage summary.
"""
describe_habitat_repository(repo::HabitatRepository = habitat_repository();
                            io::IO = stdout) = describe_repository(repo; io = io)
