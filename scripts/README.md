# TethysHabitat scripts

Run from the `TethysHabitat` project root with `julia --project=.`.

## `fit_demo.jl`

Fits a binomial habitat model on a synthetic shelf, stores the suitability
product in the habitat repository, and prints the catalog. Useful as an
end-to-end smoke test of the local store:

```bash
julia --project=. scripts/fit_demo.jl
```

The script writes to `lakehouse/TethysHabitat` (configured in
`default_storage.toml`); delete the repository directory to start over.
