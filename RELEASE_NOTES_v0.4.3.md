# RDA-means v0.4.3 — Automatic CPU CSR index selection

- The new default `csr_index="auto"` selects contiguous postings for nonnegative native CPU CSR fits with at least 128 clusters. Lower cluster counts, signed input and existing parallel or CUDA CSR paths retain linked postings.
- Use `csr_index="linked"` for the legacy layout or `"packed"` for nonnegative native CPU CSR. Set `backend="csr"` when forcing an index. Inspect `selected_csr_index_` and the execution report.
- The rule is an empirical heuristic based on three fixed document collections. It selects between two inverted indices. It does not choose a full scan. Time-limited results can change as different numbers of steps finish.
- [Validation](release_validation/v043/README.md) · [API](docs/API.md#cpu-csr-index) · [日本語](RELEASE_NOTES_v0.4.3_JA.md)

## Comparison suite

Run `python -m rda_means.paper --out runs/quick` after installing the package. The two-input CPU example includes Smartigan and both Euclidean k-sums rules. Install `.[paper]` from source for additional CPU dependencies. [Study guide](benchmarks/paper/README.md) · [Validation](release_validation/v043/PAPER.md)

Historical experiments retain their original engine versions and budget definitions. Each new run records both checkpoint availability and full return time.
