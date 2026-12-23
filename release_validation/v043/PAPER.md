# CPU reproduction checks for 0.4.3

Linux, Python 3.12.16, CPU only. The 0.4.3 wheel was installed into a clean target directory, with optional dependencies supplied separately. [Commands and scope](../../benchmarks/paper/README.md). Counts refer to functionality in a shared environment. They are unsuitable for performance claims.

| Check | Observed |
|---|---|
| Installed wheel | 8 CSR tests and 5 comparison tests passed, including direct recomputation of Smartigan and both k-sums rules. |
| All 18 method settings requested on Digits and signed CSR | 72 rows. 60 eligible and ready, 50 also returned within one second. Eight CSR-only, two dense-only and two nonnegative-CSR-only combinations were marked explicitly. Four eligible states had stage indexed_initial. |
| Documents, one seed and random start | Training, validation and test matrix hashes and metadata matched S32 for all three corpora. All 36 checkpoints available by 1 second. Three full calls returned by the deadline. Auto used linked at 32 and packed at 128 for every corpus. |
| Digits, 3 paired seeds, two starts, 500 ms | 30 of 30 checkpoints available. Paired summaries were generated. |
| CPU notebook | Executed Python cells locally with the wheel installed. 28 of 28 checkpoints available. |
| Development benchmark | 48 rows, including nine timeouts at short deadlines. |

Recreate the all-method check from a shell with optional dependencies installed.

```bash
python -m unittest discover -s tests -p test_paper.py
NUMBA_NUM_THREADS=2 python -m unittest discover -s tests -p test_csr_index.py
python -m rda_means.paper --out testall --budgets 1000 --cap 4 \
  --methods RDA-auto Smartigan k-sums k-sums-Is Lloyd Elkan MiniBatch RDA-I RDA-C \
  Hartigan-controlled Hartigan-converged Hartigan-fullK SA-Recompute SA-Delta-Calibrated \
  Faiss e-means SparseLloyd SparseElkan
python -m rda_means.benchmark --smoke --out testdev
```

## Historical checks

Using 0.4.2, S20 passed 40 membership checks and the singleton/tie check. S21 passed 80 trials across 415 sweeps with both criteria. S32 reproduced 16 terminal-center hashes under fixed work plus all 24 initialization hashes. Offline reanalysis of the archived S32 records verified 288 groups, 1,152 trajectories, 3,456 deadline rows and 2,592 pair rows. S13 through S32 reanalysis completed on the original measurement archives. S24 used the corrected interval endpoints supplied with S25. The S24 strata file matched the corrected reference byte for byte. SA-FINAL reanalysis checked 5,040 calls and 336 summary rows. CPU reanalysis checked 36 tables from S9–S12.

The historical checks used archived observations and selected fresh audits. A complete new timing campaign, live GPU runs, external R and IBM execution, the full pytest suite, hosted CI, online downloads and a hosted Colab run remain unverified here. Time-dependent values may vary. No GPU was used.
