# 0.4.1rc1 local validation

Source archive: `RDA-means-v0.4.0.zip` supplied by maintainer, exact match to all
22 Pilot 07 frozen source hashes before editing. After changes: 20/22 old files
byte identical (all 19 engine files and benchmark.py). The adapter and version
exports changed; three new private modules and new tests added.

- Original 25 tests + 13 new tests = 38/38 pass on local Python 3.13, both
  source and independently installed wheel. No GPU in local environment.
- Local independent plumbing smoke: two new data generators/datasets
  (heterogeneous synthetic, Wine), one seed; 45 executions, 18 automatic time
  executions. Reference and auto cap deliberately shortened to 2 seconds.
  Results are not a full long-reference or cross-hardware evaluation.
- Calibration inputs: Pilot 02 exports
  `crossover_0c4c90920aba6e53_RESULTS_EXPORT.zip`,
  `crossover_4ac91b1c0efad5d8_RESULTS_EXPORT.zip`,
  `crossover_c0417d30df391b9d_RESULTS_EXPORT.zip`.
  To reproduce: run `python calibrate_pilot02.py <three ZIPs> --output <folder>`
  with NumPy and pandas. Calibration residual coverage is in-sample only.
- Run Pilot08_RC041.ipynb (separately provided; embeds exact wheel) on CUDA and
  other CPU environments. Confirm target coverage against a long reference.
- No external publication, GitHub mutation, PyPI upload or new DOI assignment.
- Current stable publication workflow remains untouched and pinned to 0.4.0.
  Updating production workflow and final version requires a separate review.
