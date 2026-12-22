# Dense GPU block selection in v0.4.2

The measured build is identified by [its wheel and module hashes](source_manifest.json). Four live CUDA tests passed. The 160 pilot runs were kept separate. The following results use only the full run on one G4 GPU with one host thread. See the [environment](contract.json), [audit](verification.json), [timing table](shapes.csv) and [counters](profile.csv).

## Protocol

Each size used three (features, clusters) pairs, (32, 16), (96, 32) and (128, 64). Standard Gaussian mixtures, five seeds from 964001 to 964005, and two shared starts (random and k-means++) produced 150 input groups. We compared a CPU reference and three GPU Rank configurations with row caps of 4096, 8192 and auto. Four repetitions rotated the initially shuffled order. Each fit performed 20 reheats. Timings included input transfer and final synchronization and excluded warm-up, common seeding and external evaluation.

For each paired repetition, divide the reference duration by auto duration. Take medians across repetitions, then across the ten groups per shape. The table reports the median over the three shapes at each size. A ratio above one favors auto. An overall time reduction for a subset is 100 times one minus the reciprocal of the median shape ratio. It is descriptive and gives every shape equal weight.

| Training rows | CPU / auto | 4096 / auto | 8192 / auto | Matrix products (4096 / 8192 / auto) |
|---:|---:|---:|---:|---:|
| 4,096 | 1.1294 | 0.9996 | 0.9988 | 66 / 66 / 66 |
| 4,097 | 1.1293 | 1.0668 | 0.9996 | 132 / 66 / 66 |
| 8,192 | 1.2141 | 1.0447 | 0.9999 | 132 / 66 / 66 |
| 8,193 | 1.2101 | 1.0762 | 1.0379 | 198 / 132 / 66 |
| 16,385 | 1.2480 | 1.0735 | 1.0440 | 330 / 198 / 66 |

Across 15 shapes, auto beat CPU in 13 (median ratio 1.2101). CPU was faster for 32 features and 16 clusters at 4,096 and 4,097 rows. Against the 4096 cap, auto reduced time by 6.26% overall and 6.62% across the twelve shapes requiring a split. Against the 8192 cap, the overall reduction was only 0.001%, with 3.93% across the six shapes requiring a split. On all shapes where a cap already allowed one block, the absolute median time change per shape was below 0.15%. See [all contrasts](contrasts.csv).

## Checks and limits

All 1,800 GPU fits matched the corresponding CPU final-center and saved-event hashes and all three split MSEs. The CPU input and output fingerprints also matched the independent reference. The [three groups with transfer differences](transfer_differences.csv) had one extra tie-handling row in some modes. That row added 8 bytes to the device and 256 bytes back. Saved-event equality cannot establish equality of all floating-point operations.

All 600 auto runs used one block with resident input and no allocation retries. The maximum estimated auto working set was 109,780,512 bytes. This is an estimate, not observed peak memory. A separate device test exercised streaming with a constrained planning budget. The performance run did not test exhausted device memory, actual allocation failure, sparse inputs, other GPUs, or quality at equal elapsed time.

## Reproduce

Use the [G4 notebook](../../notebooks/RDA_v0.4.2_G4_verify.ipynb) with its embedded tested wheel. Alternatively, install the package and compatible CuPy, pytest and pandas. Run from the repository root.

```sh
python examples/05_cuda_dense.py
python -m pytest -q tests/test_dense_cuda.py -k live_cuda
python release_validation/v042/auto_blocks.py --pilot --out runs/pilot
python release_validation/v042/verify.py runs/pilot pilot
python release_validation/v042/auto_blocks.py --out runs/full
python release_validation/v042/verify.py runs/full full
```

Keep the CPU reference file unchanged when verifying this run. A fresh CPU fingerprint set can be generated with `python release_validation/v042/make_reference.py --out reference_new.csv`. Use a separate output directory for each hardware or code change.
