# RDA-means: historical release preparation record

> This historical record describes the original extraction scaffold, not the licensing or release status of the current repository.

Relocation with Delta Updates and Annealing (RDA-means).

This is a **pre-release provenance and result extraction scaffold**, not a runnable unified clustering package or a public release. No license has been assigned. The original notebooks, archives, data, and third-party code are not redistributed here.

## Verify and extract legacy benchmark tables

Requires Python 3.9+ (standard library only). Place the four original result archives listed in `manifest.json` in one directory, retaining their original filenames. Then run:

```sh
python scripts/extract_fixed5.py --archives /path/to/archives --out extracted
```

The script checks archive SHA-256, source seed sets, row counts, and dataset counts before producing four separate five-seed CSV tables and an extraction audit. The CPU tables retain the original `train_only_best` selection (which may include initialization-only states); GPU tables retain `best_fit_only`. They are not a harmonized cross-series comparison. Missing rows are not imputed. All historical seeds remain in the original archives.

## Roadmap for the actual release

1. Freeze the exact RDA dense/CSR implementation, separating benchmark adapters and legacy experiments. No unrequested changes to the algorithm or annealing schedule.
2. Build a standalone unified runner for five proposed seeds 961501–961505, with random and k-means++ starts and budgets 5, 50, 500, 1000, 2000, 10000 and 60000 ms. Use shared input and initial centers (or explicitly documented effective partition for Hartigan-only comparisons). Preserve data hashes, availability, initialization-only and fit-only outcomes, precision, and preparation/transfer costs. Do not pool incompatible historical results.
3. Include CPU smoke mode without a GPU; provide optional GPU dependencies and a clean-start Colab notebook. Fix6 is a repair workflow, not an independent clean-start benchmark. Make one-thread preprocessing and hash checks mandatory. Retain strict resume compatibility, and record dependency and hardware fingerprints.
4. Integrate all baseline adapters, distinguish optional/unsupported methods from failures, verify licenses and pinned upstream revisions before any redistribution. Confirm dataset access terms, avoid vendoring datasets and private logs, and obtain author approval of license and citation metadata.
5. Run clean-environment smoke tests, then fixed-five benchmark; compare outputs within the documented reproducibility scope. Keep the separate 30-seed confirmation archives for detailed statistical analysis.
6. Prepare README (EN/JA), installation instructions, API examples, benchmark manifest, CITATION.cff, license, tests, CI and a versioned release. Large result archives may be distributed as separate release assets after review.

The proposed unified seed list is not a claim that historical series used identical inputs. No remote repository has been created or modified.
