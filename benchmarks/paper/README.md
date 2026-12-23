# Reproducing RDA-means comparisons

Use the first section for the current CPU release. For the paper's version-specific experiments, use the archived protocols in the second section. A different CPU, scheduling policy or time limit can change a time-limited solution. Keep each run in a new directory.

## Current release • Python 3.12 on Linux

Run from the repository root in a clean virtual environment. The first command includes optional Faiss, SparseKmeans, GraphBLAS and Japanese tokenization dependencies. The core smoke profile needs only `python -m pip install .`. The release kit also includes a prebuilt wheel for local use.

```bash
python -m pip install ".[paper]"
python -m rda_means.paper --out runs/quick
python -m rda_means.paper --datasets digits_k16 --seeds 981101 981102 981103 \
  --methods RDA-auto Smartigan k-sums k-sums-Is e-means --budgets 500 --out runs/digits
```

[CPU notebook](../../notebooks/RDA_means_Paper_CPU_v043.ipynb) · [Test record](../../release_validation/v043/PAPER.md) · [Legacy runner](../../docs/BENCHMARK.md)

The method names for `--methods` are case sensitive.

| Methods | Implementation and scope |
|---|---|
| RDA-auto, RDA-I, RDA-C | Native CPU. Auto chooses linked or packed on CSR. I forces linked. C forces packed for nonnegative CSR only. Dense input uses the dense engine through RDA-auto. |
| Smartigan | Independent implementation of Clément and Steinerberger, Algorithm 1. A new permutation per sweep and acceptance ratio 1.5 minus 0.5 times the fraction of scheduled sweeps already performed. |
| k-sums, k-sums-Is | Independent implementations of Zhao et al.'s Euclidean I_m (point to updated mean) and I_s (sum of pairwise squared distances). S32 uses I_m. |
| Lloyd, Elkan, MiniBatch | Single-start scikit-learn estimators with common centers. |
| Faiss, e-means | Official CPU Faiss and NumpyEmeans. Conversion to a contiguous dense float32 input is timed. The default 1024 MiB limit bounds the input buffer alone. |
| SparseLloyd, SparseElkan | SparseKmeans and GraphBLAS on CSR, one thread, with an explicit check that the common initializer was called. |
| Hartigan-controlled, Hartigan-converged, Hartigan-fullK | Internal greedy controls from v158. The all-destination control applies to dense input. External R Hartigan–Wong and IBM implementations use the legacy runner. |
| SA-Recompute, SA-Delta-Calibrated | Two experimental single-point annealing baselines. The second uses the frozen budget-specific SA-FINAL policy. They differ in temperature settings as well as updates. Neither is claimed as an exact Selim–Alsultan replication. |

### Real document inputs

Read the dataset providers' terms before downloading. Raw documents are excluded. To use local archives, put `orig20.tar.gz`, `reuters.zip` and `ldcc-20140209.tar.gz` under `--raw`. The preparer verifies SHA-256 and fetches missing archives. Use `--datasets Reuters` on both commands for a smaller example. NGtime is 20 Newsgroups by date, Reuters uses its training/test split, LD is chronological Livedoor news. TF-IDF is fitted on training documents only.

```bash
python -m rda_means.paper.documents --raw corpus --cache tfidf
python -m rda_means.paper --profile documents --cache tfidf --ks 32 128 \
  --seeds 992101 --init random --budgets 1000 --out runs/docs-check
```

| Profile | Design for new runs |
|---|---|
| smoke | Digits and signed synthetic CSR, one seed, both initializers, 500 ms, seven methods. |
| pilot | 21 settings, five seeds starting at 961501, both initializers, seven budgets, all 18 method settings. Some datasets require network access or a populated data cache. This is a long run. |
| sa | Four datasets, 30 seeds starting at 976501, seven budgets, RDA-auto and both SA controls. |
| documents | Three corpora, 32/128/512/1024 clusters, 12 seeds starting at 992101, both initializers, 1000/5000/10000 ms. Six settings including all three RDA modes. Larger runs require substantial RAM. |

Override any profile with `--datasets`, `--seeds` (explicit IDs), `--ks`, `--init random kmeans++`, `--budgets` (milliseconds), `--methods`, `--dense-mib` or `--cap`. Calibrated SA supports 5, 50, 500, 1000, 2000, 10000 and 60000 ms. The optional cap sets the maximum sweeps or epochs for Smartigan, k-sums and library baselines. Defaults are 100 for Smartigan, 1000 for k-sums and 10 for library fits, with the recorded S32 caps for matching document settings. Changing the Smartigan cap changes its acceptance schedule.

### Output and interpretation

* `run.json` contains the options, versions, completion status and counts. A failed run keeps partial CSV output. Use a new path to repeat it.
* Each budget is a separate call. One CPU thread per fit, untimed warm-up, shuffled method order, matched training points or greedy k-means++ and float32-rounded starting centers. CSR inputs are canonical float64. `init_reference_sha256` fingerprints the common reference. Native RDA and the greedy controls regenerate it internally. Training includes initialization and method-specific conversion. Evaluation is outside the timer.
* `results.csv` records the last eligible state published by each algorithm. Native RDA retains its incumbent. Smartigan and k-sums publish after assignment and completed sweeps, with intermediate block checkpoints. e-means publishes after completed batches. Estimators exposing only a completed fit are scored only after that fit. This distinction matters at short budgets.
* `ready` means that a complete checkpoint was available by the deadline, including initial-only states (inspect `stage`). `checkpoint_ms` measures its availability. `wall_ms` includes the full training call. `strict` requires a ready state and return within the deadline. No hard interruption occurs. Unsupported combinations, dense-buffer limits and timeouts have distinct statuses and missing scores.
* Train, validation when available, and test MSE use nearest final centers. Document runs also report ARI on labeled test items and MSE excluding zero test vectors and exact normalized text overlaps with training. Check input and center digests before comparing runs.
* `paired.csv` is written when RDA-auto and a comparator are requested. Within dataset, cluster count, start and deadline, it reports availability, strict pairs, wins/ties/losses, median paired percentage reduction, seed bootstrap percentile intervals (5,000 draws for at least two eligible pairs), exact two-sided sign tests and Holm correction over all scheduled train/test contrasts in that invocation. Relative reductions omit zero baseline error. Positive favors RDA. Sign tests exclude ties (relative tolerance 1e-9, absolute 1e-12). Inference is conditional on both-ready pairs. A smoke test provides no evidence of superiority.

## Historical experiments

Run each archive in an isolated directory and environment. Most later experiments pin RDA-means 0.4.2. SA-FINAL bundles 0.4.1. Use the enclosed environment specifications. The archived measurements and new CPU profiles have different timing rules, so keep them separate. Some original scripts use Linux CPU affinity, fork and a fixed number of cores. Do not run with Python optimization enabled because the original drivers use assertions.

```bash
python benchmarks/paper/unpack.py S20 --out runs/S20
python benchmarks/paper/unpack.py S21 --out runs/S21
python benchmarks/paper/unpack.py S32 --out runs/S32
```

The unpacker checks the archive, its contents and available source locks. Read the extracted README's **rerun** instructions. Source archives omit old fit outputs to prevent accidental reuse. Instructions referring to saved output tables or old reports apply to the separate local measurement kit. S13, S19 and S27 include their tabular analysis inputs. Use the analysis scripts in those archives directly. The S24 interval correction from S25 has already been applied. S26 includes the two S25 files referenced by its original protocol. S14 provides the self-contained CPU notebook. Notebook paths below are relative to this directory.

| Study | Entry point |
|---|---|
| Conventional comparisons and greedy controls | `protocols/RDA_Journal_v157_FairAnytime_MatchedInit_Colab.ipynb`, `protocols/RDA_Journal_v158_Hartigan_MatchedInit_Colab.ipynb` |
| External R and IBM, CPU parallelism, GPU methods | [Environment and original benchmark commands](../../docs/BENCHMARK.md). Use `--external` for external baselines. GPU experiments require a separate compatible host. |
| Dense GPU development and blocking | `protocols/RDA_Dense_GPU_Colab.ipynb` and [0.4.2 verification](../../notebooks/RDA_v0.4.2_G4_verify.ipynb) |
| SA-FINAL | Unpack `SA_FINAL`, install the bundled 0.4.1 wheel in a separate environment, run `python final_sa.py --profile smoke --out smoke` and then the final profile. |
| S13–S16 | Coverage and generalization, equal-total-time e-means, annealing ablation, delta updates and index traversal. Start with analyze.py, the S14 notebook, experiment.py and replay.py respectively. |
| S17–S19 | Budget prediction, backend selection and statistical sensitivity. Use experiment.py, run.py plus confirm.py, and analyze.py plus blocks.py respectively. |
| S20, S21 | Smartigan and k-sums direct comparisons. Run check.py, then the experiment and matched runs per README. Use the supplied S20 caps and protocol for fixed calibration. Recalibration requires a separate fresh copy as described there. |
| S22–S26 | Random labels, common kernel, proposal and annealing factors, real documents, ARI analysis. Use workers.sh as described per experiment, then run.sh and run_swap.sh for S26. |
| S27–S30 | Time to target, document index, scaling, contiguous postings. S27 uses analyze.py. S28–S30 use bench.py and the plans in their READMEs. |
| S31 and S32 | Ten-solver pilot and matched four-arm document comparison. S31 uses seed.py and safe.py. S32 uses audit.py, audit_starts.py and run.py. |

S32 charges a single measured shared seeding cost to all four arms, then observes one trajectory at three deadlines for each method. It uses the experimental contiguous RDA-C, e-means, k-sums I_m and Smartigan. Its original analysis defines the primary complete-stratum comparison. The current documents profile charges each method its own initialization and fits each budget independently.

### S32 example

Use an isolated Linux environment with Python 3.12 and logical CPUs 0 through 8 available. From the extracted S32 directory run the following. The last steps launch a full study.

```bash
python -m pip install -r requirements.txt
source env.sh
python prepare.py init
python prepare.py fixed NGtime Reuters LD
python audit.py
python audit_starts.py
python -u run.py
python analyze.py
python sensitivity.py
python followup.py
python host_effects.py
python verify.py
```
