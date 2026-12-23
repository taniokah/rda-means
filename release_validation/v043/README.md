# CPU CSR index selection in 0.4.3

## Policy evidence

The public default selects an inverted-index representation once per native CPU CSR fit. It does not choose between a full scan and an inverted index. With signed values the default retains linked postings. Explicit indexed parallel and CUDA CSR paths also retain linked postings.

[Paired time ratios](index_ratios.csv) compare the linked implementation (I) to contiguous postings with a separate dot-buffer clear (C). Larger than one favors C. NGtime is 20 Newsgroups by date, Reuters is the NLTK Reuters training split, and LD is Livedoor News with a chronological training split. All three are nonnegative TF-IDF. S30 and S35 used the same inputs and seeds, with fresh timings. These are repeated measurements on one host, not independent datasets.

Each study used 3 corpora, 6 cluster counts, 12 seeds and 2 starts. The elapsed times include initialization of statistics, index construction and three greedy sweeps with 256-row blocks. Initial centers and row permutations were shared and constructed outside timing. Compute the geometric mean of the two I/C ratios per seed, then take the median over seeds. To regenerate the CSV from the two research archives run `python summarize.py S30/results/pairs.csv S35/results/raw_pairs.csv` with the appropriate paths.

- At 32 clusters, I was faster on every corpus in both runs.
- At 64, results were mixed across runs. Five of six median ratios favored C, but S30 did not establish a significant advantage after correction. The release retains I below 128 as a conservative rule.
- At 128, 256, 512 and 1024, C was faster on all three corpora in both runs. S30 paired ratios were 1.35–2.96 and S35 ratios were 1.47–2.82. The 128 cutoff is the first consistently supported tested value. No measurements locate a sharp crossover. Counts above 1024 are an extrapolation.
- A full scan can be faster at small counts. Fusing cost evaluation with clearing did not show a consistent improvement over C in S35. Neither variant is used here.

## Independent version check

[Document parity](document_parity.csv) records exact agreement on 18 additional CPU runs using seed 993501, random row initialization, all six K values, up to three greedy sweeps and one reheat/quench. The 120 s ceiling was nonbinding. The final center bytes, assigned training SSE and greedy move counts matched 0.4.2 on all 18 paths. The center SHA-256 uses a C-contiguous float64 matrix. Run `python check_documents.py /path/to/S30/cache` with version 0.4.3 after recreating the original matrices. The script uses these cached matrices only. No catalog data or user text is sent.

These tests establish agreement for fixed work. A deadline can change how many steps complete and which state is returned. This experiment does not validate a new budget predictor. Timings of these additional unbalanced runs are excluded from performance estimates.

## Build check

Python 3.12.16 on Linux. All eight CPU test methods in tests/test_csr_index.py passed from source and from a separate local installation of the built wheel. The installed wheel also ran examples/01_dense.py. The full pytest suite, the hosted build matrix and GPU execution were not run here.

[Paper comparisons and validation](PAPER.md)
