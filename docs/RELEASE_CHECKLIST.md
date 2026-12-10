# Release gates / 公開前確認

- [x] Baseline v0.3.3 code compared to A100 contract (83 files).
- [x] RC source integrity checked; 21 non-version package files unchanged; benchmark policies frozen.
- [x] Four-case fixed-five benchmark export from v0.3.3, audited and replotted.
- [x] Record author statement (2026-12-10): no ownership concerns identified apart from previously published patent matters; original applicant attribution documented in `NOTICE.md`.
- [ ] Verify official patent status and relevant claims as needed; approve exact copyright holder statement, scope and MIT license. MIT draft is not a granted license.
- [ ] Verify exact third-party terms, including Faiss/e-means, sparsekmeans, Flash-KMeans, cuML/CuPy, R and IBM Hartigan, and data terms. Do not redistribute third-party binaries/datasets.
- [ ] Confirm authors, order, affiliations, repository URL and approved citation. Rename draft citation to root CITATION.cff only after approval.
- [ ] Fresh Colab RC1 default Demo on T4 (or other supported runtime). Verify source version, complete marker, plots, export.
- [ ] Private GitHub repository and actual CPU CI run; review all files and results before visibility changes. CI configuration alone is not a passing hosted run.
- [ ] Tag public version after approval; optional PyPI publication is separate.

Not release blockers if documented: all 21+9 fixed-five RC runs; adaptive vs legacy MSE equivalence; live GPU watchdog restart; portability beyond tested environments. Series B remains a distinct timing and initialization protocol. Never merge Series A and B. No repository URL, DOI or granted license is assumed. No prior logs with user machine paths or historical development validation logs are shipped in this candidate; retain those privately for provenance.
