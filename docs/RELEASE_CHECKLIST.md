# Release gates / 公開前確認

- [x] Baseline v0.3.3 code compared to A100 contract (83 files).
- [x] RC source integrity checked; benchmark policies frozen.
- [x] Four-case fixed-five benchmark export from v0.3.3, audited and replotted.
- [x] Root MIT license and software citation prepared; bilingual documentation updated.
- [ ] Maintainer confirms copyright holder and permission to license original code and associated documentation, and reviews external dependency and dataset terms. Do not redistribute third-party binaries/datasets.
- [ ] Confirm citation metadata; add repository URL once verified and DOI after assignment.
- [ ] Verify default Colab Demo for this revision on a supported runtime.
- [ ] Verify hosted GitHub CPU CI for this revision and review all files before visibility changes.
- [x] Synchronize stable 0.4.0 version-sensitive metadata, CI and notebook.
- [ ] Confirm the stable hosted CI and live Colab Demo before tagging v0.4.0; optional PyPI and Zenodo publication are separate.
- [ ] Confirm permission for any GitHub-style cat artwork or remove it before public distribution.

Full 21+9 fixed-five RC runs, adaptive vs legacy MSE equivalence, live GPU watchdog restart and portability beyond tested environments remain outside the demonstrated validation scope. Series B remains distinct in timing and initialization. Never merge Series A and B. No DOI or repository URL is assumed. Historical logs and original archives remain separately retained for provenance.

## v0.4.1 release gates

- [x] Pilot 08 confirm: 410 executions, 162/162 policy targets; manual CUDA smoke.
- [x] Freeze RC code, promote version metadata, retain original defaults.
- [ ] Review overlay against actual GitHub main and run hosted CPU CI.
- [ ] Create and push v0.4.1 tag from reviewed commit; verify SHA.
- [ ] Run PyPI workflow with publish disabled; inspect wheel/sdist and tests.
- [ ] Publish through Trusted Publishing after approval; verify PyPI install and Colab basic Quickstarts.
- [ ] Create GitHub Release, archive through Zenodo, then record new version DOI without changing old DOI.
