# RC1 local validation

Built a wheel from final metadata and installed it into a separate target directory using the preinstalled dependencies. All 25 existing tests passed against the installed package. Three CPU examples ran successfully. GPU example and live Colab setup were not run. CI is configured but has not been executed on GitHub. The wheel does not include benchmark scripts; use the source archive for full experiments.

## Documentation and licensing update (2026-12-10)

The new wheel was built and installed locally; 25 tests and all three CPU examples passed again. All 142 files in the protected source, benchmark, result, notebook, test and workflow directories are byte-identical to the supplied import ZIP. See `publication_preparation_20261210.json` and `.txt`. The previous summary and logs are retained as historical evidence. GPU/Colab and hosted CI were not rerun for this revision.
