# v0.4.1 validation evidence

The confirmed RC source hashes match 24/25 Python files in the final package;
only `__init__.py` changes the version literal. All 19 frozen engine files and
`benchmark.py` are identical to v0.4.0. The source manifest records the final hashes.

The supplied Pilot 08 smoke and confirm contracts, completion markers, run CSVs
and policy-reference CSVs are preserved. Confirm: 410 rows, 0 unexpected errors,
54/54 conditions per policy achieved the respective 5%, 1% and 0.1% training-MSE
relative-gap targets (162/162). The reference uses the same selected execution
configuration and a 60,000 ms budget; it is not an all-backend oracle or global optimum.
Hardware: Intel Xeon, two available CPU threads, Tesla T4; both manual CUDA modes
returned trained results. The six datasets and three seeds include repeated
input-format/thread-limit conditions, not 162 independent datasets. Expected
short-budget exceptions are retained. Other hardware, strict wall-clock limits,
and process-wide memory limits are not established by this evidence.

`../rc041/` retains the original calibration and local RC evidence. The current
release preparation tests are logged separately; hosted CI and publishing are
not performed by the local build.

Final 0.4.1 local build: 38/38 installed-wheel tests passed; dense example and
new Quickstart automatic cell passed; JSON round-trip succeeded. Both distribution
source trees match the manifest. See `final_build_validation.json`. Hosted CI,
Twine strict checks, live Colab Quickstarts and external publication remain pending.
