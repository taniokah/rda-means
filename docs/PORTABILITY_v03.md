# v0.3 portability candidate

T4 (SM75): official QuantizedEmeans with quantizer=None and assignment_backend=native (FP32). Ampere and newer: preserve previous Emeans/Triton policy. Not a speed-equivalent backend. GPU runs remain unverified on this revision; no automatic CPU fallback. Exact pinned Faiss 1.16.0 compatibility must be confirmed on Colab.

Runner chooses physical threads if --threads omitted. --auto-run-id derives a child directory from the entire contract. A changed environment starts a new run; old runs are untouched. Failed workers allow checksum-validated partial aggregation, marked INCOMPLETE, and the notebook exports logs. Series B still requires full Series A. Setup dependencies still use v0.2 rules; missing dependencies can stop setup. No license decision.
