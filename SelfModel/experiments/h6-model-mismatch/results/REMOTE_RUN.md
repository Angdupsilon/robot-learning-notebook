# H6 remote run provenance

Run on icic-p7560 (Linux robot PC, i7-11800H) by the Claude session reached over Remote Control, 2026-12-10.
Results came back by message and were committed from the Mac; the remote never committed or pushed.

- Code: clone of main @ 5e21912; `code/run.py` unchanged from the locked commit 9d3c76f3.
- Environment: conda env `lerobot`, torch 2.15.0+cu132 on CPU, numpy 2.2.6 (Mac: torch 2.12, numpy 2.4),
  OMP_NUM_THREADS=3, nice 19.
- Workers: `run.py 0:10` and `10:20` started first; `6:10` and `16:20` added when the Franka was idle (user request).
  The first two were stopped by SIGTERM (exit 143, planned) right after "arm 5 done" / "arm 15 done", before writing
  any arm 6 / arm 16 rows. `6:10` and `16:20` exited 0. No traceback in any log.
- Files: `data/h6_mismatch_00-10.csv` (arms 0–5), `_06-10` (6–9), `_10-20` (10–15), `_16-20` (16–19); no overlap.
