# Rechecking the four additional tables

Run `python3 -I -B Evidence/Review/verify.py` from the extracted archive. It regenerates four CSV files in a temporary directory with Python and NumPy and checks every row. No training, model access, network connection or GPU is required.

| Supplement | File | Interpretation |
| --- | --- | --- |
| S16e | switch_counts.csv | The 93 pairs in two directions at three seeds give 558 trials per method. The 487 RK4 choices missing the new key at call 24 include 471 old-key successes and 16 misses of both keys. The 443 shared misses overlap those groups. |
| S19e | cluster_sensitivity.csv | Paired change in accuracy for Appendix E, with all three seed differences retained within question. The labels identify connected components built on the complete panel before taking subsets. |
| S19f | matched_dev.csv | All observations at four common validation checkpoints. The 1,490-item subset is exploratory and does not change model selection. |
| S19g | refit.csv | Table 3 RK4 against the separately fitted Appendix E carry arm at the same seed. Updates were selected independently. Committed hours are sums of recorded update seconds divided by 3,600. |

The first correct readout is the first success among calls 28, 32, 36, 40, 44 and 48. A single success precedes no success. The two policies can first reach the key together, or neither can reach it. Reversions count a success followed by a final miss. No continuous crossing time was measured.

All percentile intervals condition on the fits. The analysis samples as many linked groups as are represented, with replacement, 10,000 times, using NumPy default_rng with seed 728. Questions keep equal weight within each draw. The four skills were selected after inspecting seed 42. These subgroup intervals are descriptive and unadjusted. Skill-specific sign-flip tests and Holm adjustments are separate analyses in History/Diagnostics.

Same-seed fits share the starting parameter digest and all 3,000 ordered training-draw digests. Host assignment, caching and selected updates can vary. Do not pool these fits as additional seeds. See AllFits for the 18 selections and the single exhaustive error ledger.
