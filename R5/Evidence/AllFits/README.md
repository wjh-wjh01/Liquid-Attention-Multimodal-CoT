# Selected fits and answer errors

Run `python3 -I -B Evidence/AllFits/verify.py` from the package root. This offline check uses the standard library. Keep assertions enabled. The script recreates all five files in memory and compares their bytes. For the underlying per-question validation and interval checks also run the separate verifiers in Consistency and History.

Each row of fits.csv represents one configuration and training seed. Training used 3,000 updates per fit. validation.csv lists correct counts at each candidate checkpoint and flags the earliest maximum. Test outcomes refer only to the selected checkpoint. The 72 screens reuse the same 1,719 validation items. Summary means and sample standard deviations are in percentage units over three seeds per configuration.

The exhaustive errors.csv includes one entry per incorrect test response, with zero-based answer positions. The key is cohort, configuration, seed and question ID. Counts by distinct question refer to the union of question IDs. Across both cohorts, 420 questions have errors in both. Counts from other error files in this package must not be added. No original 1,832-case mapping was recovered.

Table 3 contains the original twelve fits including the instantaneous control. Appendix E uses six newly trained fits. The carry models are separate fits from the Table 3 RK4 models. All 18 reuse the same 2,017 test questions. These records neither provide independent datasets nor justify pooling the two RK4 cohorts into six independent seeds. Stored labels and IDs are preserved. No images or model weights are included.
