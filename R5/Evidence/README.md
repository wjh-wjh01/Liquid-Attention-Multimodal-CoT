# ScienceQA
Run `python3 reproduce.py` with NumPy to check the exported records and rerun the grouped paired bootstrap. All choice indices are zero based. The columns field_calls and attention_calls measure distinct operations. Empty cells indicate that a quantity does not apply or was unavailable.

See [Seed42/README.md](Seed42/README.md) for skill concentration, cross-fit correctness and option order in panels H–O, including correctness under both orders and retention on shared initial successes. Panel P compares rotation with full reversal only when the paired reversal records are complete. The corresponding rotation in Appendix D uses the same records when available.

See [SeedSensitivity/README.md](SeedSensitivity/README.md) for the original held-out question comparisons and omissions in Table S14o, panels F and G.

See [AnswerVariation/README.md](AnswerVariation/README.md) for changes between selected fits, within-rule seed comparisons and the 115-skill analysis in Table S14o, panels C–E.

See [CrossSolver/README.md](CrossSolver/README.md) for the 48-call crossover and paired results in Table S14o.

See [RepeatGrid/README.md](RepeatGrid/README.md) for repeated inference, the nine budgets, all score vectors and the paired intervals in Tables S14m and S14n.

See [Efficiency/README.md](Efficiency/README.md) for the timing definitions, active parameters, same-seed windows and accuracy comparisons in Tables S14k and S14l. Unavailable full-run measurements remain blank.

See [Visual/README.md](Visual/README.md) for the 42 journals, paired outcomes, image switches, five perturbations and sensitivity checks for Table S14o, O3–O5.

See [Subgroups/README.md](Subgroups/README.md) for the frozen item map, all skill categories, template and question strata, validation trajectories and paired sensitivity intervals. The same command verifies all 115 skill comparisons per method pair, including seed counts, sensitivity to removing individual components and Holm adjustments. See skills-test.csv and skills-by-seed.csv in Subgroups. The size tables reproduce the 46-skill sensitivity analysis, the excluded subset and both weighting rules at all eight cutoffs. The weight tables decompose both full-test estimates by skill and reconstruct the 28 one-question skills for each pair (Tables S14g and S14h). The stability files reproduce Tables S14i and S14j on 1,989 and 1,908 questions, with both weighting rules and paired resampling for the question-weighted gaps.

See [Training/README.md](Training/README.md) for source versions, independent replay of the ordered draws, the training commands, the host records and the signed differences by template overlap. The CPU audit runs automatically with reproduce.py. It never loads a model.

The same 2,017 questions appear under every seed and method. There are 1,799 image groups. We retain paired questions and seeds within sampled groups. The contrast is left minus right in percentage points. The intervals condition on the fitted seeds. Results are reported on the selected validation checkpoints. The earlier data and Figures directories retain the R4 pilot, graph and image-retrieval evidence.

The validation.csv file contains all four scheduled validation evaluations per run. The rows marked selected identify the earliest maximum for that model. The paired-counts.csv file decomposes the primary comparison by seed. The training-work.csv and committed-updates.csv files cover the six persistent runs. Update times exclude checkpoints, validation, discarded attempts and pauses. A and B identify the two hosts. The two graph examples in ridge-examples.csv are the first omission and the first extra node for seed 13 in data/analysis/query_results/items.csv. An empty predicted field here denotes the empty set. Numeric differences use unrounded fractions.

See [Instant/README.md](Instant/README.md) for the trained instantaneous control and the four contrasts in Table S14p. [Comparison/README.md](Comparison/README.md) documents the seed and skill checks in Table S14q.

See [Retention/README.md](Retention/README.md) for O6–O8b, fixed-cohort omissions, and training overlap.

See [Language/README.md](Language/README.md) for the separate RTX 5090 follow-up.

See [Revision/README.md](Revision/README.md) for Fig. S3 and Tables S5a, S10a and S16a–S16d. The paired directory includes the full choices and the transition counts for both methods. Run python3 -I -B Evidence/Revision/verify.py from the archive root.

See [Consistency/README.md](Consistency/README.md) for the twelve-fit profiles, all 2,750 wrong answers, 48 validation evaluations and the linked sensitivity checks in Tables S14r to S14u. Run python3 -I -B Evidence/Consistency/verify.py from the package root.

For Tables S19a–S19c see [History/Diagnostics](History/Diagnostics/README.md). Run python3 -I -B Evidence/History/Diagnostics/verify.py from the package root after checking History/verify.py.

See History/ for the three paired between-step interventions, raw choice indices, update records and independent interval calculation. Run python3 -I -B Evidence/History/verify.py from the package root.

See [Reproduction/README.md](Reproduction/README.md) for the dedicated code, inputs and commands supporting this revision.

AllFits/ consolidates all selected test responses that were incorrect across Table 3 and Appendix E. Verify with python3 -I -B Evidence/AllFits/verify.py. Subset ledgers overlap this file.
