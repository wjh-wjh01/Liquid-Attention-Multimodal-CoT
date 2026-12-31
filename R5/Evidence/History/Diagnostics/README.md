# Skill contributions, image comparisons and training answers

Run `python3 -I -B Evidence/History/verify.py`, then `python3 -I -B Evidence/History/Diagnostics/verify.py` from the package root with Python 3 and NumPy. The second check reconstructs the six paired prediction files' endpoints, test subsets, validation comparisons and tables in memory and verifies the exported files byte by byte. Neither check fits a model or uses a GPU.

## Comparisons

The units are the original 2,017 image-bearing ScienceQA test questions. Carry and reset denote independently fitted RK4 models, both using 48 field calls. Each pair shares a seed. The frozen plan assigned both arms to one GPU per seed. The seed 13 reset run moved from host 48 to host 23 after update 1,490. Both used an RTX 5090 with different drivers. Seeds 21 and 42 each stayed on one GPU. Reset ran first for seed 21 and carry first for seeds 13 and 42. The execution log and checkpoint comparison are in Evidence/History/Execution. The arms differ in whether scores pass between complete steps during training and prediction. This comparison includes the change in gradient flow. No choice in this analysis changes the checkpoint, question order, image or reference answer. The four candidate validation steps were 2250, 2500, 2750 and 3000. Each arm used its own earliest validation maximum.

The four skills with the largest net differences at seed 42 were chosen after seeing those answers. They were fixed before the two remaining pairs were complete. All 115 skills are retained. Results for seeds 13 and 21 are a check under different fits on the same questions. They cannot serve as an independent test set. A net is the count correct only under carry minus the count correct only under reset. A change between two wrong options is also counted in changed.

The primary interval in Table S19 uses 1,799 image groups. For the secondary analyses we joined any questions sharing an image or an exact ordered text template, taking transitive closure on the full test set. This produced 1,587 connected groups. For each subset we restricted groups to its questions and resampled the represented groups with replacement 10,000 times with the original number of groups per draw, NumPy default_rng seed 728. We kept all seeds and arms together, divided the sum of paired differences by the number of question–seed observations in each draw and used the 2.5 and 97.5 percentiles. The intervals condition on the fitted models and omit subset selection. For each skill we computed an exact two-sided sign-flip probability under sign symmetry and independence between linked groups. Each flip applies to all item differences across all seeds in the group. The tail includes ties. Holm adjustment covers the 115 skill tests. These exploratory checks do not establish a regional attention mechanism.

## Original order and answer frequencies

Each template uses the stem, hint and ordered options. Of 78 magnetic force comparisons, 53 questions have distinct images within each of 17 templates and at least two distinct answer positions per template. The best single constant position per template would give 32 correct using the test keys themselves. This descriptive bound only concerns that restricted response rule.

We counted answer positions in the 4,726 training items and retained counts for templates present at test time. Option indices are zero-based. An absent position has count zero. A unique most frequent position is the training mode. No training match or a tied maximum leaves the mode blank. For the 78 force comparisons all templates have matches. On 44 questions the key differs from the unique mode, on 24 they agree, and ten have ties. On the 44 conflicts a modal choice is one specific error. On 32 items the conflict and repeated-text image subsets overlap. The two net gains cannot be added.

To independently reconstruct frequencies from the authorized training panel, run `python3 -I -B Evidence/History/Diagnostics/check_training.py /path/to/panel-01`. The script reads the original train.jsonl and test.jsonl files locally and verifies their pinned digests, split identities, template mapping, counts and the keys in the test manifest. Neither the model weights nor the image files are distributed here. The offline analysis uses frozen sufficient counts and independently checks the published template memberships.

## Files

- `skills.csv` lists every skill, signed counts by seed, mean gap in percentage points, strict direction, consistent item outcomes and raw and adjusted probabilities.
- `paired.csv` contains correct, unique, changed and net counts per scope and seed. The four rows skill0 through skill3 follow the order of discovery labels in summary.json. The other scope excludes only magnetic force magnitude. The rest scope excludes all four selected skills.
- `sensitivity.csv` omits one seed at a time for each scope and skill. The column omit_42_pp uses only seeds 13 and 21. Only carry_all or reset_all describes a strict lead at every seed. Ties and reversals remain separate.
- `items.csv` provides question IDs, template and image membership, training counts, correct options, both predictions and the signed correctness difference by seed.
- `templates.csv` gives counts and all-correct indicators for each of the 17 sets at each seed. `frequencies.csv` gives the training counts by template and answer position.
- `validation.csv` checks common updates on the 1,719 validation questions. These repeated evaluations are separate from testing.
- `summary.json` contains unrounded counts and gaps rounded to seven decimal places. Seed order is 13, 21, 42. The two entries per seed for templates and mode_choices are carry then reset. The latter counts choices of a training mode, separately from correctness. Negative mode_delta on conflicts means fewer modal errors with carry.

