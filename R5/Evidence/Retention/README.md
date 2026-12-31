# Correct answers after text changes

Run python3 -I -B audit.py in this folder with NumPy. The six checkpoints and the 18 input journals are shared with Visual and Seed42. The evaluation assumed the same correct option. No weights were selected with these data. The unit in decisions.csv is a question and fitted seed. The fields r and d denote RK4 and Discrete. Each value indicates correctness. The net change in comparisons.csv subtracts the Discrete change from the RK4 change on identical items. Lost and gained counts use each model's own starting answers. The common columns restrict retention to paired initial successes.

Only the 930 rewordable questions enter strict.csv. Each question contributes at most once per row. Both methods had to answer correctly at all three seeds before any change. Each method then had to keep all three answers for an individual condition or all six across the two separate conditions. A question excluded from this estimand remains in the full comparison. The omission in strict.csv uses the three largest positive rewording contributions. The accuracy analysis selects the three largest contributions separately for each condition. Both are post hoc concentration diagnostics.

Anonymous stem identifiers in stems.csv group exact question strings before perturbation. Full templates include hints and ordered options. Training counts use 4,726 examples. Rule identifiers correspond to the first matching rule, with blanks for unmatched questions. The original stem and the exact ordered template measure different degrees of familiarity. No rewritten stem exactly matched a training stem. This does not establish semantic novelty. Items from any skill with no applicable rule are absent from the rewrite analysis.

For intervals.csv link all 2,017 test questions by shared image or text, then draw the original number of connected components with replacement 10,000 times (seed 728). Each draw preserves conditions and fitted seeds. Compute each rate from the resampled numerator and denominator. Marginal percentile intervals omit retraining uncertainty and post hoc selection. The grouping by stem ignores options and context and is an additional sensitivity check.

## O8a and O8b

Run `python3 -I -B omissions.py` in this directory with NumPy. The script checks each exported table against the original paired decisions and split membership. The enclosing `reproduce.py` runs both retention checks.

The 930 items with a rewording rule also have an added-sentence test. The two variants were presented separately. Both methods answered 783 originals correctly at seeds 13, 21 and 42. We fix these 783 before any seed omission. With all three seeds each method needs six correct variant responses per item. Omitting a matched pair leaves four required responses. Individual seed columns count the difference in items passing both variants at that seed. Their sum need not equal the difference in items passing all six.

- `retention-by-skill.csv` covers all 33 rewordable skills. Five had no eligible item. `leave-one-skill.csv` gives all 28 nonempty omissions. The three map skills were identified after inspecting rewording results.
- `template-keys.csv` encodes exact equality within each column across 4,726 training items and 2,017 test items. The keys use the original stem alone, the stem plus hint and ordered choices, or the stem plus hint and lexically sorted choices with duplicates retained. They do not encode an image or the correct label. `retention-by-template.csv` reports overlapping comparisons. Unmatched combinations can contain familiar stems.
- `retention-intervals.csv` reports paired percentile intervals for the complete and restricted cohorts with 10,000 resamples of the 568 connected components linked by original stem or image. The resampling retains all models and variants for each item. It does not quantify retraining uncertainty or adjust for multiple exploratory checks. `sensitivity.json` is the machine-readable summary.

The broader criterion on all 930 items includes correctness on each original as well as on both variants. None of these analyses adds a new fit or a new model prediction.
