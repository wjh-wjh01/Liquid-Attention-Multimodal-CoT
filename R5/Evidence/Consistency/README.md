# Rechecking the twelve fitted ScienceQA models

Run `python3 -I -B Evidence/Consistency/verify.py` from the package root with Python 3.10 or newer and NumPy. Do not disable assertions. The script reads the archived choices and split keys and compares all reconstructed files byte for byte. It does not train, contact a server or use a GPU.

R denotes RK4-12, D Discrete-48, M the adapted MCOUT-Multi and I the separately trained instantaneous RK4 control. Answer indices start at zero. Seeds are 13, 21 and 42. These analyses use the original test order and selected checkpoints. Repeated inference and perturbed prompts do not contribute to these counts.

* `questions.csv` joins the three choices per method to a single key and image group. The final columns count correct responses from zero through three. The unit is a question.
* `dev.csv` gives the full validation grid and earliest maximum for each fit. The 48 screens reuse the same 1,719 items. They are not independent observations and give no test scores for unselected checkpoints.
* `errors.csv` contains all 2,750 incorrect responses on 538 questions, including all 2,024 entries in the original nine-fit ledger. Never add the two ledgers. This exhaustively identifies the new wrong answers and does not reconstruct historical exclusions.
* `profiles.csv` gives Table S14r and the distributions within each text stratum. Exact overlap requires the same stem, context and ordered options. The two stem strata partition nonmatches.
* `contrasts.csv` resamples image groups within each stratum. The first method in a contrast is the minuend. The mean endpoint counts discordant responses by question and seed, while all3 counts questions answered correctly at all three seeds. A first-only success at all3 need not entail a failure at every seed for the other method. Seed-specific nets are left blank for that endpoint.
* `linked.csv` joins questions sharing an image or a full text template into 1,587 connected components before any restriction. It draws all components with replacement and recomputes stratum denominators. Table S14s gives both versions of the all3 interval. Table S14t uses linked intervals throughout. Table S14u uses the validation records.
* `inputs.sha256` identifies seven source files relative to Evidence. The script also checks the archived nine-fit errors and the instantaneous scores against the reference choices. `summary.json` gives the machine-readable figures.

Each interval is a pointwise 95% percentile interval from 10,000 draws. The random seed is 728 except for the original full-sample, image-group mean comparisons of R and D individually against M, which retain 20261222. All results condition on these fits and test definitions. The new endpoints are exploratory and unadjusted for selection or multiplicity. The strict between-step study forms a separate analysis population.
