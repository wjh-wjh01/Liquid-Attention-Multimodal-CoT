# CT-MCoT | Replication materials for the revised manuscript

Work in the [R5 directory](https://github.com/wjh-wjh01/Liquid-Attention-Multimodal-CoT/tree/main/R5) or at the root of the extracted replication archive. The scripts use relative paths. Use Python 3.10 or later with NumPy and keep assertions enabled. The archived measurements include 18 fitted runs, 72 validation evaluations, 36,306 selected test responses on a shared set of 2,017 questions and 4,256 incorrect responses involving 622 distinct questions.

## Offline audit

    sha256sum --quiet -c SHA256SUMS
    python3 -I -B Evidence/AllFits/verify.py
    python3 -I -B Evidence/Review/verify.py
    python3 -I -B Evidence/History/verify.py
    python3 -I -B Evidence/History/Diagnostics/verify.py
    python3 -I -B Evidence/Revision/verify.py
    python3 -I -B Evidence/Consistency/verify.py
    python3 -I -B Evidence/reproduce.py
    python3 -I -B data/verify.py
    python3 -I -B data/verify_pilot.py

The source directories contain further checks and data dictionaries. Analysis scripts recompute results from archived predictions. They do not fit new weights. The nine baseline and primary fits, three instantaneous fits and six boundary fits are indexed together in Evidence/AllFits. Subset error files overlap and must never be summed. Unavailable measurements stay empty. Evidence/Review is the entry point for Tables S16e and S19e–S19g. The sensitivity analyses reuse the original observations.

## Training and provenance

See Evidence/Training/README.md and Evidence/Reproduction/README.md for the distinct training environment, software revisions, data preparation, resources and limits of the replay checks. Obtain the authorized ScienceQA inputs, Qwen and CLIP weights separately. Model weights and ScienceQA source images are excluded. Figure 1 uses an illustrative scene. The adapted Multi comparison used the short activation path. A diagnostic failed one of 15 checks. The alternative path has no three-seed performance estimate. Source locations in an optional migration audit are checked by digest to avoid exposing account paths. No numerical observations were changed.

OpenAI Codex assisted with implementation and verification of training, evaluation, plotting and analysis scripts. The tables derive from experimental records. All intervals condition on the fitted models. The historical five-benchmark results and original 1,832-case sample are outside this archive.

## Interpretation of the reported comparisons

Table 3 compares separately trained configurations. Both RK4 and Discrete transfer scores. Table 4 changes the inference solver at fixed weights. Table 5 compares another six RK4 fits with score transfer or repeated resets during training and inference. The plan for these six fits was fixed before they began. Their 208 net gains include 190 on stems seen in training. Table S19e gives the interval for the 647 questions with unseen stems. The trajectory in Fig. 8 is an exploratory analysis chosen after observing the endpoint. It uses the earlier Table 3 weights and a single inference reset.

Multi in Table 3 uses the short path of the Qwen adaptation. This candidate missed one full-gradient direction check at update 81. Its longer-path comparator is a diagnostic within the same adaptation. See Evidence/Reproduction/README.md for the 100-update validation comparison and the archived path names. No numerical equivalence or recovery of the historical implementation is claimed.

## Main Figures 1–9 and Supplementary Figures S1–S4

Run the following command from this directory with Python 3, NumPy, Matplotlib and Pillow. The reference exports used Matplotlib 3.5.1 and Liberation Sans. The output directory can be changed freely. To include LZW TIFF copies, set TIFF=1 before invoking Python.

    python3 -B Artwork/draw.py . Artwork/scene.png rendered

The script creates PDF, SVG and preview files. Plotting requires no model, public dataset download or network connection. Artwork/scene.png is the scene in Fig. 1a, including the colored boxes. It contains no estimated attentions or test observations. Figures 1 and 2 are explanatory diagrams. Supplementary Appendix F identifies the other inputs. Artwork/captions.json stores the captions in LaTeX notation.

To check every data row in main Tables 3, 4 and 5 against the archive, run the following. The optional argument can point to the submitted manuscript.tex instead of the enclosed table extract.

    python3 -B Artwork/check_tables.py

Use Artwork/draw.py for the current artwork. Historical scripts archived under data/plots and Evidence/Revision retain the figure numbers of earlier drafts. The files under data and Evidence have not been altered to change those names. In this edition, the analytical collision, graph controls and four-way image task appear as S4, 4 and 5, respectively. The paired transfer and image-revision experiments are separate comparisons.

## Table S16f and the unseen-stem denominator

    python3 -B Evidence/Review/stem_audit.py . stem-check

This offline check uses the paired records, split identifiers and stem IDs already included in the archive. The output stem-check/stem_groups.csv should match Evidence/Review/stem_groups.csv. For the 487 eligible RK4 trials, the 14 stem clusters contain all directions and fitted seeds. Pointwise percentile intervals use 10,000 resamples (NumPy default_rng, seed 728). The figures retain the original 57-template grouping. The 647 questions with unseen stems in the full test set have 541 distinct stems. No new model predictions are used.
