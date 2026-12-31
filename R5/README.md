# CT-MCoT · R5 replication files

**Continuous-Time Dynamics for Multimodal Chain-of-Thought Reasoning**

This directory contains the code and archived measurements for the revised 7B experiments, graph controls and image-retrieval analysis. All commands below start in `R5/`. The CPU example elsewhere in this repository is a separate implementation.

## Check the results without a GPU

Use Python 3.10 or later with NumPy installed. Keep assertions enabled. No model download, network connection or training is needed for the following checks.

```bash
cd R5
sha256sum --quiet -c SHA256SUMS
python3 -I -B Evidence/AllFits/verify.py
python3 -I -B Artwork/check_tables.py
python3 -I -B Evidence/Review/verify.py
```

The first analysis checks 18 fits, 72 validation evaluations and 36,306 selected test responses. These reuse 2,017 ScienceQA questions. The 4,256 incorrect responses involve 622 distinct questions. Each fit used one of three seeds (13, 21 and 42). The archive keeps unavailable measurements empty.

## Find a result

| Question | Files to inspect |
| --- | --- |
| What was evaluated and which checkpoints were selected? | [Fit ledger](Evidence/AllFits/fits.csv), [validation](Evidence/AllFits/validation.csv), [error ledger](Evidence/AllFits/errors.csv), [units](Evidence/AllFits/README.md) |
| How do the four 7B configurations compare? | [Table 3](Evidence/AllFits/summary.json), [paired contrasts](Evidence/contrasts.csv), [instantaneous control](Evidence/Instant/) |
| What happens when only the inference solver changes? | [Table 4](Evidence/CrossSolver/README.md) |
| What happens when scores are cleared at step boundaries? | [Table 5](Evidence/History/), [within-seed pairs](Evidence/History/Diagnostics/paired.csv), [sensitivity and refits](Evidence/Review/README.md) |
| How do answers change after an image switch? | [Readouts](Evidence/Revision/results/switch_trajectory.csv), [first hits](Evidence/Review/switch_counts.csv), [14 stem groups](Evidence/Review/stem_groups.csv) |
| Where are the graph and retrieval controls? | [Graph states and code](data/analysis/), [retrieval](data/visual/), [paired records](data/paired/) |
| How do I reproduce the artwork? | [Plotting code](Artwork/draw.py), [figure inputs and instructions](Replication_README.md) |
| How do I reproduce or inspect training? | [Primary models](Evidence/Training/README.md), [additional comparisons](Evidence/Reproduction/README.md), [input hashes](Evidence/Training/input-sources.json) |

Tables 3 and 5 use separate training runs. Table 3 compares two score-carrying update rules and two other configurations. Table 5 changes score transfer while keeping RK4 fixed. Clearing scores also interrupts their gradient path. Figure 8 uses the earlier Table 3 models with a single reset at inference. The 7B Multi baseline uses the short-path Qwen adaptation, with the diagnostic discrepancy documented [here](Evidence/Reproduction/README.md).

## Scope and reuse

[Full reproduction guide](Replication_README.md) · [Analysis index](Evidence/README.md) · [File checksums](SHA256SUMS)

Run the plotting instructions with Matplotlib and Pillow in addition to NumPy. New training needs a separate environment and authorized copies of ScienceQA, Qwen2.5-7B-Instruct and CLIP ViT-L/14. The Multi adapter also requires the pinned upstream module. The training guides specify versions, checksums and access routes. This archive distributes derived measurements and implementation files. It excludes the ScienceQA source images and pretrained or fine-tuned weights. The illustrative scene in Figure 1 is independent of the test results. Existing license notices apply to their respective files. Obtain third-party software, models and data under their own terms.

To reference this version, record the Git commit ID along with the manuscript title and the R5 directory. A local change to line endings can cause a checksum mismatch.
