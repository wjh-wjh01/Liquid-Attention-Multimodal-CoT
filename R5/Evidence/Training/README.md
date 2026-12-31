# Reproducing the six persistent ScienceQA fits

## Audit the published measurements without a GPU

Keep the original archive intact. From its root, run the following with Python 3 and NumPy. The authors verified the export with Python 3.10 and NumPy 1.21.5. These commands do not need models, personal paths or network access.

    sha256sum -c --quiet SHA256SUMS
    python3 -B Evidence/reproduce.py

The second command rechecks the prediction table, errors, all item-level validation predictions (41,256 for six fits or 61,884 for nine) in ../validation-answers.csv, four validation summaries per fit, checkpoint selection, paired differences, image-group bootstrap, graph examples, times and work counts. It also runs Training/verify.py. That independent audit checks the code digests, 32 segments, host linkage, 18,000 committed updates, six first-step restore receipts, activation boundaries and the ordered draws. It reproduces the exploratory text-overlap analysis from anonymous template and image identifiers. The published summary is in Evidence/verification.txt. No model executes in this audit.

## Inspect the sampling schedule and rebuild the data

For all commands below, copy only this Training directory to an empty, writable location and work in the copy. Use an isolated Python 3.11.13 environment without optimization flags. The sampler check only requires Pillow. Preparation also requires PyArrow. Install the recorded versions from requirements.txt. Use the CUDA 12.8 PyTorch distribution for a new fit. The package list records direct dependencies and measured versions. It is not a lock of every transitive dependency.

    python -B replay.py check

This loads the distributed configuration and sampler and compares the 9,000 ordered batches with both journals. Each pair shares 64 draws with replacement. The sampler sorts string IDs lexicographically and seeds a fresh Python Random with the string ctmcot:{seed}:{update}. Each hash covers a compact UTF-8 JSON array of dataset and ID pairs followed by a newline. The two arms therefore have 576,000 paired positions, or 1,152,000 individual example presentations.

Obtain authorized copies of the following five files. Put them together in one input directory. input-sources.json lists the three exact Parquet basenames and all five SHA-256 digests.

- lupantech/ScienceQA at 2cbf8318e07b9ece895bb2ae605e71e38d623264, data/scienceqa/problems.json and data/scienceqa/pid_splits.json.
- derek-thomas/ScienceQA at f18b0a70359ebfb41f658fd564208d0355b013f4, the train, validation and test Parquet files.

    export SCIENCEQA_DIR=/absolute/path/to/five/files
    python -B replay.py prepare
    python -B replay.py check --panel data/panel-01

Preparation refuses to replace an existing panel. It verifies source records, preserves test images first and validation images second, and writes splits, per-image audit files and exclusions. The resulting train, validation and test JSONL files must match the recorded digests. The panel check also regenerates each of the 8,462 template assignments. IDs follow first appearance in train, validation and test order. A template is the exact question, context (empty if absent) and ordered choices. Images, solutions and labels do not define templates. The main interval uses 1,799 image groups. The post hoc check connects test items by shared images or templates and resamples 1,587 components, keeping the fitted seeds fixed. switch-design.csv records the 93 planned pairs only.

## Optional new training on a separate host

The following commands require an available dedicated 5090 with native bfloat16 support, substantial free storage and the recorded software stack. Use a fresh working copy with its own runs, logs, reports and control directories. Never point the copy at a running experiment or share its output folders. The launcher does not manage host leases, simulation jobs or multi-host scheduling. The archive contains no pretrained weights, trained checkpoints, private machine identifiers, training images or credentials.

Place the pinned Qwen/Qwen2.5-7B-Instruct snapshot and its tokenizer under models/qwen and openai/clip-vit-large-patch14 under models/clip. See config.toml for full revisions and model-files.json for the required hashes. The launcher checks all weight files before any GPU command. It keeps model access offline. Expose one GPU only. REPLAY_GPU_UUID optionally restricts it to a specific local card.

    export OMP_NUM_THREADS=3
    export CUDA_VISIBLE_DEVICES=0
    python -B replay.py warmup rk4-13
    python -B replay.py warmup rk4-13
    python -B replay.py interim rk4-13
    python -B replay.py train rk4-13
    python -B replay.py test rk4-13

Run one command at a time. The first warmup intentionally exits with code 75 at update 1. Inspect logs and repeat warmup in a new process to verify the parameter and Adam tensors and stop at update 100, again with code 75. The interim development score never selects a checkpoint. Training resumes from the latest checkpoint. If interrupted, inspect the event reason, clear only your own pause request when ready, and repeat the interrupted command. A control/PAUSE file requests a safe pause. The current wrapper adds rotating recovery checkpoints every 10 updates to the permanent 50-update schedule. Keep the directory intact through evaluation. Training selects the earliest maximum validation accuracy among updates 2,250, 2,500, 2,750 and 3,000. Test uses that checkpoint.

Repeat for discrete-13, rk4-21, discrete-21, rk4-42 and discrete-42. After all six tests run the following from the same copy.

    python -B replay.py analysis

Compare reports/paired_accuracy.json, reports/paired_audit.csv and reports/errors.jsonl with the archived tables. These commands specify a new execution. The export was checked by CPU sampling, split regeneration and recomputation from recorded predictions. It does not include a new end-to-end GPU retraining or promise bitwise agreement.

## Relating the portable entry point to the original executions

- source-map.json distinguishes original and distributed hashes. The original solver, sampler, loss, optimizer, activation hook and current job and checkpoint wrappers are included. Only the device binding in longrun.py, model roots in config.toml, local input and verification steps in prepare.py and the host B excerpt were adapted. Preparation ends at verified partitions and omits the original machine's subsequent tokenizer preflight. replay.py and verify.py are new audit tools.
- receipts/runs.json gives the effective per-fit configuration with normalized model paths, input journal digests, paired initialization and restart evidence. receipts/steps.csv records ordered draw hashes, stage, learning rates and retention. Empty entries for the retention cap precede its activation. Committed update timings, device allocations and call counts are in ../committed-updates.csv.
- receipts/segments.csv maps contiguous update ranges to original commands, host, wrapper and receipt digests. The companion launches.json contains the normalized launch and policy receipts. All 20 host A segments used offline mode with three OpenMP threads. The retained source files in history document earlier checkpoint policies. The first two launch records predate the descriptive first-update-check field in the final plan. The portable run uses the current wrapper throughout. It reproduces the scientific schedule without reconstructing the historical interruption times or file rotation history.
- Host B contributed seed 42 updates 101–650 for RK4 and 101–3,000 for Discrete. receipts/host_B.json is a reduced record of 18 launch receipts. Only 12 link to committed segments. Missing historical driver values remain blank. The host B adapter is an inspection excerpt, with site-specific paths, leasing and device identity removed. A single host can run both methods. The observed times cannot isolate a host effect.
- The shared base configuration enables recomputation. The wrapper reads activation-policy.json and installs scripts/ct_activation.py starting at updates 101, 101 and 42 for seeds 13, 21 and 42 in each pair. The solver then retains activations. Complete language-model calls fitting a cumulative limit of 480 tokens per example retain their activations too. This limit does not truncate examples. Backward solver re-entries fall to zero at the first affected update.
- This directory covers only RK4-12 and Discrete-48. Earlier pilot code elsewhere in the archive is separate. All estimates are conditional on the observed fits. The historical MCOUT branch and the selection of the 1,832 manual cases remain unidentified.
