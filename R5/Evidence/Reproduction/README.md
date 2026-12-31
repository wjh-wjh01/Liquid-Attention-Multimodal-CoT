# Reproducing the additional 7B comparisons

Start at the archive root. Keep a read-only copy. The following CPU commands read the archived outcomes and require Python 3.10+ and NumPy. Use ordinary Python without optimization flags.

    python3 -I -B Evidence/reproduce.py
    python3 -I -B Evidence/Training/verify.py
    python3 -I -B Evidence/Instant/verify.py
    python3 -I -B Evidence/Reproduction/verify.py

The four scripts cover the primary table, pairing and split checks, the dedicated instantaneous control, the paired reset and order denominators, recorded hours and the Multi source map. For the 33 additional cross-device checks performed on 28 December 2026, device-repeats.csv lists both file digests and per-condition counts. Devices 23 and 56 denote the RTX 5090 and RTX 4090. The 54,604 comparisons cover 24 expanded conditions and nine instantaneous conditions, with 606 changed choices. These technical repeats do not enter the 134,028 formal text observations or add independent training seeds. Historical five-benchmark claims remain withdrawn.

## Inputs and environment

Use a fresh working copy outside the archive, an isolated Python 3.11.13 environment and Training/requirements.txt. Follow Training/README.md to rebuild panel-01 and obtain the exact local qwen and clip snapshots. The adapters require those names under MODELS. Use separate writable directories for each replay, selecting a reserved, idle single GPU. The portable adapters have no access to the authors' schedulers. No simulation controller, network credentials, source images or third-party weights are included. Do not use any untrusted checkpoints. Do not compare results from the unit-test fixtures to experiment outcomes.

    cd Evidence/Reproduction
    export PANEL=/absolute/path/to/data/panel-01
    export MODELS=/absolute/path/to/models
    export OUT=/absolute/path/to/empty-output
    export CUDA_VISIBLE_DEVICES=0
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    export OMP_NUM_THREADS=1

## Multi

Obtain [OmniMod_base.py at the frozen commit](https://github.com/Hanhpt23/OmniMod/blob/516b860108d80c27f56c642700f518d62943a046/OmniMod/models/OmniMod_base.py) under its upstream terms. Set MCOUT_SOURCE to that local file. multi.py verifies the LF-normalized SHA-256 recorded as SHA and loads only MultimodalLatentAttention. No other code from the repository is imported. No patch to that class is needed. The local wrapper supplies the CLIP projection, image prefix, ten latent calls, differentiable cache, choice and solution objectives. engine.py implements AdamW, selection and prediction. formal.json contains the three training manifest extracts including original source and input digests. Multi/engine.py, multi.py, ctdata.py and protocol.py are byte-identical to the formal versions. execution.py retains the unmodified activation routing and memory checks. The offline launcher replaces host locks, private scheduling and dashboard calls, yielding new run IDs.

    export MCOUT_SOURCE=/absolute/path/to/OmniMod_base.py
    python -B Multi/test_multi.py
    python -B Multi/launch.py check --panel "$PANEL" --models "$MODELS" --source "$MCOUT_SOURCE"
    python -B Multi/launch.py smoke --panel "$PANEL" --models "$MODELS" --source "$MCOUT_SOURCE" --output "$OUT/multi"
    for action in train test; do
      for seed in 13 21 42; do
        python -B Multi/launch.py "$action" --seed "$seed" --panel "$PANEL" --models "$MODELS" --source "$MCOUT_SOURCE" --output "$OUT/multi" || exit 1
      done
    done

### Which Multi path produced the reported results?

Both execution paths belong to our Qwen adaptation. The names original and baseline in archived files refer to its longer path. Neither name identifies an upstream model run. The one-update smoke check uses the longer path. The three formal seeds (13, 21 and 42) use the short path from update 1, as recorded in Multi/formal.json and Multi/authorization.json. The short path retains eligible latent activations and answer segments of at most 32 tokens when memory permits. Longer segments are recomputed without truncation.

The short candidate passed 14 of 15 preliminary checks. At update 81, the full-gradient direction check failed. In Multi/prior.json, step1_all_gradient_1_minus_cos has candidate_mean 0.000245249 versus control_max 0.000211833. These values compare the short candidate with five longer-path repeats and the largest distance among the ten pairs of repeats. We did not establish numerical equivalence.

At update 100 of seed 42, the short and longer paths answered 1,172 and 1,177 of the same 1,719 validation questions correctly and disagreed on 294 choices. This diagnostic reused the formal short trajectory. The longer trajectory was diagnostic only. Neither validation result entered checkpoint selection. See ../multi-implementation-dev-only.json and ../multi-trajectory-link.json. The 88.53% test mean in Table 3 is for the short Qwen adaptation. The historical branch remains unidentified.

## Instantaneous control and the between-step follow-up

The Instant folder matches the dedicated training path in ../Instant/dynamics.py and longrun.py. It recomputes the scores, reuses the rate projection for temperature, disables diffusion and reads the last fourth-stage context. The generic instantaneous branch under Training and the mid-course intervention in Table S16 answer other questions. BetweenSteps contains the two new RK4 arms and the plan frozen before launch. Each arm retains within-step integration. Only carry_scores changes between arms. Each pair shares a seed. The frozen plan assigned both arms to one GPU per seed. The seed 13 reset run moved from host 48 to host 23 after update 1,490. Both used an RTX 5090 with different drivers. Seeds 21 and 42 each stayed on one GPU. Reset ran first for seed 21 and carry first for seeds 13 and 42. The execution log and checkpoint comparison are in Evidence/History/Execution. To check the code and panel without training run

    python -B BetweenSteps/check.py
    python -B Instant/launch.py instant --check --seed 13 --models "$MODELS" --panel "$PANEL"
    python -B BetweenSteps/launch.py reset --check --seed 21 --models "$MODELS" --panel "$PANEL"

For each seed and arm on its assigned device run the following with the desired values of family, arm and seed. Use Instant with instant, or BetweenSteps with carry or reset. Exit 76 requests a fresh process after update one or before testing. Exit 75 indicates a pause. A PAUSE file in the arm-specific job directory requests a stop. Other failures require investigation before resuming.

    family=BetweenSteps
    arm=carry
    seed=13
    while true; do
      rc=0
      python -B "$family/launch.py" "$arm" --seed "$seed" --panel "$PANEL" --models "$MODELS" --output "$OUT/controls" || rc=$?
      if [ "$rc" -eq 76 ]; then continue; fi
      if [ "$rc" -ne 0 ]; then exit "$rc"; fi
      break
    done

Both families use 3,000 updates, validation at 2,250, 2,500, 2,750 and 3,000 and the earliest maximum. The saved checkpoint and optimizer are read back in a new process. Original execution uses native floating-point arithmetic. Exact results can vary across runs and hardware. The portable launchers have passed CPU input and component checks. We have not run an additional full 7B replication through these portable entry points. No pending fits contribute to the tables.
