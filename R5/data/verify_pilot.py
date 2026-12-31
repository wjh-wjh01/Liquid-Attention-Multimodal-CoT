"""Check the paired records and the checkpoint inventory using the standard library.
This program does not load model weights or use a GPU. Run without -O.
"""
import json
import csv
import hashlib
from pathlib import Path
from statistics import fmean
from math import isclose

if not __debug__:
    raise RuntimeError("Assertions must be enabled.")
root = Path(__file__).resolve().parent
p = root / "pilot"

def obj(path):
    return json.loads((p / path).read_text(encoding="utf8"))

def lines(path):
    return [json.loads(t) for t in (p / path).read_text(encoding="utf8").splitlines()]

splits = obj("panels.json")["splits"]
checks = obj("full_input_checks.json")
assert (checks["unique_ids"], checks["unique_pixels"]) == (296, 296)
items = {}
for split, n in zip(("train", "dev", "test"), (256, 32, 8)):
    audit = checks["panels"][split]
    assert all(audit[k] for k in ("images_identical", "official_records_identical",
                                  "converted_rows_identical", "hf_lfs_sha256_verified"))
    panel = obj(split + ".items.json")
    assert audit["checked_rows"] == len(panel) == n
    assert [a["id"] for a in panel] == splits[split]["ids"]
    for a in panel:
        assert a["id"] not in items and a["official_exact_match"]
        items[a["id"]] = a
assert len(set(a["rgb_sha256"] for a in items.values())) == 296
with (p / "updates.csv").open(encoding="utf8", newline="") as f:
    logs = {a["run"]: a for a in csv.DictReader(f)}
opt = obj("optimizer_checks.json")
groups = ("rk4_12", "discrete_history_48")
assert set(logs) == set(groups)
initial, cfg, draws = set(), [], []
for name, method, steps, peak in zip(groups, ("rk4", "discrete"), (12, 48), (15792.58, 15800.38)):
    env = obj(name + "_config.json")
    cfg.append(env["config"])
    assert (cfg[-1]["method"], cfg[-1]["steps"]) == (method, steps)
    assert env["device"] == "cuda" and "5090" in env["gpu"]
    for filename, sha in env["sources"].items():
        assert hashlib.sha256((p / "implementation/src/ctmcot" / filename).read_bytes()).hexdigest() == sha
    log = logs[name]
    initial.add(log["initial_trainables_and_all_lora_sha256"])
    assert [int(log[k]) for k in ("exit_code","optimizer_updates","adam_step","microbatch","accumulation","active_parameters")] == [0,1,1,1,64,28159504]
    assert all(log[k] == "" for k in ("test_accuracy", "validation_accuracy", "flops", "inference_latency_ms"))
    trial = lines(name + "_draws.jsonl")
    assert len(trial) == 64 and len({x["id"] for x in trial}) == 56
    assert isclose(fmean(x["loss"] for x in trial), float(log["loss"]), abs_tol=1e-6)
    for i, x in enumerate(trial):
        assert (x["index"], x["seed"]) == (i, i + 77)
        assert x["id"] in splits["train"]["ids"]
        assert [items[x["id"]]["sha256"]] == x["image_sha256"]
        assert x["forward_entries"] == x["solver_nfe"] == x["backward_reentries"] == 48
        assert x["combined_entries"] == 96
    for col, field, n in (("forward","forward_entries",3072), ("backward","backward_reentries",3072), ("combined","combined_entries",6144)):
        assert sum(x[field] for x in trial) == int(log[col + "_per_update"]) == n
    draws.append([(x["index"],x["seed"],x["id"],x["image_sha256"]) for x in trial])
    for kind in ("allocated","reserved"):
        for phase in ("load","optimizer","whole"):
            key = phase + "_" + kind
            assert isclose(int(log[key+"_bytes"]) / 2**20, float(log[key+"_MiB"]), abs_tol=1e-5)
        assert int(log["whole_"+kind+"_bytes"]) == max(int(log[phase+"_"+kind+"_bytes"]) for phase in ("load","optimizer"))
    assert round(float(log["optimizer_allocated_MiB"]), 2) == peak
    assert opt[name]["adam_states_at_step_one"] == opt[name]["active_parameter_tensors"] == 140
    assert opt[name]["all_saved_values_finite"] and float(log["after"]) != float(log["before"])
    print(name, "one optimizer update, 3072 + 3072 field entries, peak allocated", peak, "MiB")
assert set(cfg[0]) == set(cfg[1])
assert {key for key in cfg[0] if cfg[0][key] != cfg[1][key]} == {"method", "steps"}
pair = opt["pair"]
assert draws[0] == draws[1] and initial == {pair["initial_trainables_and_all_lora_sha256"]}
assert len(pair["differing_names"]) == pair["differing_active_tensors_between_groups_after_step"] == 84
assert pair["frozen_vision_lora_tensors_identical"] == 96
h = lines("history.jsonl")
assert len(h) == 64
transitions = 0
for i, row in enumerate(h):
    assert (row["index"],row["id"]) == (i, draws[1][i][2])
    assert len(row["reads"]) == 48
    for k, check in enumerate(row["reads"]):
        assert check["step"] == k+1 and check["read_persistent"]
        if k > 0:
            assert check["prev_output_identical_unmodified"] is True
            transitions += 1
assert transitions == int(logs[groups[1]]["history_transitions"]) == 3008
assert [round(h[0]["reads"][j]["score_abs_max"],5) for j in (0,1,-1)] == [0,0.06088,0.76282]
print("Discrete score transfer verified for", transitions, "transitions in 64 paired draws.")
keys = set(obj("expected-attention.json"))
base = obj("mcout.json")
assert len(keys) == 12 and not base["full_model_loaded"] and not base["generate_attempted"]
assert {a["candidate"] for a in base["candidates"]} == {"VQAv2","ScienceQA","MMMU"}
for cand in base["candidates"]:
    inventory = obj(cand["candidate"] + ".model-keys.json")
    assert len(inventory) == cand["checkpoint_model_keys"]
    matched = [k for k in inventory if any(k == x or k.endswith("." + x) for x in keys)]
    assert not matched and cand["attention_missing"] == 12 and not cand["trained_multi_verified"]
    print(cand["candidate"], "0 of 12 expected attention keys present. Generation untested.")
print("PASS. Record consistency only. No accuracy, latency or FLOPs estimate.")
