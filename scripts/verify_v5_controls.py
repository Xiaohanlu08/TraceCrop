"""Check prior actual controls and development-only signal/cost evidence."""
import hashlib
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
read=lambda p:[json.loads(line) for line in p.read_text().splitlines()]
source=root/"outputs/reliability_dev501_v1"
new=read(source/"predictions.jsonl")
old=read(root/"outputs/fresh501_baseline_v1/predictions.jsonl")
budget=read(root/"outputs/fresh501_budget_v1/predictions.jsonl")
assert [r["sample_id"] for r in new]==[r["sample_id"] for r in old]==[r["sample_id"] for r in budget]
for i,(a,b,c) in enumerate(zip(new,old,budget)):
    assert a["image_sha256"]==b["image_sha256"]==c["image_sha256"]
    for name in ["direct","vicrop"]:
        for key in ["answer","bbox","final_visual_tokens","standalone_prefill_visual_tokens"]:
            assert a["predictions"][name][key]==b["predictions"][name][key],(i,name,key)
    for key in ["answer","final_visual_tokens","standalone_prefill_visual_tokens"]:
        assert a["predictions"]["budget_direct"][key]==c["predictions"]["selected"][key],(i,key)
    assert np.array_equal(np.load(source/str(i)/"attention.npy"),np.load(root/"outputs/fresh501_baseline_v1"/str(i)/"attention.npy"))
dev=read(root/"outputs/reliability_dev81_v1/predictions.jsonl")
previous=read(root/"outputs/layer_dev81_v1/predictions.jsonl")
assert [r["sample_id"] for r in dev]==[r["sample_id"] for r in previous]
for a,b in zip(dev,previous):
    for name in ["direct","vicrop","layer34"]:
        for key in ["answer","bbox","final_visual_tokens"]:
            assert a["predictions"][name][key]==b["predictions"][name][key]
report={"status":"passed","expanded_dev501_native_original_and_fixed3N_answers_and_visual_budgets_exact":True,
    "expanded_dev501_original_attention_maps_exact":True,"dev81_original_and_layer34_controls_exact":True,
    "predictions_sha256":hashlib.sha256((source/"predictions.jsonl").read_bytes()).hexdigest(),
    "timing_limitation":"Shared reference processor tensors are reused by the original control; method ledger excludes some shared setup and is NOT a comparable end-to-end latency benchmark.",
    "memory_limitation":"Shared-run peak accounting includes resident common input tensors; not isolated method process peaks."}
(root/"reports/reliability_dev501_v1/control_parity.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
