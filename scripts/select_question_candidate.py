"""Freeze one V2 method solely from the original development split."""
import hashlib
import json
from pathlib import Path
import sys

run,output=map(Path,sys.argv[1:])
manifest=json.loads((run/"manifest.json").read_text())
assert manifest["config"]["phase"]=="development-question-readout-v2"
scores=json.loads((run/"scores.json").read_text())
assert scores["failed"]==0
assert hashlib.sha256((run/"predictions.jsonl").read_bytes()).hexdigest()==scores["predictions_sha256"]
candidates=[m for m in manifest["config"]["methods"] if m["kind"] in ["question","multi"]]
winner=max(candidates,key=lambda m:scores["accuracy_percent"][m["name"]])
baseline=scores["accuracy_percent"]["vicrop"]
output.mkdir(parents=True,exist_ok=False)
selection={"phase":"development-only-v2-selection","winner":winner,
    "winner_dev_score":scores["accuracy_percent"][winner["name"]],"baseline_dev_score":baseline,
    "dev_predictions_sha256":scores["predictions_sha256"],"confirmation_scores_accessed":False,
    "rule":"highest V2 question/multi candidate by dev soft VQA; ties use fixed config order"}
(output/"selection.json").write_text(json.dumps(selection,indent=2))
if selection["winner_dev_score"]<=baseline:
    print(json.dumps(selection),flush=True)
    sys.exit(2)
config={"phase":"frozen-confirmation-v2","layers":manifest["config"]["layers"],
    "fusion_layers":manifest["config"]["fusion_layers"],"dev_selection_sha256":hashlib.sha256((output/"selection.json").read_bytes()).hexdigest(),
    "methods":[{"name":"direct","kind":"direct"},{"name":"vicrop","kind":"baseline"},
        {"name":"random_padded","kind":"random"},{"name":"highres_padded","kind":"highres"},{**winner,"name":"selected"}]}
(output/"confirmation_config.json").write_text(json.dumps(config,indent=2))
print(json.dumps(selection,indent=2),flush=True)
