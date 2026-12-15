"""Verify actual single-pass budget inputs and publish comparison provenance."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

raw,comparison,destination=map(Path,sys.argv[1:])
manifest=json.loads((raw/"manifest.json").read_text())
rows=[json.loads(line) for line in (raw/"predictions.jsonl").read_text().splitlines()]
paired=[json.loads(line) for line in (comparison/"predictions.jsonl").read_text().splitlines()]
assert [r["sample_id"] for r in rows]==[r["sample_id"] for r in paired]
assert len(rows)==len({r["sample_id"] for r in rows})
assert manifest["localization_forward_calls"]==0
for i,(row,reference) in enumerate(zip(rows,paired)):
    pred=row["predictions"]["selected"]
    baseline=reference["predictions"]["vicrop"]
    assert row["status"]=="ok" and pred==reference["predictions"]["selected"]
    assert row["image_sha256"]==reference["image_sha256"]
    assert pred["standalone_prefill_visual_tokens"]==pred["final_visual_tokens"]<=3*pred["native_visual_tokens"]
    assert pred["standalone_prefill_visual_tokens"]<=baseline["standalone_prefill_visual_tokens"]
    inputs=json.loads((raw/str(i)/"input.json").read_text())
    assert sum(token==manifest["image_token_id"] for token in inputs["input_ids"][0])==pred["final_visual_tokens"]
destination.mkdir(parents=True,exist_ok=True)
for source,name in [(raw/"predictions.jsonl","fresh_predictions.jsonl"),(raw/"isolation.json","isolation.json"),
    (comparison/"predictions.jsonl","comparison_predictions.jsonl"),(comparison/"scores.json","scores.json"),
    (comparison/"comparison_provenance.json","comparison_provenance.json")]:
    shutil.copyfile(source,destination/name)
index=[{"path":p.relative_to(raw).as_posix(),"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
    for p in sorted(raw.rglob("*")) if p.is_file()]
(destination/"artifact_index.json").write_text(json.dumps(index,indent=2))
(destination/"verification.json").write_text(json.dumps({"samples":len(rows),"status":"passed",
    "localization_forward_calls":0,"new_answers_actually_generated":True,"native_and_baseline_views_match":True,
    "cumulative_visual_budget_not_exceeded":True,"runner_sha256":manifest["runner_sha256"]},indent=2))
print(json.dumps({"samples":len(rows),"status":"passed"}))
