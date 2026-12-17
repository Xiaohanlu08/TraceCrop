"""Freeze image-disjoint official-val eligibility, independent of answer scores."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
annotation=root/"data/textvqa_official/val.json"
records=json.loads(annotation.read_text())["data"]
by_question={str(row["question_id"]):row["image_id"] for row in records}
excluded={p.stem for p in Path("/mnt/hys/work/Mcot/data/source/VisReasonResolved/textvqa").glob("*.jpg")}
for name in ["fresh_validation500","fresh_validation_v4","final_validation_v4"]:
    excluded.update(json.loads((root/"data"/name/"selection.json").read_text())["image_ids"])
prior_hashes=set()
sources=[]
invalid_tails=0
for path in sorted((root/"outputs").rglob("predictions.jsonl")):
    content=path.read_bytes()
    sources.append({"path":str(path.relative_to(root)),"sha256":hashlib.sha256(content).hexdigest()})
    for line in content.decode().splitlines():
        try:
            row=json.loads(line)
        except json.JSONDecodeError:
            invalid_tails+=1
            continue
        sid=str(row.get("sample_id",""))
        if sid in by_question:
            excluded.add(by_question[sid])
        if row.get("image_sha256"):
            prior_hashes.add(row["image_sha256"])
remaining=[row for row in records if row["image_id"] not in excluded]
assert len(remaining)>=1000,len(remaining)
proof={"phase":"untouched-native-evidence-confirmation-eligibility","image_ids":sorted(excluded),
    "prior_image_sha256":sorted(prior_hashes),"all_past_prediction_sources":sources,
    "invalid_json_tails_in_retained_interrupted_sources":invalid_tails,
    "remaining_questions":len(remaining),"remaining_image_groups":len({r["image_id"] for r in remaining}),
    "annotation_sha256":hashlib.sha256(annotation.read_bytes()).hexdigest(),"selection_uses_answers":False,
    "selection_seed":20261224,"minimum_questions":1000,"sampling":"unseen image groups; include complete question groups"}
path=root/"data/native_evidence_confirmation_exclusion.json"
with path.open("x") as stream:
    json.dump(proof,stream,indent=2)
print(json.dumps({"stage":"eligibility_frozen","excluded_image_ids":len(excluded),"remaining_questions":len(remaining),"remaining_images":proof["remaining_image_groups"]}),flush=True)
