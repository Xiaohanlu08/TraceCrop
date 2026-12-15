"""Freeze a development-selected cache policy before fresh inference and scoring."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
data=root/"data/fresh_validation_v4"
dev=root/"outputs/cache_dev81_v1"
score=json.loads((dev/"scores.json").read_text())
assert score["samples"]==81 and score["failed"]==0
choices=["cache_native","cache_adaptive","cache_fixed"]
winner=max(choices,key=lambda key:score["accuracy_percent"][key])
assert score["accuracy_percent"][winner]>score["accuracy_percent"]["vicrop"]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
fresh=json.loads((data/"image_provenance.json").read_text())["images"]
prior=json.loads((root/"data/fresh_validation500/image_provenance.json").read_text())["images"]
cached=Path("/mnt/hys/work/Mcot/data/source/VisReasonResolved/textvqa")
previous_hashes={sha(p) for p in cached.glob("*.jpg")}
previous_hashes.update(p["image_sha256"] for p in prior)
assert not previous_hashes.intersection(p["image_sha256"] for p in fresh)
assert all(sha(data/"images"/(p["image_id"]+".jpg"))==p["image_sha256"] for p in fresh)
integrity={"new_images":len(fresh),"overlap_by_sha256":0,"previous_unique_image_hashes":len(previous_hashes)}
(data/"content_integrity.json").write_text(json.dumps(integrity,indent=2))
methods=[{"name":"vicrop","kind":"baseline"},{"name":"selected","kind":winner}]
if winner!="cache_native":
    methods.append({"name":"cache_native","kind":"cache_native"})
config={"phase":"fresh-cache-confirmation-v4","methods":methods,
    "primary_comparison":"selected vs original vicrop; cache_native is a diagnostic ablation",
    "selection":"highest dev81 VQA among three cache allocations; deterministic listed order for ties",
    "selected_kind":winner,"dev_accuracy_percent":score["accuracy_percent"],
    "dev_scores_sha256":sha(dev/"scores.json"),"dev_predictions_sha256":sha(dev/"predictions.jsonl"),
    "fresh_selection_sha256":sha(data/"selection.json"),
    "runner_sha256":sha(root/"scripts/cached_research.py"),"cache_module_sha256":sha(root/"tracecrop/cached_inference.py")}
frozen=root/"configs/selected_cache_v4.json"
with frozen.open("x") as stream:
    stream.write(json.dumps(config,indent=2))
print(json.dumps({"stage":"frozen_before_inference","config_sha256":sha(frozen),"winner":winner,**integrity}),flush=True)
output=root/"outputs/fresh501_cache_v4"
command=[sys.executable,str(root/"scripts/run_isolated.py"),"--runner","cached_research",
    "--questions",str(data/"questions.jsonl"),"--model","/mnt/hys/work/Mcot/models/Qwen2.5-VL-3B-Instruct",
    "--upstream",str(root/"external/mllms_know"),"--config",str(frozen),"--output",str(output)]
for label in [data/"ground_truth.jsonl",root/"data/textvqa_official/val.json",root/"data/research_split/dev/ground_truth.jsonl",root/"data/fresh_validation500/ground_truth.jsonl"]:
    command.extend(["--deny-probe",str(label)])
subprocess.run(command,cwd=root,env={**os.environ,"CUDA_VISIBLE_DEVICES":"4","OMP_NUM_THREADS":"4","HF_HUB_OFFLINE":"1"},check=True)
subprocess.run([sys.executable,str(root/"scripts/evaluate_research_f3.py"),"--predictions",str(output/"predictions.jsonl"),
    "--labels",str(data/"ground_truth.jsonl"),"--reference",str(root/"external/m4c_evaluators.py"),"--family-size","1",
    "--output",str(output/"scores.json")],cwd=root,check=True)
print(json.dumps({"stage":"completed","scores":json.loads((output/"scores.json").read_text())["accuracy_percent"]}),flush=True)
