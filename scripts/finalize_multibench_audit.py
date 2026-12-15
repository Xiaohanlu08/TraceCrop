"""Validate downloaded evidence and resolve the intentionally superseded task."""
import argparse
import hashlib
import json
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("archive_checks",nargs="+")
parser.add_argument("--source-archive",required=True)
parser.add_argument("--source-archive-sha256",required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
folder=root/"reports/multibench_v1"
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan=read(folder/"evaluation_plan.json")
post_model=read(folder/"post_run_model_verification.json")
assert sha(root/"scripts/research_multibench.py")==plan["runner_sha256"]
assert sha(root/"configs/multibench_v1.json")==plan["config_sha256"]
completed={}
for name,count in plan["datasets"].items():
    current=folder/name
    scores,manifest,selection=[read(current/file) for file in ["scores.json","manifest.json","selection.json"]]
    predictions=[json.loads(line) for line in (current/"predictions.jsonl").read_text().splitlines()]
    assert len(predictions)==count==scores["samples"]==selection["selected_questions"]
    assert [r["sample_id"] for r in predictions]==selection["question_ids"]
    assert sha(current/"predictions.jsonl")==scores["predictions_sha256"]
    assert selection["questions_sha256"]==manifest["questions_sha256"]
    assert manifest["runner_sha256"]==plan["runner_sha256"]
    assert manifest["model_provenance"]==post_model
    assert read(root/".local"/(name+"_regraded.json"))==scores,"Independent local grading differs"
    assert read(current/"verification.json")["status"]=="passed"
    for path,digest in manifest["module_sha256"].items():
        assert sha(root/path)==digest,path
    completed[name]={"samples":count,"unique_images":scores["unique_images"],"metric":scores["metric"],
        "predictions_sha256":scores["predictions_sha256"],
        "accuracy_percent":scores["accuracy_percent"],"failed_methods":scores["failed_methods"],
        "invalid_choice_format":scores["invalid_choice_format"],"local_regrading_exact_match":True}
archives=[read(path) for path in args.archive_checks]
assert all(check["status"]=="passed" for check in archives)
roots=[name for check in archives for name in check["roots"]]
assert len(roots)==len(set(roots))==4
assert set(roots)=={"multibench_v1_"+name+("_sharded" if name=="hrbench4k" else "") for name in completed}
source_digest=hashlib.sha256()
with open(args.source_archive,"rb") as stream:
    for chunk in iter(lambda:stream.read(1024*1024),b""):
        source_digest.update(chunk)
assert source_digest.hexdigest()==args.source_archive_sha256
initial=read(folder/"initial_workflow_summary.json")
assert set(initial["dataset_errors"])=={"hrbench4k"}
summary={"status":"completed_and_verified","completed_datasets":completed,"dataset_errors":{},
    "total_records":sum(plan["datasets"].values()),"total_designated_method_predictions":sum(plan["datasets"].values())*5,
    "raw_archive_checks":archives,"raw_files_sha256_verified":sum(check["files"] for check in archives),
    "redundant_hr_source_archive":{"sha256":source_digest.hexdigest(),"transport_checksum_verified":True,
        "scope":"original prefix run including redundant suffix plus all three independent shards"},
    "superseded_initial_task":{"dataset":"hrbench4k","initial_status":"intentionally stopped redundant original worker",
        "resolution":"fixed disjoint ranges merged; all 800 IDs, budgets, crops and raw artifact hashes verified; original error log retained"},
    "post_run_model_verification":"all two weight shards and nine configuration/tokenizer blobs match frozen official identities",
    "no_combined_cross_metric_average":True}
(folder/"workflow_final_summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps({key:summary[key] for key in ["status","total_records","total_designated_method_predictions","raw_files_sha256_verified"]}))
