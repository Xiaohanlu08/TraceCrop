"""Redistribute only unfinished questions; preserve all interrupted evidence.

No labels are read until every frozen question has exactly one prediction.
This scheduling operation does not select rows based on correctness.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

parser=argparse.ArgumentParser()
parser.add_argument("--partial-pid",type=int,required=True)
parser.add_argument("--parent-pid",type=int,required=True)
parser.add_argument("--gpu3-wait-pid",type=int,required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
partial=root/"outputs/fresh501_cache_v4"
data=root/"data/fresh_validation_v4"
frozen=root/"configs/selected_cache_v4.json"
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(frozen)=="38d10f30a57abef125d2f3fee3dbb4a416ef31fadc433b59ff6c04ff09efcc6a"
proc=Path("/proc")/str(args.partial_pid)
command=(proc/"cmdline").read_bytes().decode().split("\0")
assert command[command.index("--output")+1]==str(partial)
assert command[command.index("--runner")+1]=="cached_research"
assert f"PPid:\t{args.parent_pid}\n" in (proc/"status").read_text()
os.kill(args.partial_pid,signal.SIGTERM)
def alive(pid):
    path=Path("/proc")/str(pid)/"stat"
    return path.exists() and path.read_text().split(") ",1)[1].split()[0]!="Z"
while alive(args.partial_pid):
    time.sleep(0.2)
read=lambda p:[json.loads(line) for line in p.read_text().splitlines()]
questions=read(data/"questions.jsonl")
prefix=read(partial/"predictions.jsonl")
assert 0<len(prefix)<len(questions)==501
assert [r["sample_id"] for r in prefix]==[q["sample_id"] for q in questions[:len(prefix)]]
assert all(r["status"]=="ok" for r in prefix)
staging=root/"data/cache_v4_parallel"
staging.mkdir(exist_ok=False)
remaining=questions[len(prefix):]
shards=[remaining[i::3] for i in range(3)]
for i,rows in enumerate(shards):
    (staging/f"shard{i}.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
assembly={"reason":"resource scheduling only; no correctness-based selection or stopping",
    "frozen_config_sha256":sha(frozen),"original_questions_sha256":sha(data/"questions.jsonl"),
    "preserved_prefix_samples":len(prefix),"preserved_prefix_predictions_sha256":sha(partial/"predictions.jsonl"),
    "shard_samples":[len(s) for s in shards],"shard_question_sha256":[sha(staging/f"shard{i}.jsonl") for i in range(3)],
    "gpus":[0,3,4],"original_partial_source":partial.name}
(staging/"assembly_plan.json").write_text(json.dumps(assembly,indent=2))
print(json.dumps({"stage":"parallel_plan_frozen",**assembly}),flush=True)
def launch(i,gpu):
    output=root/"outputs"/f"fresh501_cache_v4_shard{i}"
    command=[sys.executable,str(root/"scripts/run_isolated.py"),"--runner","cached_research",
        "--questions",str(staging/f"shard{i}.jsonl"),"--model","/mnt/hys/work/Mcot/models/Qwen2.5-VL-3B-Instruct",
        "--upstream",str(root/"external/mllms_know"),"--config",str(frozen),"--output",str(output)]
    for label in [data/"ground_truth.jsonl",root/"data/textvqa_official/val.json",root/"data/research_split/dev/ground_truth.jsonl",root/"data/fresh_validation500/ground_truth.jsonl"]:
        command.extend(["--deny-probe",str(label)])
    with (root/f"fresh_cache_shard{i}.log").open("x") as log:
        process=subprocess.Popen(command,cwd=root,env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"4","HF_HUB_OFFLINE":"1"},stdout=log,stderr=subprocess.STDOUT)
    print(json.dumps({"stage":"shard_started","shard":i,"gpu":gpu,"samples":len(shards[i]),"pid":process.pid}),flush=True)
    return output,process
processes=[launch(0,0),launch(2,4)]
while alive(args.gpu3_wait_pid):
    time.sleep(5)
processes.append(launch(1,3))
for output,process in processes:
    assert process.wait()==0,output.name
assert sha(partial/"predictions.jsonl")==assembly["preserved_prefix_predictions_sha256"]
sources=[partial]+[root/"outputs"/f"fresh501_cache_v4_shard{i}" for i in range(3)]
baseline_manifest=json.loads((partial/"manifest.json").read_text())
collected={}
proof=[]
for source in sources:
    manifest=json.loads((source/"manifest.json").read_text())
    for key in ["config","runner_sha256","cache_module_sha256","generation_config","model_provenance"]:
        assert manifest[key]==baseline_manifest[key],(source,key)
    rows=read(source/"predictions.jsonl")
    for index,row in enumerate(rows):
        assert row["sample_id"] not in collected and row["status"]=="ok"
        collected[row["sample_id"]]=(row,source,index)
    proof.append({"source":source.name,"predictions_sha256":sha(source/"predictions.jsonl"),
        "samples":len(rows),"isolation":json.loads((source/"isolation.json").read_text())})
assert len(collected)==501 and set(collected)=={q["sample_id"] for q in questions}
completed=root/"outputs/fresh501_cache_v4_completed"
completed.mkdir(exist_ok=False)
ordered=[]
for i,q in enumerate(questions):
    row,source,index=collected[q["sample_id"]]
    ordered.append(row)
    shutil.copytree(source/str(index),completed/str(i))
assembly["sources"]=proof
assembly["all_501_ids_exactly_once"]=True
(completed/"predictions.jsonl").write_text("".join(json.dumps(row)+"\n" for row in ordered))
(completed/"manifest.json").write_text(json.dumps({**baseline_manifest,"assembly":assembly},indent=2))
(completed/"assembly.json").write_text(json.dumps(assembly,indent=2))
(completed/"isolation.json").write_text(json.dumps({"independent_isolated_sources":proof},indent=2))
def run(script,*arguments):
    subprocess.run([sys.executable,str(root/"scripts"/script),*map(str,arguments)],cwd=root,check=True)
run("evaluate_research_f3.py","--predictions",completed/"predictions.jsonl","--labels",data/"ground_truth.jsonl",
    "--reference",root/"external/m4c_evaluators.py","--family-size","1","--output",completed/"scores.json")
run("export_cache.py",completed,root/"reports/fresh501_cache_v4")
comparison=root/"outputs/fresh501_budget_v4_comparison"
run("merge_cache_budget.py",completed,root/"outputs/fresh501_budget_v4",comparison)
run("evaluate_research_f3.py","--predictions",comparison/"predictions.jsonl","--labels",data/"ground_truth.jsonl",
    "--reference",root/"external/m4c_evaluators.py","--family-size","1","--output",comparison/"scores.json")
run("export_budget.py",root/"outputs/fresh501_budget_v4",comparison,root/"reports/fresh501_budget_v4")
print(json.dumps({"stage":"completed","accuracy_percent":json.loads((completed/"scores.json").read_text())["accuracy_percent"]}),flush=True)
