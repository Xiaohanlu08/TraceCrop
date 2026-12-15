"""Add native Direct reporting controls without changing primary analyses."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tracecrop.evidence import assemble_rows
read=lambda p:[json.loads(line) for line in p.read_text().splitlines()]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
data=root/"data/native_direct_controls"
data.mkdir(exist_ok=False)
questions=[]
for directory in ["fresh_validation_v4","final_validation_v4"]:
    questions.extend(read(root/"data"/directory/"questions.jsonl"))
assert len(questions)==1502
gpus=[0,3,3,4,4]
for i in range(len(gpus)):
    (data/f"shard{i}.jsonl").write_text("".join(json.dumps(row)+"\n" for row in questions[i::len(gpus)]))
print(json.dumps({"stage":"native_control_inputs_frozen","samples":len(questions),"policy":"same native256 processor; HF greedy/max20; no tuning or change to primary analyses"}),flush=True)
def worker(i,gpu):
    output=root/"outputs"/f"native_direct_shard{i}"
    command=[sys.executable,str(root/"scripts/run_isolated.py"),"--runner","direct_native",
        "--questions",str(data/f"shard{i}.jsonl"),"--model","/mnt/hys/work/Mcot/models/Qwen2.5-VL-3B-Instruct",
        "--upstream",str(root/"external/mllms_know"),"--output",str(output)]
    for label in [root/"data/fresh_validation_v4/ground_truth.jsonl",root/"data/final_validation_v4/ground_truth.jsonl",root/"data/textvqa_official/val.json"]:
        command.extend(["--deny-probe",str(label)])
    with (root/f"native_direct_shard{i}.log").open("x") as log:
        subprocess.run(command,cwd=root,env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"2","HF_HUB_OFFLINE":"1"},stdout=log,stderr=subprocess.STDOUT,check=True)
    return output
with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
    sources=list(pool.map(worker,range(len(gpus)),gpus))
fragments=[(str(source),read(source/"predictions.jsonl")) for source in sources]
ordered,locations=assemble_rows(questions,fragments)
native={r["sample_id"]:r for r in ordered}
for baseline,data_name,out_name in [("fresh501_budget_v4_comparison","fresh_validation_v4","fresh501_with_direct"),
    ("final_v4_comparison","final_validation_v4","final1001_with_direct")]:
    original=root/"outputs"/baseline
    rows=read(original/"predictions.jsonl")
    manifest=json.loads((original/"manifest.json").read_text())
    result=[]
    for row in rows:
        control=native[row["sample_id"]]
        assert row["question"]==control["question"] and row["image_sha256"]==control["image_sha256"]
        assert row["predictions"]["vicrop"]["native_visual_tokens"]==control["predictions"]["direct"]["final_visual_tokens"]
        result.append({**row,"predictions":{**row["predictions"],"direct":control["predictions"]["direct"]}})
    output=root/"outputs"/out_name
    output.mkdir(exist_ok=False)
    proof={"posthoc_reporting_control_only":True,"primary_analysis_unchanged":True,
        "primary_predictions_sha256":sha(original/"predictions.jsonl"),
        "new_control_sources":[{"run":p.name,"predictions_sha256":sha(p/"predictions.jsonl"),"manifest":json.loads((p/"manifest.json").read_text()),"isolation":json.loads((p/"isolation.json").read_text())} for p in sources]}
    (output/"manifest.json").write_text(json.dumps({"config":{"methods":[*manifest["config"]["methods"],{"name":"direct","kind":"direct"}]},"provenance":proof},indent=2))
    (output/"predictions.jsonl").write_text("".join(json.dumps(row)+"\n" for row in result))
    subprocess.run([sys.executable,str(root/"scripts/evaluate_research_f3.py"),"--predictions",str(output/"predictions.jsonl"),
        "--labels",str(root/"data"/data_name/"ground_truth.jsonl"),"--reference",str(root/"external/m4c_evaluators.py"),
        "--family-size","2","--output",str(output/"scores.json")],cwd=root,check=True)
    print(json.dumps({"stage":"completed","run":out_name,"accuracy":json.loads((output/"scores.json").read_text())["accuracy_percent"]}),flush=True)
