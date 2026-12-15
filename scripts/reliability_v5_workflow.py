"""Run locked reliability ablations on previously observed expanded DEV501."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tracecrop.evidence import assemble_rows
read=lambda p:[json.loads(line) for line in p.read_text().splitlines()]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
data=root/"data/fresh_validation500"
questions=read(data/"questions.jsonl")
assert len(questions)==501
staging=root/"data/reliability_v5_parallel"
staging.mkdir(exist_ok=False)
config=root/"configs/reliability_v5_dev.json"
gpus=[1,3,3,4,4]
for i in range(len(gpus)):
    (staging/f"shard{i}.jsonl").write_text("".join(json.dumps(q)+"\n" for q in questions[i::len(gpus)]))
plan={"phase":"expanded development, not new holdout","questions":501,"gpus":gpus,
    "config_sha256":sha(config),"runner_sha256":sha(root/"scripts/research_v5.py"),
    "reliability_module_sha256":sha(root/"tracecrop/reliability.py"),"questions_sha256":sha(data/"questions.jsonl"),
    "no_selection_on_prior_1001_or_second_fresh501":True,"all_locked_methods_run_regardless_of_dev81_ranking":True}
(staging/"plan.json").write_text(json.dumps(plan,indent=2))
print(json.dumps({"stage":"expanded_dev_plan_frozen",**plan}),flush=True)
def worker(i,gpu):
    output=root/"outputs"/f"reliability_dev501_shard{i}"
    command=[sys.executable,str(root/"scripts/run_isolated.py"),"--runner","research_v5","--config",str(config),
        "--questions",str(staging/f"shard{i}.jsonl"),"--model","/mnt/hys/work/Mcot/models/Qwen2.5-VL-3B-Instruct",
        "--upstream",str(root/"external/mllms_know"),"--output",str(output)]
    for label in [data/"ground_truth.jsonl",root/"data/textvqa_official/val.json",root/"data/fresh_validation_v4/ground_truth.jsonl",root/"data/final_validation_v4/ground_truth.jsonl"]:
        command.extend(["--deny-probe",str(label)])
    with (root/f"reliability_dev501_shard{i}.log").open("x") as log:
        subprocess.run(command,cwd=root,env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"2","HF_HUB_OFFLINE":"1"},stdout=log,stderr=subprocess.STDOUT,check=True)
    print(json.dumps({"stage":"shard_completed","shard":i}),flush=True)
    return output
with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
    sources=list(pool.map(worker,range(len(gpus)),gpus))
base=json.loads((sources[0]/"manifest.json").read_text())
proofs=[]
fragments=[]
for i,source in enumerate(sources):
    manifest=json.loads((source/"manifest.json").read_text())
    for key in ["config","runner_sha256","reliability_module_sha256","model_provenance"]:
        assert manifest[key]==base[key]
    assert manifest["runner_sha256"]==plan["runner_sha256"] and manifest["reliability_module_sha256"]==plan["reliability_module_sha256"]
    assert manifest["questions_sha256"]==sha(staging/f"shard{i}.jsonl")
    fragments.append((source.name,read(source/"predictions.jsonl")))
    proofs.append({"source":source.name,"predictions_sha256":sha(source/"predictions.jsonl"),"isolation":json.loads((source/"isolation.json").read_text())})
images={p["image_id"]:p["image_sha256"] for p in json.loads((data/"image_provenance.json").read_text())["images"]}
expected={q["sample_id"]:images[Path(q["image_path"]).stem] for q in questions}
rows,locations=assemble_rows(questions,fragments,expected)
completed=root/"outputs/reliability_dev501_v1"
completed.mkdir(exist_ok=False)
for i,row in enumerate(rows):
    source,index=locations[row["sample_id"]]
    shutil.copytree(root/"outputs"/source/str(index),completed/str(i))
assembly={"plan":plan,"sources":proofs,"all501_ids_once":True,"image_content_verified":True}
(completed/"manifest.json").write_text(json.dumps({**base,"questions_sha256":sha(data/"questions.jsonl"),"assembly":assembly},indent=2))
(completed/"predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
(completed/"assembly.json").write_text(json.dumps(assembly,indent=2))
(completed/"isolation.json").write_text(json.dumps({"sources":proofs},indent=2))
def run(script,*arguments):
    subprocess.run([sys.executable,str(root/"scripts"/script),*map(str,arguments)],cwd=root,check=True)
run("evaluate_research_f3.py","--predictions",completed/"predictions.jsonl","--labels",data/"ground_truth.jsonl",
    "--reference",root/"external/m4c_evaluators.py","--family-size","1","--output",completed/"scores.json")
run("reliability_diagnostics.py",completed)
run("export_reliability.py",completed,root/"reports/reliability_dev501_v1")
print(json.dumps({"stage":"completed","phase":"DEVELOPMENT ONLY","accuracy_percent":json.loads((completed/"scores.json").read_text())["accuracy_percent"]}),flush=True)
