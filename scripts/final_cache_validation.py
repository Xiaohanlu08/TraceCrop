"""Frozen larger validation: same inference code, two preregistered contrasts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tracecrop.evidence import assemble_rows
data=root/"data/final_validation_v4"
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:[json.loads(line) for line in p.read_text().splitlines()]
# Wait only for the separately frozen, performance-independent image download.
while not (data/"image_provenance.json").exists():
    time.sleep(5)
questions=read(data/"questions.jsonl")
assert len(questions)>=1000
provenance=json.loads((data/"image_provenance.json").read_text())["images"]
prior={sha(p) for p in Path("/mnt/hys/work/Mcot/data/source/VisReasonResolved/textvqa").glob("*.jpg")}
for directory in ["fresh_validation500","fresh_validation_v4"]:
    prior.update(p["image_sha256"] for p in json.loads((root/"data"/directory/"image_provenance.json").read_text())["images"])
assert not prior.intersection(p["image_sha256"] for p in provenance)
assert all(sha(data/"images"/(p["image_id"]+".jpg"))==p["image_sha256"] for p in provenance)
image_hash_by_id={p["image_id"]:p["image_sha256"] for p in provenance}
image_hashes={q["sample_id"]:image_hash_by_id[Path(q["image_path"]).stem] for q in questions}
integrity={"questions":len(questions),"new_images":len(provenance),"prior_unique_images":len(prior),"sha256_overlap":0}
(data/"content_integrity.json").write_text(json.dumps(integrity,indent=2))
parent=root/"configs/selected_cache_v4.json"
assert sha(parent)=="38d10f30a57abef125d2f3fee3dbb4a416ef31fadc433b59ff6c04ff09efcc6a"
config={"phase":"larger-frozen-cache-v4-validation","methods":[{"name":"vicrop","kind":"baseline"},{"name":"selected","kind":"cache_fixed"}],
    "parent_policy_sha256":sha(parent),"policy_unchanged":True,"selection_sha256":sha(data/"selection.json"),
    "prespecified_contrasts":["cache_fixed minus original ViCrop","cache_fixed minus fixed 3N budget_direct"],
    "family_size":2,"no_additional_parameter_selection":True}
frozen=root/"configs/final_cache_v4.json"
with frozen.open("x") as stream:
    stream.write(json.dumps(config,indent=2))
staging=root/"data/final_v4_parallel"
staging.mkdir(exist_ok=False)
gpus=[0,3,3,4,4]
for i in range(len(gpus)):
    (staging/f"shard{i}.jsonl").write_text("".join(json.dumps(q)+"\n" for q in questions[i::len(gpus)]))
plan={**integrity,"config_sha256":sha(frozen),"gpus":gpus,"shard_sizes":[len(questions[i::len(gpus)]) for i in range(len(gpus))],
    "runner_sha256":sha(root/"scripts/cached_research.py"),"cache_module_sha256":sha(root/"tracecrop/cached_inference.py"),
    "budget_runner_sha256":sha(root/"scripts/budget_direct.py"),"selection":"all frozen questions; no correctness-based allocation"}
(staging/"plan.json").write_text(json.dumps(plan,indent=2))
print(json.dumps({"stage":"frozen_before_inference",**plan}),flush=True)
def worker(i,gpu):
    for kind in ["cache","budget"]:
        runner="cached_research" if kind=="cache" else "budget_direct"
        output=root/"outputs"/f"final_v4_{kind}_shard{i}"
        command=[sys.executable,str(root/"scripts/run_isolated.py"),"--runner",runner,
            "--questions",str(staging/f"shard{i}.jsonl"),"--model","/mnt/hys/work/Mcot/models/Qwen2.5-VL-3B-Instruct",
            "--upstream",str(root/"external/mllms_know"),"--output",str(output)]
        if kind=="cache":
            command.extend(["--config",str(frozen)])
        for label in [data/"ground_truth.jsonl",root/"data/textvqa_official/val.json",root/"data/research_split/dev/ground_truth.jsonl",root/"data/fresh_validation500/ground_truth.jsonl",root/"data/fresh_validation_v4/ground_truth.jsonl"]:
            command.extend(["--deny-probe",str(label)])
        with (root/f"final_v4_{kind}_shard{i}.log").open("x") as log:
            subprocess.run(command,cwd=root,env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"2","HF_HUB_OFFLINE":"1"},stdout=log,stderr=subprocess.STDOUT,check=True)
        print(json.dumps({"stage":"shard_completed","kind":kind,"shard":i}),flush=True)
with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
    list(executor.map(worker,range(len(gpus)),gpus))
def assemble(kind):
    sources=[root/"outputs"/f"final_v4_{kind}_shard{i}" for i in range(len(gpus))]
    base=json.loads((sources[0]/"manifest.json").read_text())
    fragments=[]
    proofs=[]
    for i,source in enumerate(sources):
        manifest=json.loads((source/"manifest.json").read_text())
        for key in ["config","runner_sha256","model_provenance"]:
            assert manifest[key]==base[key]
        if kind=="cache":
            assert manifest["cache_module_sha256"]==plan["cache_module_sha256"]
        assert manifest["questions_sha256"]==sha(staging/f"shard{i}.jsonl")
        fragments.append((source.name,read(source/"predictions.jsonl")))
        proofs.append({"source":source.name,"predictions_sha256":sha(source/"predictions.jsonl"),"isolation":json.loads((source/"isolation.json").read_text())})
    rows,locations=assemble_rows(questions,fragments,image_hashes)
    output=root/"outputs"/f"final_v4_{kind}_completed"
    output.mkdir(exist_ok=False)
    for i,row in enumerate(rows):
        name,index=locations[row["sample_id"]]
        shutil.copytree(root/"outputs"/name/str(index),output/str(i))
    (output/"predictions.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    assembly={"plan":plan,"sources":proofs,"all_ids_once":True,"image_content_verified":True}
    (output/"manifest.json").write_text(json.dumps({**base,"questions_sha256":sha(data/"questions.jsonl"),"assembly":assembly},indent=2))
    (output/"assembly.json").write_text(json.dumps(assembly,indent=2))
    (output/"isolation.json").write_text(json.dumps({"independent_isolated_sources":proofs},indent=2))
    return output
cache,budget=assemble("cache"),assemble("budget")
def run(script,*arguments):
    subprocess.run([sys.executable,str(root/"scripts"/script),*map(str,arguments)],cwd=root,check=True)
def grade(directory):
    run("evaluate_research_f3.py","--predictions",directory/"predictions.jsonl","--labels",data/"ground_truth.jsonl",
        "--reference",root/"external/m4c_evaluators.py","--family-size","2","--output",directory/"scores.json")
grade(cache)
comparison=root/"outputs/final_v4_comparison"
run("merge_cache_budget.py",cache,budget,comparison)
grade(comparison)
for b,name in [("vicrop","vs_original"),("selected","vs_budget_direct")]:
    run("analyze_paired_scores.py","--scores",comparison/"scores.json","--predictions",comparison/"predictions.jsonl",
        "--a","cache_v4","--b",b,"--family-size","2","--output",cache/(name+".json"))
run("export_cache.py",cache,root/"reports/final_v4_cache")
run("export_budget.py",budget,comparison,root/"reports/final_v4_budget")
run("summarize_cache_costs.py",cache,root/"reports/final_v4_cache/timing_scope.json")
print(json.dumps({"stage":"completed","accuracy_percent":json.loads((comparison/"scores.json").read_text())["accuracy_percent"]}),flush=True)
