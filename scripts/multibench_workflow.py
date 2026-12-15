"""Run frozen datasets on idle allowed GPUs, then independently grade/export."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

root=Path(__file__).resolve().parents[1]
data=root/"data/multibench_v1"
cfg=root/"configs/multibench_v1.json"
datasets=["hrbench4k","chartqa","docvqa","vstar"]
model="/mnt/hys/work/Mcot/models/Qwen2.5-VL-3B-Instruct"
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan={"config_sha256":sha(cfg),"runner_sha256":sha(root/"scripts/research_multibench.py"),
    "datasets":{name:json.loads((data/name/"selection.json").read_text())["selected_questions"] for name in datasets},
    "allowed_gpu_pool":[0,1,3,4,7],"never_use_gpu6":True,"min_free_memory_mib":18000,"max_util_before_start":15,
    "same_weights_no_training_no_domain_tuning":True,"decode_budget_note":"64 shared across methods; prior TextVQA20 not directly pooled"}
(data/"evaluation_plan.json").write_text(json.dumps(plan,indent=2))
print(json.dumps({"stage":"frozen_before_inference",**plan}),flush=True)
lock=threading.Lock()
leased=set()
def acquire_gpu():
    while True:
        with lock:
            result=subprocess.run(["nvidia-smi","--query-gpu=index,memory.free,utilization.gpu","--format=csv,noheader,nounits"],check=True,text=True,capture_output=True)
            for line in result.stdout.splitlines():
                index,free,util=[int(v.strip()) for v in line.split(",")]
                if index in plan["allowed_gpu_pool"] and index not in leased and free>=18000 and util<=15:
                    leased.add(index)
                    return index
        time.sleep(10)
def run(script,*arguments,environment=None,log=None):
    subprocess.run([sys.executable,str(root/"scripts"/script),*map(str,arguments)],cwd=root,
        env=environment,check=True,stdout=log,stderr=subprocess.STDOUT if log else None)
def task(name):
    directory=data/name
    # CPU-only exact-input check happens before this domain's inference.
    parity=directory/"processor_parity.json"
    with (root/("multibench_"+name+"_parity.log")).open("x") as log:
        run("check_pil_input_parity.py","--questions",directory/"questions.jsonl","--model",model,
            "--upstream",root/"external/mllms_know","--output",parity,
            environment={**os.environ,"OMP_NUM_THREADS":"2","CUDA_VISIBLE_DEVICES":""},log=log)
    gpu=acquire_gpu()
    try:
        output=root/"outputs"/("multibench_v1_"+name)
        print(json.dumps({"stage":"inference_started","dataset":name,"gpu":gpu}),flush=True)
        command=["--runner","research_multibench","--questions",directory/"questions.jsonl","--model",model,
            "--upstream",root/"external/mllms_know","--output",output,"--config",cfg,"--deny-probe",directory/"ground_truth.jsonl"]
        for path in sorted((data/"cache"/name).glob("*.parquet")):
            command.extend(["--deny-probe",path])
        if name=="vstar":
            command.extend(["--deny-probe",data/"cache/vstar/test_questions.jsonl"])
        with (root/("multibench_"+name+".log")).open("x") as log:
            run("run_isolated.py",*command,environment={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"2","HF_HUB_OFFLINE":"1"},log=log)
        manifest=json.loads((output/"manifest.json").read_text())
        assert manifest["runner_sha256"]==plan["runner_sha256"]
        assert sha(cfg)==plan["config_sha256"]
    finally:
        with lock:
            leased.remove(gpu)
    print(json.dumps({"stage":"inference_completed","dataset":name}),flush=True)
    run("evaluate_multibench.py","--predictions",output/"predictions.jsonl","--labels",directory/"ground_truth.jsonl","--output",output/"scores.json")
    run("export_multibench.py",output,directory,root/"reports/multibench_v1"/name)
    return name,json.loads((output/"scores.json").read_text())
results={}
errors={}
with ThreadPoolExecutor(max_workers=4) as pool:
    futures={pool.submit(task,name):name for name in datasets}
    for future in as_completed(futures):
        name=futures[future]
        try:
            _,results[name]=future.result()
        except Exception as error:
            errors[name]=repr(error)
            print(json.dumps({"stage":"dataset_failed","dataset":name,"error":repr(error)}),flush=True)
summary={"completed_datasets":{name:{key:r[key] for key in ["samples","unique_images","metric","accuracy_percent","failed_methods"]} for name,r in results.items()},"dataset_errors":errors,"no_combined_cross_metric_average":True}
(data/"workflow_summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps({"stage":"completed" if not errors else "completed_with_errors",**summary}),flush=True)
if errors:
    raise RuntimeError(errors)
