"""Recover HR throughput using fixed disjoint ranges and unchanged inference.

Keep rows 0:200 from the original run, run 200:400/400:600/600:800
independently, and merge only after all designated rows exist. No labels or
scores are inspected to choose ranges. Preserve the original partial run.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

root=Path(__file__).resolve().parents[1]
data=root/"data/multibench_v1/hrbench4k"
original=root/"outputs/multibench_v1_hrbench4k"
destination=root/"outputs/multibench_v1_hrbench4k_sharded"
config=root/"configs/multibench_v1.json"
runner=root/"scripts/research_multibench.py"
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
frozen={"runner":sha(runner),"config":sha(config)}
questions=[json.loads(line) for line in (data/"questions.jsonl").read_text().splitlines()]
assert len(questions)==800
plan={"ranges":[[0,200],[200,400],[400,600],[600,800]],"frozen":frozen,
      "reason":"parallel throughput; no score-based selection","original_prefix":str(original),
      "excluded_gpu":6,"preexisting_jobs_never_stopped":True}
(data/"sharding_plan.json").write_text(json.dumps(plan,indent=2))
lock=threading.Lock()
leased=set()

def available_gpu():
    while True:
        with lock:
            listing=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True)
            # Avoid GPUs with any other TraceCrop inference, including the
            # original workflow. Memory is not a reliable process lease.
            occupied=set()
            for path in Path("/proc").glob("[0-9]*/cmdline"):
                try:
                    command=path.read_bytes()
                    if b"run_isolated.py" in command and b"--runner\0research_multibench" in command:
                        environment=path.with_name("environ").read_bytes().split(b"\0")
                        occupied.update(int(v.split(b"=",1)[1]) for v in environment if v.startswith(b"CUDA_VISIBLE_DEVICES=") and v.split(b"=",1)[1].isdigit())
                except (OSError,ValueError):
                    pass
            for line in listing.splitlines():
                gpu,free,util=map(int,line.split(","))
                if gpu in [0,1,3,4,7] and gpu not in leased|occupied and free>=18000 and util<=15:
                    leased.add(gpu)
                    return gpu
        time.sleep(10)

def run_range(start):
    path=data/("questions_shard_"+str(start)+".jsonl")
    path.write_text("".join(json.dumps(row)+"\n" for row in questions[start:start+200]))
    output=root/"outputs"/("multibench_v1_hrbench4k_shard_"+str(start))
    assert not output.exists()
    gpu=available_gpu()
    print(json.dumps({"stage":"shard_started","start":start,"gpu":gpu}),flush=True)
    try:
        command=[sys.executable,str(root/"scripts/run_isolated.py"),"--runner","research_multibench",
            "--questions",str(path),"--model","/mnt/hys/work/Mcot/models/Qwen2.5-VL-3B-Instruct",
            "--upstream",str(root/"external/mllms_know"),"--output",str(output),"--config",str(config),
            "--deny-probe",str(data/"ground_truth.jsonl"),"--deny-probe",str(data.parent/"cache/hrbench4k/hr_bench_4k.parquet")]
        with (root/("multibench_hrbench4k_shard_"+str(start)+".log")).open("x") as log:
            subprocess.run(command,cwd=root,env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"2","HF_HUB_OFFLINE":"1"},
                stdout=log,stderr=subprocess.STDOUT,check=True)
    finally:
        with lock:
            leased.remove(gpu)
    print(json.dumps({"stage":"shard_completed","start":start}),flush=True)
    return start,output

with ThreadPoolExecutor(max_workers=3) as pool:
    parts=dict(pool.map(run_range,[200,400,600]))
# Stop only our exact original isolated child after its complete prefix exists.
# Its extra completed rows are redundant and retained in the original archive.
def complete_rows(path):
    rows=[]
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return rows

while len(complete_rows(original/"predictions.jsonl"))<200:
    time.sleep(10)
stopped=[]
for path in Path("/proc").glob("[0-9]*/cmdline"):
    try:
        argv=path.read_bytes().split(b"\0")
        if b"--output" in argv and b"--runner" in argv:
            if argv[argv.index(b"--output")+1].decode()==str(original) and argv[argv.index(b"--runner")+1]==b"research_multibench":
                pid=int(path.parent.name)
                assert path.parent.stat().st_uid==os.getuid()
                os.kill(pid,signal.SIGTERM)
                stopped.append(pid)
    except (OSError,ValueError):
        pass
assert frozen=={"runner":sha(runner),"config":sha(config)}
parts[0]=original
destination.mkdir(exist_ok=False)
merged=[]
sources=[]
base=json.loads((original/"manifest.json").read_text())
for start,part in sorted(parts.items()):
    manifest=json.loads((part/"manifest.json").read_text())
    for key in ["config","runner_sha256","module_sha256","generation_config","model_provenance"]:
        assert manifest[key]==base[key],key
    predictions=complete_rows(part/"predictions.jsonl")
    selected=predictions[:200]
    assert [r["sample_id"] for r in selected]==[q["sample_id"] for q in questions[start:start+200]]
    for offset,row in enumerate(selected):
        shutil.copytree(part/str(offset),destination/str(start+offset))
        merged.append(row)
    sources.append({"range":[start,start+200],"source":str(part),"source_rows_at_merge":len(predictions),
        "predictions_sha256":sha(part/"predictions.jsonl"),"manifest_sha256":sha(part/"manifest.json"),
        "isolation":json.loads((part/"isolation.json").read_text())})
assert len(merged)==800
(destination/"predictions.jsonl").write_text("".join(json.dumps(row)+"\n" for row in merged))
base["sharded_sources"]=sources
base["sharding_note"]="Fixed disjoint ranges, unchanged runner and parameters; original redundant suffix retained separately. Shared-server timings are not isolated comparisons."
(destination/"manifest.json").write_text(json.dumps(base,indent=2))
(destination/"isolation.json").write_text(json.dumps({"shard_isolation_reports":[s["isolation"] for s in sources]},indent=2))
(destination/"sharding_plan.json").write_text(json.dumps({**plan,"stopped_own_redundant_processes":stopped},indent=2))
subprocess.run([sys.executable,str(root/"scripts/evaluate_multibench.py"),"--predictions",str(destination/"predictions.jsonl"),"--labels",str(data/"ground_truth.jsonl"),"--output",str(destination/"scores.json")],check=True)
subprocess.run([sys.executable,str(root/"scripts/export_multibench.py"),str(destination),str(data),str(root/"reports/multibench_v1/hrbench4k")],check=True)
print(json.dumps({"stage":"complete","samples":800,"output":str(destination)}),flush=True)
