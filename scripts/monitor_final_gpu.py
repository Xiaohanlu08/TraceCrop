"""Sample only this final validation's subprocess GPU memory, read-only."""
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[1]
controller=int(sys.argv[1])
output=root/"outputs/final_v4_gpu_monitor"
output.mkdir(exist_ok=False)
peaks={}
samples=0
def alive(pid):
    path=Path("/proc")/str(pid)/"stat"
    return path.exists() and path.read_text().split(") ",1)[1].split()[0]!="Z"
with (output/"samples.jsonl").open("x") as log:
    while alive(controller):
        owned={}
        for p in Path("/proc").iterdir():
            if not p.name.isdigit():
                continue
            try:
                command=(p/"cmdline").read_bytes().decode().split("\0")
                if str(root/"scripts/run_isolated.py") not in command or "--output" not in command:
                    continue
                path=Path(command[command.index("--output")+1])
                if path.parent==root/"outputs" and path.name.startswith("final_v4_") and "_shard" in path.name:
                    owned[int(p.name)]=path.name
            except (FileNotFoundError,PermissionError,ProcessLookupError,UnicodeDecodeError):
                continue
        report=subprocess.run(["nvidia-smi","--query-compute-apps=pid,gpu_uuid,used_memory","--format=csv,noheader,nounits"],check=True,text=True,capture_output=True)
        values=[]
        for line in report.stdout.splitlines():
            pid,uuid,memory=[s.strip() for s in line.split(",")]
            if int(pid) in owned:
                name=owned[int(pid)]
                value=float(memory)
                peaks[name]=max(peaks.get(name,0),value)
                values.append({"pid":int(pid),"run":name,"gpu_uuid":uuid,"used_memory_mib":value})
        log.write(json.dumps({"unix_time":time.time(),"processes":values})+"\n")
        log.flush()
        samples+=1
        (output/"summary.json").write_text(json.dumps({"sample_interval_seconds":1,"polls":samples,
            "sampled_peak_process_memory_mib":peaks,"scope":"nvidia-smi process memory including CUDA context and allocator reserve",
            "limitation":"sampled maximum is a lower bound on instantaneous peak; not torch max_memory_allocated"},indent=2))
        time.sleep(1)
print(json.dumps({"stage":"completed","polls":samples,"sampled_peak_memory_mib":peaks}),flush=True)
