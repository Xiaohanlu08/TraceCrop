"""Run fresh baseline and the already frozen budget reader, then score once."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

parser=argparse.ArgumentParser()
parser.add_argument("--model",required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
data=root/"data/fresh_validation500"
selection=json.loads((data/"selection.json").read_text())
assert (data/"image_provenance.json").is_file()
assert selection["selected_questions"]>=500
def status(stage,**details):
    record={"stage":stage,**details}
    (root/"fresh_workflow_state.json").write_text(json.dumps(record,indent=2))
    print(json.dumps(record),flush=True)
def run(script,*arguments,env=None):
    subprocess.run([sys.executable,str(root/"scripts"/script),*map(str,arguments)],cwd=root,env=env,check=True)
try:
    status("fresh_validation_started",samples=selection["selected_questions"],fixed_multiplier=3)
    processes=[]
    for kind,gpu,name in [("research","4","fresh501_baseline_v1"),("budget_direct","0","fresh501_budget_v1")]:
        command=[sys.executable,str(root/"scripts/run_isolated.py"),"--runner",kind,
            "--questions",str(data/"questions.jsonl"),"--model",args.model,
            "--upstream",str(root/"external/mllms_know"),"--output",str(root/"outputs"/name),
            "--deny-probe",str(data/"ground_truth.jsonl"),"--deny-probe",str(root/"data/textvqa_official/val.json")]
        if kind=="research":
            command.extend(["--config",str(root/"configs/fresh_baseline.json")])
        environment={**os.environ,"CUDA_VISIBLE_DEVICES":gpu,"OMP_NUM_THREADS":"4","HF_HUB_OFFLINE":"1"}
        log=(root/(name+".log")).open("w")
        process=subprocess.Popen(command,cwd=root,env=environment,stdout=log,stderr=subprocess.STDOUT)
        log.close()
        processes.append((name,process))
    for name,process in processes:
        code=process.wait()
        assert code==0,(name,code)
    status("both_fresh_inference_runs_completed")
    comparison=root/"outputs/fresh501_comparison_v1"
    run("merge_budget_results.py",root/"outputs/fresh501_baseline_v1",root/"outputs/fresh501_budget_v1",comparison)
    run("evaluate_research_f3.py","--predictions",comparison/"predictions.jsonl","--labels",data/"ground_truth.jsonl",
        "--reference",root/"external/m4c_evaluators.py","--family-size","1","--output",comparison/"scores.json")
    status("completed",samples=selection["selected_questions"],primary_comparison="budget_direct vs original ViCrop")
except Exception as error:
    status("failed",error=repr(error))
    raise
