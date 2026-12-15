"""Finish the active dev job, freeze its choice, and run/scoring holdout.

One current-task pipeline, not a scheduler. Each inference child is separately
Landlock-restricted; its parent evaluates only after the child has exited.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

parser=argparse.ArgumentParser()
parser.add_argument("--dev-pid",type=int,required=True)
parser.add_argument("--model",required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
dev=root/"outputs/layer_dev81_v1"
holdout=root/"outputs/holdout200_v1"
selection=root/"configs/frozen_v1"
state=root/"research_workflow_state.json"
def status(stage,**details):
    record={"stage":stage,**details}
    state.write_text(json.dumps(record,indent=2))
    print(json.dumps(record),flush=True)
def run(script,*arguments):
    subprocess.run([sys.executable,str(root/"scripts"/script),*map(str,arguments)],cwd=root,check=True)
try:
    status("waiting_for_dev_completion",pid=args.dev_pid)
    while Path("/proc"+"/"+str(args.dev_pid)+"/stat").exists():
        proc=Path("/proc"+"/"+str(args.dev_pid)+"/stat").read_text()
        if proc.split(") ",1)[1][0]=="Z":
            break
        time.sleep(5)
    count=sum(bool(line.strip()) for line in (dev/"predictions.jsonl").read_text().splitlines())
    expected=sum(bool(line.strip()) for line in (root/"data/research_split/dev/questions.jsonl").read_text().splitlines())
    assert count==expected,(count,expected)
    status("scoring_development",samples=count)
    run("evaluate_research.py","--predictions",dev/"predictions.jsonl","--labels",root/"data/research_split/dev/ground_truth.jsonl",
        "--reference",root/"external/m4c_evaluators.py","--output",dev/"scores.json")
    # Do not change source files while the earlier dev process is executing.
    for source in (root/"staging_v2").glob("*.py"):
        target=root/"tracecrop/attention.py" if source.name=="attention.py" else root/"scripts"/source.name
        shutil.copyfile(source,target)
    run("select_research_candidate.py",dev,selection)
    chosen=json.loads((selection/"selection.json").read_text())["winner"]
    status("holdout_configuration_frozen",winner=chosen)
    run("run_isolated.py","--runner","research","--config",selection/"holdout_config.json",
        "--questions",root/"data/research_split/holdout/questions.jsonl","--model",args.model,
        "--upstream",root/"external/mllms_know","--output",holdout,
        "--deny-probe",root/"data/research_split/holdout/ground_truth.jsonl",
        "--deny-probe",root/"data/research_split/dev/ground_truth.jsonl",
        "--deny-probe",root/"data/research_split/reserve/ground_truth.jsonl",
        "--deny-probe",root/"data/textvqa_official/val.json")
    status("scoring_holdout")
    run("evaluate_research.py","--predictions",holdout/"predictions.jsonl","--labels",root/"data/research_split/holdout/ground_truth.jsonl",
        "--reference",root/"external/m4c_evaluators.py","--output",holdout/"scores.json")
    status("completed",winner=chosen,holdout_samples=200)
except Exception as error:
    status("failed",error=repr(error))
    raise
