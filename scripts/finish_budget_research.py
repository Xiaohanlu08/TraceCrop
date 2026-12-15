"""Finish fixed-budget dev diagnostics and independently run all reserve cases."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

parser=argparse.ArgumentParser()
parser.add_argument("--dev-pid",type=int,required=True)
parser.add_argument("--model",required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
dev=root/"outputs/budget_dev81_v2"
confirm=root/"outputs/budget_confirm369_v1"
def status(stage,**details):
    value={"stage":stage,**details}
    (root/"budget_workflow_state.json").write_text(json.dumps(value,indent=2))
    print(json.dumps(value),flush=True)
def run(script,*arguments):
    subprocess.run([sys.executable,str(root/"scripts"/script),*map(str,arguments)],cwd=root,check=True)
try:
    status("waiting_for_fixed_budget_development")
    path=Path("/proc")/str(args.dev_pid)/"stat"
    while path.exists():
        if path.read_text().split(") ",1)[1][0]=="Z":
            break
        time.sleep(5)
    assert len((dev/"predictions.jsonl").read_text().splitlines())==81
    # No selection or parameter fitting follows dev; multiplier remains 3.
    status("running_fixed_budget_confirmation",multiplier=3)
    run("run_isolated.py","--runner","budget_direct",
        "--questions",root/"data/research_split/reserve/questions.jsonl","--model",args.model,
        "--upstream",root/"external/mllms_know","--output",confirm,
        "--deny-probe",root/"data/research_split/reserve/ground_truth.jsonl",
        "--deny-probe",root/"data/research_split/dev/ground_truth.jsonl",
        "--deny-probe",root/"data/textvqa_official/val.json")
    run("merge_budget_results.py",root/"outputs/confirm369_v1",confirm,root/"outputs/budget_compare369_v1")
    # Scoring is deliberately performed only after all candidate policies freeze.
    status("inference_completed_awaiting_unblinding",samples=369,multiplier=3)
except Exception as error:
    status("failed",error=repr(error))
    raise
