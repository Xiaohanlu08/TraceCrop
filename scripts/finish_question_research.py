"""Complete V2 development and confirm its frozen choice, keeping V1 blinded."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

parser=argparse.ArgumentParser()
parser.add_argument("--dev-pid",type=int,required=True)
parser.add_argument("--v1-confirm-pid",type=int,required=True)
parser.add_argument("--model",required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
dev=root/"outputs/question_dev81_v1"
confirmation=root/"outputs/confirm369_v2"
selection=root/"configs/frozen_v2"
def status(stage,**details):
    data={"stage":stage,**details}
    (root/"question_workflow_state.json").write_text(json.dumps(data,indent=2))
    print(json.dumps(data),flush=True)
def wait(pid):
    path=Path("/proc")/str(pid)/"stat"
    while path.exists():
        if path.read_text().split(") ",1)[1][0]=="Z":
            break
        time.sleep(5)
def run(script,*arguments):
    subprocess.run([sys.executable,str(root/"scripts"/script),*map(str,arguments)],cwd=root,check=True)
try:
    status("waiting_for_v2_development")
    wait(args.dev_pid)
    wait(args.v1_confirm_pid)  # do not read its scores
    for source in (root/"staging_v3").glob("*.py"):
        shutil.copyfile(source,root/"scripts"/source.name)
    status("scoring_v2_development")
    run("evaluate_research.py","--predictions",dev/"predictions.jsonl","--labels",root/"data/research_split/dev/ground_truth.jsonl",
        "--reference",root/"external/m4c_evaluators.py","--output",dev/"scores.json")
    run("select_question_candidate.py",dev,selection)
    choice=json.loads((selection/"selection.json").read_text())
    status("v2_frozen_before_confirmation_score_access",selection=choice)
    run("run_isolated.py","--runner","research_v2","--config",selection/"confirmation_config.json",
        "--questions",root/"data/research_split/reserve/questions.jsonl","--model",args.model,
        "--upstream",root/"external/mllms_know","--output",confirmation,
        "--deny-probe",root/"data/research_split/reserve/ground_truth.jsonl",
        "--deny-probe",root/"data/research_split/dev/ground_truth.jsonl",
        "--deny-probe",root/"data/research_split/holdout/ground_truth.jsonl",
        "--deny-probe",root/"data/textvqa_official/val.json")
    status("scoring_v2_confirmation")
    run("evaluate_research.py","--predictions",confirmation/"predictions.jsonl","--labels",root/"data/research_split/reserve/ground_truth.jsonl",
        "--reference",root/"external/m4c_evaluators.py","--output",confirmation/"scores.json")
    status("completed",selection=choice,samples=369)
except Exception as error:
    status("failed",error=repr(error))
    raise
