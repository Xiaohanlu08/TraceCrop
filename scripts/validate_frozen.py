"""Run one independent validation split with an already frozen policy."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

parser=argparse.ArgumentParser()
parser.add_argument("--split",choices=["holdout","reserve"],required=True)
parser.add_argument("--run-id",required=True)
parser.add_argument("--model",required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
config=root/"configs/frozen_v1/holdout_config.json"
assert json.loads(config.read_text())["phase"]=="frozen-holdout-v1"
config_hash=hashlib.sha256(config.read_bytes()).hexdigest()
output=root/"outputs"/args.run_id
def run(script,*arguments):
    subprocess.run([sys.executable,str(root/"scripts"/script),*map(str,arguments)],cwd=root,check=True)
run("run_isolated.py","--runner","research","--config",config,
    "--questions",root/"data/research_split"/args.split/"questions.jsonl","--model",args.model,
    "--upstream",root/"external/mllms_know","--output",output,
    "--deny-probe",root/"data/research_split/holdout/ground_truth.jsonl",
    "--deny-probe",root/"data/research_split/dev/ground_truth.jsonl",
    "--deny-probe",root/"data/research_split/reserve/ground_truth.jsonl",
    "--deny-probe",root/"data/textvqa_official/val.json")
assert hashlib.sha256(config.read_bytes()).hexdigest()==config_hash
run("evaluate_research.py","--predictions",output/"predictions.jsonl",
    "--labels",root/"data/research_split"/args.split/"ground_truth.jsonl",
    "--reference",root/"external/m4c_evaluators.py","--output",output/"scores.json")
(output/"validation_protocol.json").write_text(json.dumps({"split":args.split,"config_sha256":config_hash,
    "configuration_changed":False,"inference_before_scoring":True},indent=2))
print(json.dumps({"stage":"completed","split":args.split,"run_id":args.run_id}),flush=True)
