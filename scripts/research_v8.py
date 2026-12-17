"""Label-isolated deterministic replay of own-output V7 evidence banks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tracecrop.evidence_critic import critic_outputs
parser=argparse.ArgumentParser()
for key in ["questions","model","upstream","output","config","bank"]:
    parser.add_argument("--"+key,required=True)
parser.add_argument("--precreated-isolated-output",action="store_true")
args=parser.parse_args()
out=Path(args.output)
if args.precreated_isolated_output:
    assert sorted(p.name for p in out.iterdir())==["isolation.json"]
else:
    out.mkdir(parents=True,exist_ok=False)
bank_path=Path(args.bank)
cfg=json.loads(Path(args.config).read_text())
source_manifest=json.loads((bank_path.parent/"manifest.json").read_text())
questions=[json.loads(line) for line in Path(args.questions).read_text().splitlines()]
rows=[json.loads(line) for line in bank_path.read_text().splitlines()]
assert [q["sample_id"] for q in questions]==[r["sample_id"] for r in rows]
assert all(q["question"]==r["question"] for q,r in zip(questions,rows))
manifest={**source_manifest,"source_v7_manifest":source_manifest,"source_bank_sha256":hashlib.sha256(bank_path.read_bytes()).hexdigest(),
    "source_bank":str(bank_path),"config":{**cfg,"methods":source_manifest["config"]["methods"]+cfg["methods"]},
    "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "critic_module_sha256":hashlib.sha256((root/"tracecrop/evidence_critic.py").read_bytes()).hexdigest(),
    "note":"Post-V7 exploratory development; isolated own-output replay, no labels, no new model calls. Source bank remains an inference cost."}
(out/"manifest.json").write_text(json.dumps(manifest,indent=2))
with (out/"predictions.jsonl").open("x") as stream:
    for row in rows:
        bank=np.zeros((3,3,3)) if row["score_bank"] is None else np.asarray(row["score_bank"])
        selected,diagnostic=critic_outputs(row["generated_answers"],bank,row["pair_enabled"],row["reference_bbox"]==row["alternative_bbox"],cfg["numerical_tolerance"])
        for method,index in selected.items():
            template=row["predictions"][["vicrop","query_crop","paired_crop"][index]]
            row["predictions"][method]={**template,"answer":row["generated_answers"][index],"selected_view":index}
        row["critic_diagnostic"]=diagnostic
        stream.write(json.dumps(row)+"\n")
print(json.dumps({"status":"completed","samples":len(rows),"added_methods":cfg["methods"],"new_model_calls":0}),flush=True)
