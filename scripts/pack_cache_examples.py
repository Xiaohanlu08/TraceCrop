"""Audit illustrations from development only; deliberately include wins and losses."""
import json
from pathlib import Path
import shutil

root=Path(__file__).resolve().parents[1]
run=root/"outputs/cache_dev81_v1"
scores=json.loads((run/"scores.json").read_text())["per_sample_scores"]
rows=[json.loads(line) for line in (run/"predictions.jsonl").read_text().splitlines()]
questions={r["sample_id"]:r for r in map(json.loads,(root/"data/research_split/dev/questions.jsonl").read_text().splitlines())}
delta=lambda r:scores[r["sample_id"]]["cache_fixed"]-scores[r["sample_id"]]["vicrop"]
ordered=sorted(enumerate(rows),key=lambda item:(delta(item[1]),item[1]["sample_id"]))
chosen=ordered[:2]+ordered[-2:]
destination=root/"outputs/cache_dev_examples"
destination.mkdir(exist_ok=False)
metadata=[]
for i,row in chosen:
    sid=row["sample_id"]
    folder=destination/sid
    folder.mkdir()
    shutil.copyfile(questions[sid]["image_path"],folder/"original.jpg")
    for method in ["vicrop","cache_fixed"]:
        shutil.copyfile(run/str(i)/(method+"_crop.png"),folder/(method+"_crop.png"))
    metadata.append({"sample_id":sid,"question":row["question"],"predictions":row["predictions"],"scores":scores[sid],
        "selection":"two largest development losses and two largest development wins; ties by sample ID"})
(destination/"examples.json").write_text(json.dumps(metadata,indent=2))
print(json.dumps({"examples":len(metadata),"phase":"development only"}))
