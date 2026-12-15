"""Freeze image-disjoint development/holdout sets, excluding inspected images."""
import hashlib
import json
from pathlib import Path
import random
import sys
from PIL import Image

annotations,images,old_selection,old_questions,output=map(Path,sys.argv[1:])
output.mkdir(parents=True,exist_ok=False)
excluded={r["image_id"] for r in json.loads(old_selection.read_text())["samples"]}
excluded|={Path(json.loads(line)["image_path"]).stem for line in old_questions.read_text().splitlines()}
groups={}
for row in json.loads(annotations.read_text())["data"]:
    image=images/(row["image_id"]+".jpg")
    if row["image_id"] in excluded or not image.is_file():
        continue
    with Image.open(image) as im:
        assert im.size==(row["image_width"],row["image_height"])
    groups.setdefault(row["image_id"],[]).append(row)
keys=sorted(groups)
random.Random(20261215).shuffle(keys)
sets={"dev":[],"holdout":[],"reserve":[]}
for key in keys:
    split="dev" if len(sets["dev"])<80 else "holdout" if len(sets["holdout"])<200 else "reserve"
    sets[split].extend(groups[key])
assert len(sets["holdout"])>=200
manifest={"seed":20261215,"group":"image_id","excluded_previously_inspected_images":len(excluded),
    "annotation_sha256":hashlib.sha256(annotations.read_bytes()).hexdigest(),
    "selection":"shuffle image groups, fill dev>=80, holdout>=200, remainder reserve; no answer/outcome filtering",
    "splits":{}}
for split,rows in sets.items():
    directory=output/split
    directory.mkdir()
    rows.sort(key=lambda r:r["question_id"])
    questions=[{"sample_id":str(r["question_id"]),"image_path":str(images/(r["image_id"]+".jpg")),"question":r["question"]} for r in rows]
    labels=[{"sample_id":str(r["question_id"]),"labels":r["answers"]} for r in rows]
    for name,records in [("questions.jsonl",questions),("ground_truth.jsonl",labels)]:
        (directory/name).write_text("".join(json.dumps(r)+"\n" for r in records))
    manifest["splits"][split]={"questions":len(rows),"images":len({r["image_id"] for r in rows}),
        "ids":[str(r["question_id"]) for r in rows],"image_ids":sorted({r["image_id"] for r in rows}),
        "questions_sha256":hashlib.sha256((directory/"questions.jsonl").read_bytes()).hexdigest()}
assert not set(manifest["splits"]["dev"]["image_ids"]) & set(manifest["splits"]["holdout"]["image_ids"])
(output/"split_manifest.json").write_text(json.dumps(manifest,indent=2))
print(json.dumps({key:{k:v for k,v in value.items() if k in ["questions","images"]} for key,value in manifest["splits"].items()}))
