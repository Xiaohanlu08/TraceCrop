"""Verify exact inputs, method budgets and crops before exporting evidence."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from PIL import Image

source,dataset,destination=map(Path,sys.argv[1:])
manifest=json.loads((source/"manifest.json").read_text())
rows=[json.loads(line) for line in (source/"predictions.jsonl").read_text().splitlines()]
questions=[json.loads(line) for line in (dataset/"questions.jsonl").read_text().splitlines()]
assert [r["sample_id"] for r in rows]==[q["sample_id"] for q in questions]
assert len(rows)==len({r["sample_id"] for r in rows})
failures=[]
for i,(row,question) in enumerate(zip(rows,questions)):
    with Image.open(question["image_path"]) as original:
        width,height=original.size
    attention=np.load(source/str(i)/"attention.npy",allow_pickle=False)
    assert attention.ndim==2 and np.isfinite(attention).all()
    for name,pred in row["predictions"].items():
        if pred["status"]!="ok":
            failures.append({"sample_id":row["sample_id"],"method":name,"error":pred["error"]})
            continue
        inputs=json.loads((source/str(i)/(name+"_input.json")).read_text())
        actual=sum(token==manifest["image_token_id"] for token in inputs["input_ids"][0])
        assert actual==pred["final_visual_tokens"]
        box=pred["bbox"]
        if box is not None:
            x1,y1,x2,y2=box
            assert 0<=x1<x2<=width and 0<=y1<y2<=height
            with Image.open(source/str(i)/(name+"_crop.png")) as crop:
                assert crop.size==(int(x2-x1),int(y2-y1))
        if name in ["budget_direct","cache_fixed"]:
            assert pred["standalone_prefill_visual_tokens"]<=3*pred["native_visual_tokens"]
        if name=="supported22" and row["predictions"]["vicrop"]["status"]=="ok":
            baseline=row["predictions"]["vicrop"]
            assert pred["final_visual_tokens"]==baseline["final_visual_tokens"]
            assert pred["standalone_prefill_visual_tokens"]==baseline["standalone_prefill_visual_tokens"]
            assert box[2]-box[0]==baseline["bbox"][2]-baseline["bbox"][0]
            assert box[3]-box[1]==baseline["bbox"][3]-baseline["bbox"][1]
destination.mkdir(parents=True,exist_ok=True)
for name in ["manifest.json","predictions.jsonl","scores.json","isolation.json"]:
    shutil.copyfile(source/name,destination/name)
for name in ["selection.json","image_provenance.json","processor_parity.json"]:
    shutil.copyfile(dataset/name,destination/name)
index=[{"path":p.relative_to(source).as_posix(),"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(source.rglob("*")) if p.is_file()]
(destination/"artifact_index.json").write_text(json.dumps(index,indent=2))
(destination/"verification.json").write_text(json.dumps({"samples":len(rows),"status":"passed","actual_processor_token_counts_verified":True,
    "boxes_within_original_image":True,"support_original_crop_geometry_and_visual_budget_match":True,"retained_failures":failures},indent=2))
print(json.dumps({"samples":len(rows),"files":len(index),"retained_method_failures":len(failures),"status":"passed"}))
