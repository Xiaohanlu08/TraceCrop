"""Verify every research trace and export path-free review artifacts."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from PIL import Image

source,destination=map(Path,sys.argv[1:])
rows=[json.loads(line) for line in (source/"predictions.jsonl").read_text().splitlines()]
score=json.loads((source/"scores.json").read_text())
manifest=json.loads((source/"manifest.json").read_text())
assert len(rows)==score["samples"]==len({r["sample_id"] for r in rows})
assert hashlib.sha256((source/"predictions.jsonl").read_bytes()).hexdigest()==score["predictions_sha256"]
methods={m["name"]:m for m in manifest["config"]["methods"]}
for i,row in enumerate(rows):
    assert row["status"]=="ok"
    assert set(row["predictions"])==set(methods)
    attention=np.load(source/str(i)/"attention.npy",allow_pickle=False)
    assert attention.ndim==2 and np.isfinite(attention).all()
    with np.load(source/str(i)/"layer_maps.npz",allow_pickle=False) as maps:
        assert all(maps[key].shape==attention.shape and np.isfinite(maps[key]).all() for key in maps.files)
    tokens=set()
    budgets=set()
    for name,method in methods.items():
        if method["kind"] in ["direct","highres"]:
            continue
        pred=row["predictions"][name]
        if method["kind"]=="multi":
            assert len(pred["bboxes"])==pred["crop_count"]==len(pred["crop_input_sizes"])
            for j,(box,size) in enumerate(zip(pred["bboxes"],pred["crop_input_sizes"])):
                assert 0<=box[0]<box[2] and 0<=box[1]<box[3]
                with Image.open(source/str(i)/(name+"_crop"+str(j)+".png")) as crop:
                    assert crop.size==tuple(size)
            tokens.add(pred["final_visual_tokens"])
            budgets.add(pred["standalone_prefill_visual_tokens"])
            continue
        if method["kind"]=="route" and pred["bbox"] is None:
            assert pred["route_branch"]=="highres"
            assert pred["token_gap_to_vicrop"]>=0
            continue
        x1,y1,x2,y2=pred["bbox"]
        assert 0<=x1<x2 and 0<=y1<y2
        with Image.open(source/str(i)/(name+"_crop.png")) as crop:
            assert crop.size==(x2-x1,y2-y1)
        tokens.add(pred["final_visual_tokens"])
        budgets.add(pred["standalone_prefill_visual_tokens"])
    assert len(tokens)==1 and len(budgets)==1
destination.mkdir(parents=True,exist_ok=True)
for name in ["predictions.jsonl","scores.json","isolation.json","baseline_parity.json"]:
    if (source/name).exists():
        shutil.copyfile(source/name,destination/name)
index=[{"path":p.relative_to(source).as_posix(),"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
    for p in sorted(source.rglob("*")) if p.is_file()]
(destination/"artifact_index.json").write_text(json.dumps(index,indent=2))
(destination/"verification.json").write_text(json.dumps({"samples":len(rows),"status":"passed",
    "attention_finite":True,"crop_budgets_matched":True,"runner_sha256":manifest["runner_sha256"],
    "config":manifest["config"]},indent=2))
print(json.dumps({"samples":len(rows),"status":"passed","files":len(index)}))
