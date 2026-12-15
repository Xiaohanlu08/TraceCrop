"""Verify cache-run traces and export portable evidence (without image content)."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from PIL import Image

source,destination=map(Path,sys.argv[1:])
manifest=json.loads((source/"manifest.json").read_text())
methods=manifest["config"]["methods"]
rows=[json.loads(line) for line in (source/"predictions.jsonl").read_text().splitlines()]
assert rows and len(rows)==len({r["sample_id"] for r in rows})
assert manifest["generation_config"]["repetition_penalty"]==1.05
for index,row in enumerate(rows):
    assert row["status"]=="ok"
    assert set(row["predictions"])=={m["name"] for m in methods}
    for method in methods:
        name=method["name"]
        prediction=row["predictions"][name]
        x1,y1,x2,y2=prediction["bbox"]
        assert 0<=x1<x2 and 0<=y1<y2
        with Image.open(source/str(index)/(name+"_crop.png")) as crop:
            assert crop.size==(x2-x1,y2-y1)
        map_name="attention.npy" if method["kind"]=="baseline" else name+"_attention.npy"
        attention=np.load(source/str(index)/map_name,allow_pickle=False)
        assert attention.ndim==2 and np.isfinite(attention).all()
        assert prediction["standalone_prefill_visual_tokens"]>0
        if method["kind"]!="baseline":
            assert prediction["standalone_prefill_visual_tokens"]<=3*prediction["native_visual_tokens"]
            assert prediction["standalone_prefill_visual_tokens"]<=row["predictions"]["vicrop"]["standalone_prefill_visual_tokens"]
destination.mkdir(parents=True,exist_ok=True)
for name in ["predictions.jsonl","scores.json","isolation.json","manifest.json"]:
    shutil.copyfile(source/name,destination/name)
index=[{"path":p.relative_to(source).as_posix(),"bytes":p.stat().st_size,
    "sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(source.rglob("*")) if p.is_file()]
(destination/"artifact_index.json").write_text(json.dumps(index,indent=2))
(destination/"verification.json").write_text(json.dumps({"samples":len(rows),"status":"passed",
    "finite_attention_maps":True,"crop_sizes_verified":True,"recorded_visual_budget_verified":True,
    "limitation":"budget uses recorded model hooks; complete processor tensors were not saved by this runner",
    "numerical_equivalence_to_uncached_path":False},indent=2))
print(json.dumps({"samples":len(rows),"status":"passed","files":len(index)}))
