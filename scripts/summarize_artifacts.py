"""Verify saved traces and publish path-free diagnostic artifacts."""
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import numpy as np

root=Path(__file__).resolve().parents[1]
report=root/"reports"
index=[]
summaries={}
for run in sorted((root/"outputs").iterdir()):
    if not run.is_dir() or not ((run/"scores.json").exists() or (run/"official_scores.json").exists()):
        continue
    rows=[json.loads(x) for x in (run/"predictions.jsonl").read_text().splitlines()]
    assert len({r["sample_id"] for r in rows})==len(rows)
    for i,row in enumerate(rows):
        assert row["status"]=="ok"
        att=np.load(run/str(i)/"attention.npy",allow_pickle=False)
        assert att.ndim==2 and np.isfinite(att).all()
        for name in ["crop.png","random_crop.png"]:
            assert (run/str(i)/name).stat().st_size>0
        assert row["final_visual_tokens"][1]==row["final_visual_tokens"][2]
    score_name="official_scores.json" if (run/"official_scores.json").exists() else "scores.json"
    score=json.loads((run/score_name).read_text())
    assert score["samples"]==len(rows)
    assert score["predictions_sha256"]==hashlib.sha256((run/"predictions.jsonl").read_bytes()).hexdigest()
    destination=report/run.name
    destination.mkdir(exist_ok=True)
    for name in ["predictions.jsonl",score_name]:
        shutil.copyfile(run/name,destination/name)
    if (run/"isolation.json").exists():
        shutil.copyfile(run/"isolation.json",destination/"isolation.json")
    summaries[run.name]={"score":score,"costs":{
        method:{key:statistics.mean(r["costs"][method][key] for r in rows)
            for key in ["seconds","calls","prefill_visual_tokens"]}
        for method in ["direct","vicrop","random_crop"]},
        "peak_memory_bytes":max(r["peak_memory_bytes"] for r in rows)}
    for path in sorted(run.rglob("*")):
        if path.is_file():
            index.append({"path":path.relative_to(root).as_posix(),"bytes":path.stat().st_size,
                "sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
(report/"artifact_index.json").write_text(json.dumps(index,indent=2))
(report/"smoke_summary.json").write_text(json.dumps(summaries,indent=2))
print(json.dumps(summaries,indent=2))
