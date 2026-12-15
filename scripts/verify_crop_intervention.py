"""Verify actual intervention pixels and budgets; grade no new predictions."""
import json
from pathlib import Path
import random
import statistics
import sys
import numpy as np
from PIL import Image

source,questions_path,original_dev,destination=map(Path,sys.argv[1:])
read=lambda p:[json.loads(line) for line in p.read_text().splitlines()]
rows=read(source/"predictions.jsonl")
questions={r["sample_id"]:r for r in read(questions_path)}
old={r["sample_id"]:r for r in read(original_dev/"predictions.jsonl")}
scores=json.loads((source/"scores.json").read_text())["per_sample_scores"]
overlaps=[]
groups={}
for i,row in enumerate(rows):
    groups.setdefault(row["image_sha256"],[]).append(i)
    image=Image.open(questions[row["sample_id"]]["image_path"]).convert("RGB")
    pred=row["predictions"]
    assert len({pred[m]["standalone_prefill_visual_tokens"] for m in ["cache_fixed","cache_blank","cache_counterfactual"]})==1
    assert len({pred[m]["final_visual_tokens"] for m in ["cache_fixed","cache_blank","cache_counterfactual"]})==1
    for name in ["vicrop","cache_fixed"]:
        assert pred[name]["answer"]==old[row["sample_id"]]["predictions"][name]["answer"]
        assert pred[name]["bbox"]==old[row["sample_id"]]["predictions"][name]["bbox"]
    blank=np.asarray(Image.open(source/str(i)/"cache_blank_crop.png"))
    assert np.max(blank)==0 and blank.shape[2]==3
    a,b,c,d=pred["cache_fixed"]["bbox"]
    mirrored=[image.width-c,image.height-d,image.width-a,image.height-b]
    assert mirrored==pred["cache_counterfactual"]["bbox"]
    for name in ["cache_fixed","cache_counterfactual"]:
        actual=np.asarray(Image.open(source/str(i)/(name+"_crop.png")))
        assert np.array_equal(actual,np.asarray(image.crop(pred[name]["bbox"])))
    intersection=max(0,min(c,mirrored[2])-max(a,mirrored[0]))*max(0,min(d,mirrored[3])-max(b,mirrored[1]))
    area=(c-a)*(d-b)
    overlaps.append(intersection/(2*area-intersection))
def contrast(a,b):
    values=[scores[r["sample_id"]][a]-scores[r["sample_id"]][b] for r in rows]
    rng=random.Random(20261215)
    samples=[]
    blocks=list(groups.values())
    for _ in range(5000):
        selected=[i for group in rng.choices(blocks,k=len(blocks)) for i in group]
        samples.append(100*statistics.mean(values[i] for i in selected))
    samples.sort()
    return {"delta_pp":100*statistics.mean(values),"exploratory_cluster_bootstrap_95_percent_pp":[samples[124],samples[4874]]}
report={"samples":len(rows),"black_pixels_verified":True,"mirror_pixels_and_coordinates_verified":True,
    "prefill_and_final_visual_tokens_matched_each_sample":True,"original_dev_controls_repeated_exact_answers_and_boxes":True,
    "mirror_crop_iou_with_target":{"mean":statistics.mean(overlaps),"max":max(overlaps),"overlap_samples":sum(i>0 for i in overlaps)},
    "target_vs_black":contrast("cache_fixed","cache_blank"),"target_vs_mirror":contrast("cache_fixed","cache_counterfactual"),
    "interpretation":"No demonstrated necessity of targeted crop in dev. Global image remains available. Mirror crops may overlap and may contain evidence; not an oracle unrelated-region control."}
destination.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
