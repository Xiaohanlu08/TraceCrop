"""Verify native baseline parity and reconstruct all evidence decisions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tracecrop.visual_evidence import choose_outputs
parser=argparse.ArgumentParser()
parser.add_argument("cohort",choices=["dev81","dev501"])
args=parser.parse_args()
name=args.cohort
source=root/"outputs"/("evidence_v7_"+name)
read=lambda p:json.loads(Path(p).read_text())
rows=lambda p:[json.loads(line) for line in Path(p).read_text().splitlines()]
questions=root/("data/research_split/dev/questions.jsonl" if name=="dev81" else "data/fresh_validation500/questions.jsonl")
qs,preds=rows(questions),rows(source/"predictions.jsonl")
manifest=read(source/"manifest.json")
cfg=manifest["config"]
assert cfg["global_cap"]==256
assert [q["sample_id"] for q in qs]==[p["sample_id"] for p in preds]
assert hashlib.sha256(questions.read_bytes()).hexdigest()==manifest["questions_sha256"]
for file,digest in manifest["module_sha256"].items():
    assert hashlib.sha256((root/file).read_bytes()).hexdigest()==digest
old_source=root/"outputs"/("reliability_dev81_v1" if name=="dev81" else "reliability_dev501_v1")
old={row["sample_id"]:(i,row) for i,row in enumerate(rows(old_source/"predictions.jsonl"))}
assert set(old)=={row["sample_id"] for row in preds}
null_files=0
shuffle_files=0
for index,(q,row) in enumerate(zip(qs,preds)):
    assert row["status"]=="ok" and row["global_pixels_exactly_unchanged"]
    previous_index,previous=old[row["sample_id"]]
    assert hashlib.sha256(Path(q["image_path"]).read_bytes()).hexdigest()==row["image_sha256"]==previous["image_sha256"]
    assert row["predictions"]["vicrop"]["answer"]==previous["predictions"]["vicrop"]["answer"]
    assert row["reference_bbox"]==previous["predictions"]["vicrop"]["bbox"]
    trace=source/str(index)
    assert np.array_equal(np.load(trace/"attention.npy",allow_pickle=False),np.load(old_source/str(previous_index)/"attention.npy",allow_pickle=False))
    with Image.open(q["image_path"]) as image:
        width,height=image.size
    for box in [row["reference_bbox"],row["alternative_bbox"]]:
        assert 0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height
    a,b=row["reference_bbox"],row["alternative_bbox"]
    assert [a[2]-a[0],a[3]-a[1]]==[b[2]-b[0],b[3]-b[1]]
    native=row["predictions"]["vicrop"]["global_visual_tokens"]
    c0=row["predictions"]["vicrop"]["crop_token_upper_bound"]
    counts=[]
    grids=[]
    for view in range(4):
        inputs=read(trace/("view"+str(view)+"_input.json"))
        grid=np.asarray(inputs["image_grid_thw"])
        assert grid[0].tolist()==row["native_grid"][0]
        tokens=sum(t==manifest["image_token_id"] for t in inputs["input_ids"][0])
        assert tokens==int(np.prod(grid,axis=1).sum()//4)
        assert tokens<=native+c0
        counts.append(tokens)
        grids.append(grid)
        if view<2:
            assert tokens==native+c0==previous["predictions"]["vicrop"]["final_visual_tokens"]
        for condition in ["blur","shuffle"]:
            for j in range(len(grid)-1):
                file=trace/("view"+str(view)+"_"+condition+"_"+str(j)+".png")
                if not file.exists():
                    continue
                with Image.open(file) as altered,Image.open(trace/("view"+str(view)+"_real_"+str(j)+".png")) as real:
                    assert altered.size==real.size
                    if condition=="shuffle":
                        shuffle_files+=1
                        x,y=np.asarray(altered),np.asarray(real)
                        for channel in range(3):
                            assert np.array_equal(np.bincount(x[:,:,channel].ravel(),minlength=256),np.bincount(y[:,:,channel].ravel(),minlength=256))
                null_files+=1
    assert np.array_equal(grids[2],grids[3]) and counts[2]==counts[3]
    bank=np.zeros((3,3,3)) if row["score_bank"] is None else np.asarray(row["score_bank"])
    if row["score_bank"] is None:
        assert row["generated_answers"][0]==row["generated_answers"][1]==row["generated_answers"][2]
    selected,_=choose_outputs(row["generated_answers"],bank,row["selection_diagnostic"]["first_token_entropy"],cfg["numerical_tolerance"])
    selected["random_select"]=int(hashlib.sha256(row["sample_id"].encode()).hexdigest()[:8],16)%3
    selected["duplicate_pair"]=3
    answers=row["generated_answers"]+[row["duplicate_pair_answer"]]
    assert set(selected)==set(row["predictions"])==set(cfg["methods"])
    for method,p in row["predictions"].items():
        assert p["status"]=="ok" and p["selected_view"]==selected[method]
        assert p["answer"]==answers[selected[method]] and p["final_visual_tokens"]==counts[selected[method]]
    with np.load(trace/"head_maps.npz",allow_pickle=False) as maps:
        assert set(maps.files)=={"question","generic","query_removed"}
        assert all(np.isfinite(maps[key]).all() for key in maps.files)
for part in manifest.get("shards",[]):
    other=read(Path(part["source"])/"manifest.json")
    for key in ["config","runner_sha256","module_sha256","generation_config","generation_overrides","model_provenance"]:
        assert manifest[key]==other[key]
report={"status":"passed","samples":len(preds),"global_grid_and_pixel_assertions_unchanged":True,
    "original_answer_bbox_attention_exact_parity":True,"native_image_bytes_match_prior_cohort":True,
    "every_selected_output_reconstructed_from_own_generation_and_score_bank":True,
    "reader_tokens_never_exceed_original":True,"duplicate_pair_same_grid_and_tokens_as_complementary_pair":True,
    "crop_bounds_and_null_dimensions_checked":True,"null_crop_files_checked":null_files,"shuffle_channel_histograms_checked":shuffle_files,
    "finite_raw_maps_and_identical_shard_sources":True}
(root/"data/visual_evidence_v7"/(name+"_audit.json")).write_text(json.dumps(report,indent=2))
destination=root/"reports/visual_evidence_v7"/name
if destination.is_dir():
    (destination/"control_parity.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
