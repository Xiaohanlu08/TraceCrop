"""CPU-only reconstruction of dense LLM prefill Q*K work, without labels.

This is an attention-matmul proxy, not complete FLOPs. It excludes vision,
MLPs, projections and autoregressive decoding. Token savings alone do not
establish compute savings. Uses the actual pinned processor and saved boxes.
"""
import argparse
import json
from pathlib import Path
import statistics
import sys
from PIL import Image
from transformers import AutoProcessor,AutoConfig

parser=argparse.ArgumentParser()
for key in ["run","questions","model","upstream","output"]:
    parser.add_argument("--"+key,required=True)
args=parser.parse_args()
sys.path.insert(0,args.upstream)
from utils import encode_base64,prepare_qwen2_5_input
processor=AutoProcessor.from_pretrained(args.model,max_pixels=256*784,use_fast=False,local_files_only=True)
model_config=AutoConfig.from_pretrained(args.model,local_files_only=True)
rows=[json.loads(line) for line in (Path(args.run)/"predictions.jsonl").read_text().splitlines()]
questions={r["sample_id"]:r for r in map(json.loads,Path(args.questions).read_text().splitlines())}
config=json.loads((Path(args.run)/"manifest.json").read_text())["config"]
records=[]
def prepare(images,prompt,cap):
    processor.image_processor.size["longest_edge"]=cap*784
    messages=[{"role":"user","content":[*[{"type":"image","image":"data:image;base64,"+encode_base64(im)} for im in images],{"type":"text","text":prompt}]}]
    return prepare_qwen2_5_input(messages,processor)
for row in rows:
    image=Image.open(questions[row["sample_id"]]["image_path"]).convert("RGB")
    prompt=row["question"]+" Answer the question using a single word or phrase."
    general="Write a general description of the image. Answer the question using a single word or phrase."
    work={}
    for method in config["methods"]:
        name,kind=method["name"],method["kind"]
        pred=row["predictions"][name]
        n=pred["native_visual_tokens"]
        cap=256 if kind in ["baseline","cache_native"] or n<128 else 3*n-(64 if kind=="cache_fixed" else 256)
        q,g=prepare([image],prompt,cap),prepare([image],general,cap)
        final=prepare([image,image.crop(pred["bbox"])],prompt,cap)
        assert int((final.input_ids==model_config.image_token_id).sum())==pred["final_visual_tokens"]
        qlen,glen,flen=[v.input_ids.shape[1] for v in [q,g,final]]
        prefix=q.input_ids[0].tolist().index(model_config.vision_end_token_id)+1
        pairs=qlen**2+glen**2+flen**2 if kind=="baseline" else qlen**2+(glen-prefix)*glen+(flen-prefix)*flen
        work[name]={"prefill_dense_qk_pairs_per_layer":pairs,"question_length":qlen,"general_length":glen,"final_length":flen,"reused_prefix_length":0 if kind=="baseline" else prefix}
    records.append({"sample_id":row["sample_id"],"methods":work})
summary={"samples":len(rows),"scope":"dense LLM prefill Q*K pairs per layer; excludes vision/MLP/projections/decode; not total FLOPs",
    "mean_pairs":{m["name"]:statistics.mean(r["methods"][m["name"]]["prefill_dense_qk_pairs_per_layer"] for r in records) for m in config["methods"]},"records":records}
Path(args.output).write_text(json.dumps(summary,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k!="records"},indent=2))
