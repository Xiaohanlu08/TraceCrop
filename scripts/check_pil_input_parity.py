"""Confirm PIL messages reproduce legacy PNG-base64 processor tensors exactly."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from PIL import Image
import torch
from transformers import AutoProcessor

parser=argparse.ArgumentParser()
for key in ["questions","model","upstream","output"]:
    parser.add_argument("--"+key,required=True)
args=parser.parse_args()
sys.path.insert(0,args.upstream)
from utils import encode_base64,prepare_qwen2_5_input
processor=AutoProcessor.from_pretrained(args.model,max_pixels=256*784,use_fast=False,local_files_only=True)
row=json.loads(Path(args.questions).read_text().splitlines()[0])
image=Image.open(row["image_path"]).convert("RGB")
crop=image.crop((0,0,min(224,image.width),min(224,image.height)))
checks=[]
for images,cap in [([image],256),([image],768),([image,crop],256),([image,crop],704)]:
    processor.image_processor.size["longest_edge"]=cap*784
    def prepare(legacy):
        content=[{"type":"image","image":"data:image;base64,"+encode_base64(im) if legacy else im} for im in images]
        content.append({"type":"text","text":row["question"]})
        return prepare_qwen2_5_input([{"role":"user","content":content}],processor)
    a,b=prepare(True),prepare(False)
    assert set(a)==set(b)
    assert all(torch.equal(a[key],b[key]) for key in a),"PIL path changed processor tensors"
    checks.append({"images":len(images),"cap":cap,"all_tensor_values_exact":True})
Path(args.output).write_text(json.dumps({"status":"passed","sample_id":row["sample_id"],
    "source_image_sha256":hashlib.sha256(Path(row["image_path"]).read_bytes()).hexdigest(),"checks":checks},indent=2))
print(json.dumps({"status":"passed","checks":len(checks)}))
