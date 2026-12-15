"""Compare cached and original attention/answer on identical views, without labels."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tracecrop.cached_inference import cached_relative_attention,cached_greedy_answer
parser=argparse.ArgumentParser()
for key in ["questions","model","upstream","output"]:
    parser.add_argument("--"+key,required=True)
parser.add_argument("--precreated-isolated-output",action="store_true")
args=parser.parse_args()
out=Path(args.output)
if args.precreated_isolated_output:
    assert sorted(p.name for p in out.iterdir())==["isolation.json"]
else:
    out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,args.upstream)
from utils import encode_base64,prepare_qwen2_5_input,bbox_from_att_image_adaptive
from qwen2_5_methods import rel_attention_qwen2_5
processor=AutoProcessor.from_pretrained(args.model,max_pixels=256*784,use_fast=False,local_files_only=True)
processor.image_processor.size["longest_edge"]=256*784
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model,torch_dtype=torch.bfloat16,
    attn_implementation="eager",local_files_only=True).to("cuda").eval()
def prepare(images,prompt):
    messages=[{"role":"user","content":[*[{"type":"image","image":"data:image;base64,"+encode_base64(im)} for im in images],{"type":"text","text":prompt}]}]
    return prepare_qwen2_5_input(messages,processor).to(model.device,torch.bfloat16)
rows=[json.loads(line) for line in Path(args.questions).read_text().splitlines()]
results=[]
with torch.inference_mode():
    for i,row in enumerate(rows):
        assert set(row)=={"sample_id","image_path","question"}
        image=Image.open(row["image_path"]).convert("RGB")
        prompt=row["question"]+" Answer the question using a single word or phrase."
        general="Write a general description of the image. Answer the question using a single word or phrase."
        q,g=prepare([image],prompt),prepare([image],general)
        original_map=rel_attention_qwen2_5(image,prompt,general,model,processor)
        cached_map,prefix,length,positions=cached_relative_attention(model,q,g)
        box=bbox_from_att_image_adaptive(original_map,image.size,224)
        cached_box=bbox_from_att_image_adaptive(cached_map,image.size,224)
        final=prepare([image,image.crop(box)],prompt)
        original_ids=model.generate(**final,max_new_tokens=20,do_sample=False)[:,final.input_ids.shape[1]:]
        cached_ids=cached_greedy_answer(model,final,q,prefix,length,positions)
        original=processor.batch_decode(original_ids,skip_special_tokens=True)[0]
        cached=processor.batch_decode(cached_ids,skip_special_tokens=True)[0]
        pipeline_answer=cached
        if list(box)!=list(cached_box):
            cached_final=prepare([image,image.crop(cached_box)],prompt)
            pipeline_ids=cached_greedy_answer(model,cached_final,q,prefix,length,positions)
            pipeline_answer=processor.batch_decode(pipeline_ids,skip_special_tokens=True)[0]
        result={"sample_id":row["sample_id"],"original_answer":original,"cached_answer":cached,
            "bbox_match":list(box)==list(cached_box),"answer_match":original==cached,
            "cached_pipeline_answer":pipeline_answer,"pipeline_answer_match":original==pipeline_answer,
            "relative_attention_l1_difference":float(np.abs(original_map-cached_map).sum()/np.abs(original_map).sum()),
            "max_attention_absolute_difference":float(np.abs(original_map-cached_map).max())}
        results.append(result)
        (out/"parity.json").write_text(json.dumps(results,indent=2))
        print(json.dumps(result),flush=True)
        assert np.isfinite(cached_map).all(),"Non-finite cached map"
(out/"source_hashes.json").write_text(json.dumps({name:hashlib.sha256((root/name).read_bytes()).hexdigest()
    for name in ["scripts/cache_parity_probe.py","tracecrop/cached_inference.py"]},indent=2))
