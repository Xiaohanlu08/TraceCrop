"""Development-only cache/budget ablation with fresh original controls."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tracecrop.cached_inference import cached_relative_attention,cached_greedy_answer
from tracecrop.attention import match_box_geometry
parser=argparse.ArgumentParser()
for key in ["questions","model","upstream","output","config"]:
    parser.add_argument("--"+key,required=True)
parser.add_argument("--precreated-isolated-output",action="store_true")
args=parser.parse_args()
out=Path(args.output)
if args.precreated_isolated_output:
    assert sorted(p.name for p in out.iterdir())==["isolation.json"]
else:
    out.mkdir(parents=True,exist_ok=False)
cfg=json.loads(Path(args.config).read_text())
sys.path.insert(0,args.upstream)
from utils import encode_base64,prepare_qwen2_5_input,bbox_from_att_image_adaptive
from qwen2_5_methods import rel_attention_qwen2_5
torch.manual_seed(42)
processor=AutoProcessor.from_pretrained(args.model,max_pixels=256*784,use_fast=False,local_files_only=True)
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model,torch_dtype=torch.bfloat16,
    attn_implementation="eager",local_files_only=True).to("cuda").eval()
stats={"calls":0,"visual_tokens":0}
def hook(module,positional,keyword):
    stats["calls"]+=1
    ids=keyword.get("input_ids")
    if ids is not None and keyword.get("pixel_values") is not None:
        stats["visual_tokens"]+=int((ids==model.config.image_token_id).sum())
model.register_forward_pre_hook(hook,with_kwargs=True)
def prepare(images,prompt,pixels):
    processor.image_processor.size["longest_edge"]=pixels
    messages=[{"role":"user","content":[*[{"type":"image","image":"data:image;base64,"+encode_base64(im)} for im in images],{"type":"text","text":prompt}]}]
    return prepare_qwen2_5_input(messages,processor).to(model.device,torch.bfloat16)
manifest={"config":cfg,"runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "cache_module_sha256":hashlib.sha256((root/"tracecrop/cached_inference.py").read_bytes()).hexdigest(),
    "questions_sha256":hashlib.sha256(Path(args.questions).read_bytes()).hexdigest(),
    "generation_config":model.generation_config.to_dict(),"generation_overrides":{"do_sample":False,"max_new_tokens":20},
    "model_provenance":json.loads((root/"verified_model.json").read_text())}
(out/"manifest.json").write_text(json.dumps(manifest,indent=2,default=str))
rows=[json.loads(line) for line in Path(args.questions).read_text().splitlines()]
with torch.inference_mode():
    for index,row in enumerate(rows):
        assert set(row)=={"sample_id","image_path","question"}
        trace=out/str(index)
        trace.mkdir()
        image=Image.open(row["image_path"]).convert("RGB")
        prompt=row["question"]+" Answer the question using a single word or phrase."
        general="Write a general description of the image. Answer the question using a single word or phrase."
        native=prepare([image],prompt,256*784)
        n=int((native.input_ids==model.config.image_token_id).sum())
        predictions={}
        for method in cfg["methods"]:
            name,kind=method["name"],method["kind"]
            before=dict(stats)
            torch.cuda.synchronize()
            started=time.perf_counter()
            if kind=="baseline":
                processor.image_processor.size["longest_edge"]=256*784
                attention=rel_attention_qwen2_5(image,prompt,general,model,processor)
                box=bbox_from_att_image_adaptive(attention,image.size,224)
                crop=image.crop(box)
                final=prepare([image,crop],prompt,256*784)
                ids=model.generate(**final,max_new_tokens=20,do_sample=False)[:,final.input_ids.shape[1]:]
                np.save(trace/"attention.npy",attention)
            else:
                reserve=64 if kind.startswith("cache_fixed") else 256
                target=256 if kind=="cache_native" or n<128 else 3*n-reserve
                q=prepare([image],prompt,target*784)
                g=prepare([image],general,target*784)
                attention,prefix,length,positions=cached_relative_attention(model,q,g)
                assert np.isfinite(attention).all()
                box=bbox_from_att_image_adaptive(attention,image.size,224)
                if kind.startswith("cache_fixed") and n>=128:
                    box=match_box_geometry(box,(0,0,min(224,image.width),min(224,image.height)),image.size)
                if kind=="cache_fixed_counterfactual":
                    a,b,c,d=box
                    box=(image.width-c,image.height-d,image.width-a,image.height-b)
                crop=image.crop(box)
                if kind=="cache_fixed_blank":
                    crop=Image.new("RGB",crop.size,(0,0,0))
                final=prepare([image,crop],prompt,target*784)
                ids=cached_greedy_answer(model,final,q,prefix,length,positions)
                np.save(trace/(name+"_attention.npy"),attention)
            answer=processor.batch_decode(ids,skip_special_tokens=True)[0]
            torch.cuda.synchronize()
            measured={key:stats[key]-before[key] for key in stats}
            if kind!="baseline":
                assert measured["visual_tokens"]<=3*n,(name,measured,n)
            crop.save(trace/(name+"_crop.png"))
            predictions[name]={"answer":answer,"bbox":list(box),"native_visual_tokens":n,
                "crop_intervention":kind,"crop_is_source_image_region":kind!="cache_fixed_blank",
                "final_visual_tokens":int((final.input_ids==model.config.image_token_id).sum()),
                "standalone_prefill_visual_tokens":measured["visual_tokens"],"standalone_forward_calls":measured["calls"],
                "generation_cost":{**measured,"seconds":time.perf_counter()-started}}
        result={"sample_id":row["sample_id"],"question":row["question"],"status":"ok","predictions":predictions,
            "image_sha256":hashlib.sha256(Path(row["image_path"]).read_bytes()).hexdigest()}
        with (out/"predictions.jsonl").open("a") as stream:
            stream.write(json.dumps(result)+"\n")
        print(json.dumps({"completed":index+1,"total":len(rows),"answers":{k:v["answer"] for k,v in predictions.items()}}),flush=True)
