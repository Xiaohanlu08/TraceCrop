"""Development-only region constraints on the unchanged V4 visual budget."""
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
from tracecrop.cached_multilayer import cached_layer_maps
from tracecrop.cached_inference import cached_greedy_answer
from tracecrop.attention import match_box_geometry
from tracecrop.region_constraints import select_region

parser=argparse.ArgumentParser()
for key in ["questions","model","upstream","output","config"]:
    parser.add_argument("--"+key,required=True)
parser.add_argument("--precreated-isolated-output",action="store_true")
args=parser.parse_args()
cfg=json.loads(Path(args.config).read_text())
out=Path(args.output)
if args.precreated_isolated_output:
    assert sorted(p.name for p in out.iterdir())==["isolation.json"]
else:
    out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,args.upstream)
from utils import prepare_qwen2_5_input,bbox_from_att_image_adaptive
processor=AutoProcessor.from_pretrained(args.model,max_pixels=256*784,use_fast=False,local_files_only=True)
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model,torch_dtype=torch.bfloat16,
    attn_implementation="eager",local_files_only=True).to("cuda").eval()
torch.manual_seed(42)
np.random.seed(42)
stats={"calls":0,"visual_tokens":0,"dense_attention_pairs":0}
def hook(module,positional,keyword):
    stats["calls"]+=1
    ids=keyword.get("input_ids")
    if ids is not None:
        if keyword.get("pixel_values") is not None:
            stats["visual_tokens"]+=int((ids==model.config.image_token_id).sum())
        stats["dense_attention_pairs"]+=int(ids.shape[1]*keyword["attention_mask"].shape[-1])
model.register_forward_pre_hook(hook,with_kwargs=True)
def prepare(images,prompt,cap):
    previous=processor.image_processor.size["longest_edge"]
    processor.image_processor.size["longest_edge"]=cap*784
    try:
        content=[*[{"type":"image","image":im} for im in images],{"type":"text","text":prompt}]
        return prepare_qwen2_5_input([{"role":"user","content":content}],processor).to(model.device,torch.bfloat16)
    finally:
        processor.image_processor.size["longest_edge"]=previous
count=lambda inputs:int((inputs.input_ids==model.config.image_token_id).sum())
delta=lambda before:{k:stats[k]-before[k] for k in stats}
manifest={"config":cfg,"questions_sha256":hashlib.sha256(Path(args.questions).read_bytes()).hexdigest(),
    "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "module_sha256":{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ["tracecrop/cached_multilayer.py","tracecrop/cached_inference.py","tracecrop/attention.py","tracecrop/region_constraints.py"]},
    "generation_config":model.generation_config.to_dict(),"generation_overrides":{"do_sample":False,"max_new_tokens":cfg["max_new_tokens"]},
    "model_provenance":json.loads((root/"verified_model.json").read_text()),"image_token_id":model.config.image_token_id,
    "scope":"old development only; V4 global/crop geometry and processor budgets; shared extraction charged standalone; no test-set tuning; component times are not isolated latency"}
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
        native=prepare([image],prompt,256)
        n=count(native)
        cap=256 if n<128 else 3*n-64
        before=dict(stats)
        torch.cuda.synchronize()
        started=time.perf_counter()
        q=prepare([image],prompt,cap)
        g=prepare([image],general,cap)
        qm,gm,prefix,length,positions=cached_layer_maps(model,q,g,cfg["layers"])
        baseline=qm[22]/gm[22]
        assert np.isfinite(baseline).all()
        reference=bbox_from_att_image_adaptive(baseline,image.size,224)
        if n>=128:
            reference=match_box_geometry(reference,(0,0,min(224,image.width),min(224,image.height)),image.size)
        reference=tuple(map(int,reference))
        torch.cuda.synchronize()
        extraction={**delta(before),"seconds":time.perf_counter()-started}
        np.save(trace/"attention.npy",baseline)
        np.savez_compressed(trace/"question_maps.npz",**{str(l):m for l,m in qm.items()})
        np.savez_compressed(trace/"general_maps.npz",**{str(l):m for l,m in gm.items()})
        predictions={}
        final_count=None
        for name in cfg["methods"]:
            before=dict(stats)
            torch.cuda.synchronize()
            started=time.perf_counter()
            box=None
            diagnostic={}
            try:
                if name=="budget_direct":
                    pixels=3*n
                    final=prepare([image],prompt,pixels)
                    while count(final)>3*n:
                        pixels-=1
                        final=prepare([image],prompt,pixels)
                    ids=model.generate(**final,do_sample=False,max_new_tokens=cfg["max_new_tokens"])[:,final.input_ids.shape[1]:]
                else:
                    box=reference if name=="cache_fixed" else None
                    if box is None:
                        box,diagnostic=select_region(qm,gm,image.size,reference,cfg["layers"],name)
                    assert box[2]-box[0]==reference[2]-reference[0] and box[3]-box[1]==reference[3]-reference[1]
                    final=prepare([image,image.crop(box)],prompt,cap)
                    if final_count is None:
                        final_count=count(final)
                    assert count(final)==final_count
                    ids=cached_greedy_answer(model,final,q,prefix,length,positions,max_new_tokens=cfg["max_new_tokens"])
                answer=processor.batch_decode(ids,skip_special_tokens=True)[0]
                torch.cuda.synchronize()
                cost=delta(before)
                shared=name!="budget_direct"
                visual=cost["visual_tokens"]+(extraction["visual_tokens"] if shared else 0)
                assert visual<=3*n
                elapsed=time.perf_counter()-started
                prediction={"status":"ok","answer":answer,"bbox":list(box) if box else None,"native_visual_tokens":n,
                    "final_visual_tokens":count(final),"standalone_prefill_visual_tokens":visual,
                    "standalone_forward_calls":cost["calls"]+(extraction["calls"] if shared else 0),
                    "standalone_dense_attention_pairs":cost["dense_attention_pairs"]+(extraction["dense_attention_pairs"] if shared else 0),
                    "accounted_seconds":elapsed+(extraction["seconds"] if shared else 0),"generated_tokens":int(ids.shape[1]),"region_diagnostic":diagnostic}
                (trace/(name+"_input.json")).write_text(json.dumps({"input_ids":final.input_ids.tolist(),"image_grid_thw":final.image_grid_thw.tolist()}))
                if box is not None:
                    image.crop(box).save(trace/(name+"_crop.png"))
                predictions[name]=prediction
            except Exception as error:
                predictions[name]={"status":"failed","answer":"","error":repr(error)}
        result={"sample_id":row["sample_id"],"question":row["question"],"image_sha256":hashlib.sha256(Path(row["image_path"]).read_bytes()).hexdigest(),
            "status":"ok" if all(p["status"]=="ok" for p in predictions.values()) else "partial_failure","predictions":predictions,"shared_extraction_cost":extraction}
        with (out/"predictions.jsonl").open("a") as stream:
            stream.write(json.dumps(result)+"\n")
        print(json.dumps({"completed":index+1,"total":len(rows),"failed_methods":[name for name,p in predictions.items() if p["status"]!="ok"]}),flush=True)
