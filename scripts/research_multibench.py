"""Frozen cross-domain comparison with exact PIL/legacy processor parity.

No labels are accepted. Two native localization forwards are shared physically;
standalone original/supported costs include that measured extraction. Other
methods have their own measured model calls. Timing is component accounting in
a shared run, not an isolated latency benchmark.
"""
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
from tracecrop.attention import match_box_geometry
from tracecrop.reliability import agreement_fusion,visual_support
from tracecrop.cached_inference import cached_relative_attention,cached_greedy_answer

parser=argparse.ArgumentParser()
for key in ["questions","model","upstream","output","config"]:
    parser.add_argument("--"+key,required=True)
parser.add_argument("--precreated-isolated-output",action="store_true")
args=parser.parse_args()
cfg=json.loads(Path(args.config).read_text())
assert [m["name"] for m in cfg["methods"]]==["direct","vicrop","budget_direct","cache_fixed","supported22"]
out=Path(args.output)
if args.precreated_isolated_output:
    assert sorted(p.name for p in out.iterdir())==["isolation.json"]
else:
    out.mkdir(exist_ok=False,parents=True)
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
def prepare(images,prompt,cap=256):
    previous=processor.image_processor.size["longest_edge"]
    processor.image_processor.size["longest_edge"]=cap*784
    try:
        content=[*[{"type":"image","image":im} for im in images],{"type":"text","text":prompt}]
        return prepare_qwen2_5_input([{"role":"user","content":content}],processor).to(model.device,torch.bfloat16)
    finally:
        processor.image_processor.size["longest_edge"]=previous
def count(inputs):
    return int((inputs.input_ids==model.config.image_token_id).sum())
def measured(before):
    return {k:stats[k]-before[k] for k in stats}
def generate(inputs):
    return model.generate(**inputs,do_sample=False,max_new_tokens=cfg["max_new_tokens"])[:,inputs.input_ids.shape[1]:]
eos=model.generation_config.eos_token_id
eos={eos} if isinstance(eos,int) else set(eos)
manifest={"config":cfg,"questions_sha256":hashlib.sha256(Path(args.questions).read_bytes()).hexdigest(),
    "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "module_sha256":{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ["tracecrop/reliability.py","tracecrop/attention.py","tracecrop/cached_inference.py"]},
    "generation_config":model.generation_config.to_dict(),"generation_overrides":{"do_sample":False,"max_new_tokens":cfg["max_new_tokens"]},
    "model_provenance":json.loads((root/"verified_model.json").read_text()),"image_token_id":model.config.image_token_id,
    "input_representation":"PIL through unmodified qwen_vl_utils; exact tensor parity checked separately against legacy PNG-base64",
    "accounting":"shared native extraction charged to original/supported; all other image/model calls measured independently; timing components exclude trace writes/image disk read and are not isolated latency; QK excludes vision/MLP FLOPs"}
(out/"manifest.json").write_text(json.dumps(manifest,indent=2,default=str))
rows=[json.loads(line) for line in Path(args.questions).read_text().splitlines()]
with torch.inference_mode():
    for index,row in enumerate(rows):
        assert set(row)=={"sample_id","image_path","question"}
        trace=out/str(index)
        trace.mkdir()
        image=Image.open(row["image_path"]).convert("RGB")
        prompt=row["question"]
        general="Write a general description of the image. Answer the question using a single word or phrase."
        torch.cuda.synchronize()
        started=time.perf_counter()
        native=prepare([image],prompt)
        torch.cuda.synchronize()
        native_prep_seconds=time.perf_counter()-started
        n=count(native)
        shape=tuple((native.image_grid_thw[0,1:]//model.config.vision_config.spatial_merge_size).tolist())
        before=dict(stats)
        torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        generic=prepare([image],general)
        vectors=[]
        for inputs in [native,generic]:
            ids=inputs.input_ids[0].tolist()
            start=ids.index(model.config.vision_start_token_id)+1
            end=ids.index(model.config.vision_end_token_id)
            outputs=model(**inputs,output_attentions=True)
            vectors.append(outputs.attentions[22][0,:,-1,start:end].mean(0).float().cpu().numpy().reshape(shape))
            del outputs
        baseline=vectors[0]/vectors[1]
        assert np.isfinite(baseline).all()
        reference=tuple(map(int,bbox_from_att_image_adaptive(baseline,image.size,224)))
        assert 0<=reference[0]<reference[2]<=image.width and 0<=reference[1]<reference[3]<=image.height
        torch.cuda.synchronize()
        extraction={**measured(before),"seconds":native_prep_seconds+time.perf_counter()-started,
            "peak_allocated_bytes":torch.cuda.max_memory_allocated()}
        np.save(trace/"attention.npy",baseline)
        predictions={}
        reference_tokens=None
        for method in cfg["methods"]:
            name,kind=method["name"],method["kind"]
            before=dict(stats)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started=time.perf_counter()
            box=None
            attention=None
            try:
                if kind=="direct":
                    final=native
                    ids=generate(final)
                elif kind=="baseline":
                    box=reference
                    final=prepare([image,image.crop(box)],prompt)
                    reference_tokens=count(final)
                    ids=generate(final)
                elif kind=="supported22":
                    support=visual_support(image,shape)
                    epsilon=max(float(vectors[1].mean())*1e-6,np.finfo(np.float32).tiny)
                    attention,diagnostic=agreement_fusion([vectors[0]/np.maximum(vectors[1],epsilon)],support,mode="mean")
                    box=match_box_geometry(bbox_from_att_image_adaptive(attention,image.size,224),reference,image.size)
                    final=prepare([image,image.crop(box)],prompt)
                    assert reference_tokens is not None and count(final)==reference_tokens
                    ids=generate(final)
                elif kind=="budget_direct":
                    cap=3*n
                    final=prepare([image],prompt,cap)
                    while count(final)>3*n:
                        cap-=1
                        final=prepare([image],prompt,cap)
                    ids=generate(final)
                elif kind=="cache_fixed":
                    cap=256 if n<128 else 3*n-64
                    q=prepare([image],prompt,cap)
                    g=prepare([image],general,cap)
                    attention,prefix,length,positions=cached_relative_attention(model,q,g)
                    assert np.isfinite(attention).all()
                    box=bbox_from_att_image_adaptive(attention,image.size,224)
                    if n>=128:
                        box=match_box_geometry(box,(0,0,min(224,image.width),min(224,image.height)),image.size)
                    final=prepare([image,image.crop(box)],prompt,cap)
                    ids=cached_greedy_answer(model,final,q,prefix,length,positions,max_new_tokens=cfg["max_new_tokens"])
                else:
                    raise ValueError(kind)
                answer=processor.batch_decode(ids,skip_special_tokens=True)[0]
                torch.cuda.synchronize()
                costs=measured(before)
                shared=kind in ["baseline","supported22"]
                visual=costs["visual_tokens"]+(extraction["visual_tokens"] if shared else 0)
                if kind in ["budget_direct","cache_fixed"]:
                    assert visual<=3*n,(name,visual,n)
                prediction={"status":"ok","answer":answer,"bbox":list(box) if box is not None else None,
                    "native_visual_tokens":n,"final_visual_tokens":count(final),"standalone_prefill_visual_tokens":visual,
                    "standalone_forward_calls":costs["calls"]+(extraction["calls"] if shared else 0),
                    "standalone_dense_attention_pairs":costs["dense_attention_pairs"]+(extraction["dense_attention_pairs"] if shared else 0),
                    "accounted_seconds":time.perf_counter()-started+(extraction["seconds"] if shared else native_prep_seconds),
                    "observed_peak_allocated_bytes":max(torch.cuda.max_memory_allocated(),extraction["peak_allocated_bytes"] if shared else 0),
                    "generated_tokens":int(ids.shape[1]),"token_limit_hit":int(ids.shape[1])==cfg["max_new_tokens"] and int(ids[0,-1]) not in eos,
                    "model_call_cost":costs}
                # Saved after timing; retain exact IDs/grids to audit all visual budgets.
                (trace/(name+"_input.json")).write_text(json.dumps({"input_ids":final.input_ids.tolist(),"image_grid_thw":final.image_grid_thw.tolist()},indent=2))
                if box is not None:
                    image.crop(box).save(trace/(name+"_crop.png"))
                if attention is not None:
                    np.save(trace/(name+"_attention.npy"),attention)
                predictions[name]=prediction
                if kind=="cache_fixed":
                    del prefix,q,g
            except Exception as error:
                predictions[name]={"status":"failed","answer":"","error":repr(error),"model_call_cost":measured(before)}
                (trace/(name+"_failure.json")).write_text(json.dumps(predictions[name],indent=2))
        result={"sample_id":row["sample_id"],"question":prompt,"image_sha256":hashlib.sha256(Path(row["image_path"]).read_bytes()).hexdigest(),
            "status":"ok" if all(p["status"]=="ok" for p in predictions.values()) else "partial_failure",
            "predictions":predictions,"shared_extraction_cost":extraction}
        with (out/"predictions.jsonl").open("a") as stream:
            stream.write(json.dumps(result)+"\n")
        print(json.dumps({"completed":index+1,"total":len(rows),"sample_id":row["sample_id"],
            "answers":{name:p["answer"] for name,p in predictions.items()},"failed_methods":[name for name,p in predictions.items() if p["status"]!="ok"]}),flush=True)
