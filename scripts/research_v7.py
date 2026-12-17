"""Fixed-native global view, self-generated evidence bank and conservative gate.

No annotation/answer inputs. Teacher forcing evaluates only this model's own
generated tokens. Global pixel tensors stay exactly equal across all views.
"""
import argparse
import hashlib
import json
import math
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
from tracecrop.visual_evidence import null_crop,query_proposal,choose_outputs

parser=argparse.ArgumentParser()
for key in ["questions","model","upstream","output","config"]:
    parser.add_argument("--"+key,required=True)
parser.add_argument("--precreated-isolated-output",action="store_true")
args=parser.parse_args()
cfg=json.loads(Path(args.config).read_text())
assert cfg["global_cap"]==256
out=Path(args.output)
if args.precreated_isolated_output:
    assert sorted(p.name for p in out.iterdir())==["isolation.json"]
else:
    out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,args.upstream)
from utils import prepare_qwen2_5_input,bbox_from_att_image_adaptive
processor=AutoProcessor.from_pretrained(args.model,max_pixels=256*784,use_fast=False,local_files_only=True)
processor.image_processor.size["longest_edge"]=256*784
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
        stats["dense_attention_pairs"]+=int(ids.shape[0]*ids.shape[1]*keyword["attention_mask"].shape[-1])
model.register_forward_pre_hook(hook,with_kwargs=True)
def prepare(images,prompt):
    content=[*[{"type":"image","image":im} for im in images],{"type":"text","text":prompt}]
    return prepare_qwen2_5_input([{"role":"user","content":content}],processor).to(model.device,torch.bfloat16)
count=lambda inputs:int((inputs.input_ids==model.config.image_token_id).sum())
delta=lambda previous:{key:stats[key]-previous[key] for key in stats}
def generate(inputs):
    before=dict(stats)
    ids=model.generate(**inputs,do_sample=False,max_new_tokens=cfg["max_new_tokens"])[:,inputs.input_ids.shape[1]:]
    return ids[0].tolist(),processor.batch_decode(ids,skip_special_tokens=True)[0],delta(before)
def score(inputs,tokens):
    assert tokens
    context_length=inputs.input_ids.shape[1]
    target=torch.tensor([tokens],device=model.device,dtype=inputs.input_ids.dtype)
    ids=torch.cat([inputs.input_ids,target],dim=1)
    mask=torch.cat([inputs.attention_mask,torch.ones_like(target)],dim=1)
    base_positions,_=model.get_rope_index(inputs.input_ids,image_grid_thw=inputs.image_grid_thw,attention_mask=inputs.attention_mask)
    continuation=(torch.arange(len(tokens),device=model.device)+base_positions.max()+1).view(1,1,-1).expand(3,1,-1)
    positions=torch.cat([base_positions,continuation],dim=2)
    if cfg.get("force_probe_for_audit",False):
        reference_positions,_=model.get_rope_index(ids,image_grid_thw=inputs.image_grid_thw,attention_mask=mask)
        assert torch.equal(positions,reference_positions),"Teacher-forcing position mismatch"
    output=model(input_ids=ids,attention_mask=mask,position_ids=positions,
        pixel_values=inputs.pixel_values,image_grid_thw=inputs.image_grid_thw,use_cache=False)
    logp=output.logits[0,context_length-1:context_length+len(tokens)-1].float().log_softmax(-1)
    values=logp.gather(1,target[0,:,None]).squeeze(1)
    likelihood=float(values.mean().item())
    entropy=float(-(logp[0].exp()*logp[0]).sum().item())
    del output,logp
    return likelihood,entropy
def resize_budget(image,cap):
    if cap<4:
        raise ValueError("Crop cap below native minimum")
    w,h=image.size
    scale=min(1,math.sqrt(cap*784/(w*h)))
    cols=max(1,int(w*scale//28))
    rows=max(1,int(h*scale//28))
    while cols*rows>cap:
        if cols>=rows:
            cols-=1
        else:
            rows-=1
    while cols*rows<4:
        if cols<=rows:
            cols+=1
        else:
            rows+=1
    assert cols*rows<=cap
    return image.resize((cols*28,rows*28),Image.Resampling.BICUBIC)
def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

layers=list(range(model.config.num_hidden_layers))
manifest={"config":cfg,"runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "module_sha256":{p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in ["tracecrop/visual_evidence.py","tracecrop/attention.py"]},
    "questions_sha256":hashlib.sha256(Path(args.questions).read_bytes()).hexdigest(),
    "model_provenance":json.loads((root/"verified_model.json").read_text()),
    "generation_config":model.generation_config.to_dict(),"generation_overrides":{"do_sample":False,"max_new_tokens":cfg["max_new_tokens"]},
    "image_token_id":model.config.image_token_id,"layers":layers,
    "accounting":"No global-resolution increase. Original baseline standalone cost is question/general extraction plus its own generation. Selector controls are charged the identical complete probe bank; cheaper optimized standalone versions are not claimed. Score bank skipped only if all candidate answer strings are identical. Component time excludes trace writes and is not isolated latency.",
    "scoring":"Fresh full teacher-forcing forwards; only model-generated token IDs, including EOS; no prefix-cache approximation or labels."}
(out/"manifest.json").write_text(json.dumps(manifest,indent=2,default=str))
rows=[json.loads(line) for line in Path(args.questions).read_text().splitlines()]
with torch.inference_mode():
    for index,row in enumerate(rows):
        assert set(row)=={"sample_id","image_path","question"}
        trace=out/str(index)
        trace.mkdir()
        image=Image.open(row["image_path"]).convert("RGB")
        prompt=row["question"]+" Answer the question using a single word or phrase."
        generic="Write a general description of the image. Answer the question using a single word or phrase."
        empty=" Answer the question using a single word or phrase."
        native=prepare([image],prompt)
        n=count(native)
        shape=tuple((native.image_grid_thw[0,1:]//model.config.vision_config.spatial_merge_size).tolist())
        raw_pixels=int(native.image_grid_thw[0].prod())
        torch.cuda.synchronize()
        started=time.perf_counter()
        before=dict(stats)
        heads=[]
        means22=[]
        extraction_cost=[]
        for inputs in [native,prepare([image],generic),prepare([image],empty)]:
            local_before=dict(stats)
            ids=inputs.input_ids[0].tolist()
            start=ids.index(model.config.vision_start_token_id)+1
            end=ids.index(model.config.vision_end_token_id)
            output=model(**inputs,output_attentions=True,use_cache=False)
            means22.append(output.attentions[22][0,:,-1,start:end].mean(0).float().cpu().numpy().reshape(shape))
            heads.append(np.stack([output.attentions[l][0,:,-1,start:end].float().cpu().numpy().reshape((-1,*shape)) for l in layers]))
            extraction_cost.append(delta(local_before))
            del output
        baseline=means22[0]/means22[1]
        assert np.isfinite(baseline).all()
        reference=tuple(map(int,bbox_from_att_image_adaptive(baseline,image.size,224)))
        proposed,proposal_info=query_proposal(heads[0],heads[2],layers,cfg["top_heads"])
        alternative=reference if proposal_info["no_positive_signal"] else match_box_geometry(bbox_from_att_image_adaptive(proposed,image.size,224),reference,image.size)
        extraction=delta(before)
        trace_seconds=0.
        writing=time.perf_counter()
        np.save(trace/"attention.npy",baseline)
        np.save(trace/"query_proposal.npy",proposed)
        np.savez_compressed(trace/"head_maps.npz",question=heads[0],generic=heads[1],query_removed=heads[2])
        trace_seconds+=time.perf_counter()-writing
        del heads
        crop_a,crop_b=image.crop(reference),image.crop(alternative)
        a_inputs=prepare([image,crop_a],prompt)
        c0=count(a_inputs)-n
        pair_enabled=iou(reference,alternative)<cfg["pair_max_iou"] and c0>=8
        views=[[crop_a],[crop_b]]
        if pair_enabled:
            first=resize_budget(crop_a,c0//2)
            first_tokens=first.width*first.height//784
            second=resize_budget(crop_b,c0-first_tokens)
            views.append([first,second])
        else:
            views.append(views[0])
        prepared=[]
        for i,crops in enumerate(views):
            inputs=a_inputs if i==0 else prepare([image,*crops],prompt)
            assert torch.equal(inputs.image_grid_thw[0],native.image_grid_thw[0])
            assert torch.equal(inputs.pixel_values[:raw_pixels],native.pixel_values)
            assert count(inputs)<=n+c0
            if i<2:
                assert count(inputs)==n+c0
            prepared.append(inputs)
        generated=[]
        answers=[]
        generation_cost=[]
        for i,inputs in enumerate(prepared):
            duplicate=next((j for j in range(i) if views[i] is views[j] or (i==1 and reference==alternative)),None)
            if duplicate is not None:
                generated.append(generated[duplicate])
                answers.append(answers[duplicate])
                generation_cost.append({key:0 for key in stats})
            else:
                token_ids,answer,cost=generate(inputs)
                generated.append(token_ids)
                answers.append(answer)
                generation_cost.append(cost)
        # Same three-image format and identical local grids as C, but both
        # local views contain A: isolates complementary content from format.
        duplicate_views=[crop_a.resize(crop.size,Image.Resampling.BICUBIC) for crop in views[2]] if pair_enabled else views[0]
        duplicate_inputs=prepare([image,*duplicate_views],prompt) if pair_enabled else a_inputs
        assert torch.equal(duplicate_inputs.image_grid_thw,prepared[2].image_grid_thw)
        assert torch.equal(duplicate_inputs.pixel_values[:raw_pixels],native.pixel_values)
        if pair_enabled:
            duplicate_tokens,duplicate_answer,duplicate_cost=generate(duplicate_inputs)
        else:
            duplicate_tokens,duplicate_answer,duplicate_cost=generated[0],answers[0],{key:0 for key in stats}
        bank=np.zeros((3,3,3),dtype=np.float64)
        entropy=np.zeros(3,dtype=np.float64)
        score_calls_before=dict(stats)
        agreement=answers[0]==answers[1]==answers[2]
        skip_scoring=agreement and not cfg.get("force_probe_for_audit",False)
        if not skip_scoring:
            for i,crops in enumerate(views):
                duplicate=next((j for j in range(i) if views[i] is views[j] or (i==1 and reference==alternative)),None)
                if duplicate is not None:
                    bank[i]=bank[duplicate]
                    entropy[i]=entropy[duplicate]
                    continue
                contexts=[prepared[i]]
                for kind in cfg["nulls"]:
                    nulls=[]
                    for j,crop in enumerate(crops):
                        seed=int(hashlib.sha256((row["sample_id"]+":"+str(i)+":"+str(j)).encode()).hexdigest()[:8],16)
                        altered=null_crop(crop,kind,seed)
                        nulls.append(altered)
                        writing=time.perf_counter()
                        altered.save(trace/("view"+str(i)+"_"+kind+"_"+str(j)+".png"))
                        trace_seconds+=time.perf_counter()-writing
                    inputs=prepare([image,*nulls],prompt)
                    assert torch.equal(inputs.image_grid_thw,prepared[i].image_grid_thw)
                    assert torch.equal(inputs.input_ids,prepared[i].input_ids)
                    assert torch.equal(inputs.pixel_values[:raw_pixels],native.pixel_values)
                    contexts.append(inputs)
                for condition,inputs in enumerate(contexts):
                    cache={}
                    for k,tokens in enumerate(generated):
                        key=tuple(tokens)
                        if key not in cache:
                            cache[key]=score(inputs,tokens)
                        bank[i,condition,k],ent=cache[key]
                        if condition==0 and k==0:
                            entropy[i]=ent
        selected,diagnostic=choose_outputs(answers,bank,entropy,cfg["numerical_tolerance"])
        seed=int(hashlib.sha256(row["sample_id"].encode()).hexdigest()[:8],16)
        selected["random_select"]=seed%3
        selected["duplicate_pair"]=3
        score_cost=delta(score_calls_before)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-started-trace_seconds
        total=delta(before)
        all_answers=answers+[duplicate_answer]
        all_prepared=prepared+[duplicate_inputs]
        predictions={name:{"status":"ok","answer":all_answers[selected[name]],"selected_view":selected[name],
            "final_visual_tokens":count(all_prepared[selected[name]]),"global_visual_tokens":n,"crop_token_upper_bound":c0} for name in cfg["methods"]}
        original_cost={key:extraction_cost[0][key]+extraction_cost[1][key]+generation_cost[0][key] for key in stats}
        for i,(crops,inputs) in enumerate(zip(views,prepared)):
            for j,crop in enumerate(crops):
                crop.save(trace/("view"+str(i)+"_real_"+str(j)+".png"))
            (trace/("view"+str(i)+"_input.json")).write_text(json.dumps({"input_ids":inputs.input_ids.tolist(),"image_grid_thw":inputs.image_grid_thw.tolist()}))
        for j,crop in enumerate(duplicate_views):
            crop.save(trace/("view3_real_"+str(j)+".png"))
        (trace/"view3_input.json").write_text(json.dumps({"input_ids":duplicate_inputs.input_ids.tolist(),"image_grid_thw":duplicate_inputs.image_grid_thw.tolist()}))
        result={"sample_id":row["sample_id"],"question":row["question"],"status":"ok","predictions":predictions,
            "image_sha256":hashlib.sha256(Path(row["image_path"]).read_bytes()).hexdigest(),"native_grid":native.image_grid_thw.tolist(),
            "global_pixels_exactly_unchanged":True,"reference_bbox":reference,"alternative_bbox":alternative,
            "pair_enabled":pair_enabled,"pair_iou":iou(reference,alternative),"proposal":proposal_info,
            "generated_answers":answers,"generated_token_ids":generated,"score_bank":bank.tolist() if not skip_scoring else None,
            "duplicate_pair_answer":duplicate_answer,"duplicate_pair_token_ids":duplicate_tokens,"duplicate_pair_cost":duplicate_cost,
            "scoring_skipped_identical_answers":skip_scoring,"selection_diagnostic":diagnostic,
            "costs":{"complete_bank":total,"original_vicrop_standalone":original_cost,"extraction":extraction,"scoring":score_cost,
                "generation":generation_cost,"accounted_seconds":elapsed}}
        with (out/"predictions.jsonl").open("a") as stream:
            stream.write(json.dumps(result)+"\n")
        print(json.dumps({"completed":index+1,"total":len(rows),"pair_enabled":pair_enabled,"scoring_skipped":skip_scoring}),flush=True)
