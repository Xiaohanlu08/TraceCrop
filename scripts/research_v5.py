"""Budget-accounted controls and development-only attention research.

All candidates share exactly two physical localization forwards. We report
shared extraction cost and each candidate's marginal generation cost, plus
the standalone prefill budget (extraction + generation) for fair accounting.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
import transformers
from PIL import Image
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tracecrop.attention import fuse_maps,match_box_geometry,normalized_entropy
from tracecrop.reliability import agreement_fusion,visual_support


def main():
    parser=argparse.ArgumentParser()
    for key in ["questions","model","upstream","output","config"]:
        parser.add_argument("--"+key,required=True)
    parser.add_argument("--precreated-isolated-output",action="store_true")
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    allowed={"direct","baseline","random","center","counterfactual","highres","layer","fusion","route","reliable","support","budget_direct"}
    assert all(m["kind"] in allowed for m in cfg["methods"])
    names=[m["name"] for m in cfg["methods"]]
    assert len(set(names))==len(names)
    rows=[json.loads(line) for line in Path(args.questions).read_text().splitlines()]
    assert all(set(r)=={"sample_id","image_path","question"} for r in rows)
    assert len({r["sample_id"] for r in rows})==len(rows)
    out=Path(args.output)
    if args.precreated_isolated_output:
        assert sorted(p.name for p in out.iterdir())==["isolation.json"]
    else:
        out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,args.upstream)
    from utils import encode_base64,prepare_qwen2_5_input,bbox_from_att_image_adaptive
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    processor=AutoProcessor.from_pretrained(args.model,max_pixels=256*784,local_files_only=True,use_fast=False)
    processor.image_processor.size["longest_edge"]=256*784
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model,torch_dtype=torch.bfloat16,
        attn_implementation="eager",local_files_only=True).to("cuda").eval()
    layers=sorted(set(cfg.get("layers",[22])+[22]))
    assert all(0<=l<model.config.num_hidden_layers for l in layers)
    stats={"calls":0,"visual_tokens":0,"dense_attention_pairs":0}
    def hook(module,positional,keyword):
        stats["calls"]+=1
        ids=keyword.get("input_ids")
        if ids is not None:
            if keyword.get("pixel_values") is not None:
                stats["visual_tokens"]+=int((ids==model.config.image_token_id).sum())
            stats["dense_attention_pairs"]+=int(ids.shape[1]*keyword["attention_mask"].shape[-1])
    model.register_forward_pre_hook(hook,with_kwargs=True)
    def tick():
        torch.cuda.synchronize()
        return time.perf_counter(),dict(stats)
    def cost(before):
        torch.cuda.synchronize()
        return {"seconds":time.perf_counter()-before[0],**{key:stats[key]-before[1][key] for key in stats}}
    def prepare(images,prompt,max_pixels=256*784):
        messages=[{"role":"user","content":[
            *[{"type":"image","image":"data:image;base64,"+(global_image64 if im is image else encode_base64(im))} for im in images],
            {"type":"text","text":prompt}]}]
        previous=processor.image_processor.size["longest_edge"]
        processor.image_processor.size["longest_edge"]=max_pixels
        try:
            return prepare_qwen2_5_input(messages,processor).to(model.device,torch.bfloat16)
        finally:
            processor.image_processor.size["longest_edge"]=previous
    def count(inputs):
        return int((inputs.input_ids==model.config.image_token_id).sum())
    def generate(inputs):
        before=tick()
        ids=model.generate(**inputs,max_new_tokens=20,do_sample=False)
        answer=processor.batch_decode(ids[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
        return {"answer":answer,"final_visual_tokens":count(inputs),"generation_cost":cost(before)}
    manifest={"config":cfg,"questions_sha256":hashlib.sha256(Path(args.questions).read_bytes()).hexdigest(),
        "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "attention_module_sha256":hashlib.sha256((root/"tracecrop/attention.py").read_bytes()).hexdigest(),
        "reliability_module_sha256":hashlib.sha256((root/"tracecrop/reliability.py").read_bytes()).hexdigest(),
        "torch":torch.__version__,"transformers":transformers.__version__,"transformers_path":transformers.__file__,
        "layers":layers,"seed":42,"processor":processor.to_dict(),"generation":{"max_new_tokens":20,"do_sample":False},
        "model_provenance":json.loads((root/"verified_model.json").read_text()),
        "full_generation_config":model.generation_config.to_dict(),
        "accounting":"two shared localization forwards; standalone sums measured extraction except direct/budget_direct; dense_attention_pairs is an LLM Q*K proxy across all calls, not full FLOPs"}
    if args.precreated_isolated_output:
        manifest["isolation"]=json.loads((out/"isolation.json").read_text())
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,default=str))
    for index,row in enumerate(rows):
        trace=out/str(index)
        trace.mkdir()
        predictions={}
        image=Image.open(row["image_path"]).convert("RGB")
        global_image64=encode_base64(image)  # identical bytes reused across candidates
        prompt=row["question"]+" Answer the question using a single word or phrase."
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.inference_mode():
                question_inputs=prepare([image],prompt)
                general_inputs=prepare([image],"Write a general description of the image. Answer the question using a single word or phrase.")
                merge=model.config.vision_config.spatial_merge_size
                shape=tuple((question_inputs.image_grid_thw[0,1:]//merge).tolist())
                assert question_inputs.image_grid_thw[0,0]==1
                vectors=[]
                before=tick()
                for inputs in [question_inputs,general_inputs]:
                    ids=inputs.input_ids[0].tolist()
                    start=ids.index(model.config.vision_start_token_id)+1
                    end=ids.index(model.config.vision_end_token_id)
                    assert end-start==int(np.prod(shape))
                    outputs=model(**inputs,output_attentions=True)
                    vectors.append({l:outputs.attentions[l][0,:,-1,start:end].mean(0).float().cpu().numpy().reshape(shape) for l in layers})
                    del outputs
                extraction=cost(before)
                extraction_peak=torch.cuda.max_memory_allocated()
                maps={}
                for layer in layers:
                    epsilon=max(float(vectors[1][layer].mean())*1e-6,np.finfo(np.float32).tiny)
                    maps[layer]=vectors[0][layer]/np.maximum(vectors[1][layer],epsilon)
                baseline_map=vectors[0][22]/vectors[1][22]
                assert np.isfinite(baseline_map).all()
                np.save(trace/"attention.npy",baseline_map)
                np.savez_compressed(trace/"layer_maps.npz",**{str(l):m for l,m in maps.items()})
                reference=tuple(map(int,bbox_from_att_image_adaptive(baseline_map,image.size,224)))
                assert 0<=reference[0]<reference[2]<=image.width and 0<=reference[1]<reference[3]<=image.height
                reference_inputs=prepare([image,image.crop(reference)],prompt)
                reference_tokens=count(reference_inputs)
                support=visual_support(image,shape)
                np.save(trace/"visual_support.npy",support)
                for method in cfg["methods"]:
                    kind,name=method["kind"],method["name"]
                    method_started=tick()
                    torch.cuda.reset_peak_memory_stats()
                    bbox=None
                    extra={}
                    if kind=="route":
                        signal=normalized_entropy(baseline_map)
                        extra.update({"route_entropy":signal,"route_threshold":method["threshold"]})
                        if signal>=method["threshold"]:
                            kind="highres"
                            extra["route_branch"]="highres"
                        else:
                            method=method["crop"]
                            kind=method["kind"]
                            assert kind in ["baseline","layer","fusion"]
                            extra["route_branch"]="crop"
                    if kind=="direct":
                        inputs=question_inputs
                    elif kind=="budget_direct":
                        upper=3*count(question_inputs)
                        pixels=upper*784
                        inputs=prepare([image],prompt,pixels)
                        while count(inputs)>upper:
                            pixels-=784
                            inputs=prepare([image],prompt,pixels)
                        extra["visual_token_upper_bound"]=upper
                    elif kind=="highres":
                        pixels=reference_tokens*784
                        inputs=prepare([image],prompt,pixels)
                        while count(inputs)>reference_tokens and pixels>4*784:
                            pixels-=784
                            inputs=prepare([image],prompt,pixels)
                        extra["token_gap_to_vicrop"]=reference_tokens-count(inputs)
                    else:
                        if kind=="baseline":
                            bbox=reference
                        elif kind in ["layer","fusion","reliable","support"]:
                            if kind=="layer":
                                candidate=maps[method["layer"]]
                            elif kind=="fusion":
                                candidate=fuse_maps([maps[l] for l in cfg["fusion_layers"]],method["mode"])
                            elif kind=="support":
                                candidate=support
                            else:
                                selected_layers=method.get("layers",cfg["fusion_layers"])
                                candidate,diagnostic=agreement_fusion([maps[l] for l in selected_layers],
                                    support if method.get("support",False) else None,method["mode"])
                                diagnostic["layers"]=selected_layers
                                (trace/(name+"_reliability.json")).write_text(json.dumps(diagnostic,indent=2))
                                extra["layer_weights"]=diagnostic["weights"]
                                extra["layer_ids"]=selected_layers
                            assert np.isfinite(candidate).all()
                            np.save(trace/(name+"_attention.npy"),candidate)
                            candidate_box=bbox_from_att_image_adaptive(candidate,image.size,224)
                            bbox=match_box_geometry(candidate_box,reference,image.size)
                        elif kind=="random":
                            rng=random.Random(42+index)
                            width,height=reference[2]-reference[0],reference[3]-reference[1]
                            x,y=rng.randint(0,image.width-width),rng.randint(0,image.height-height)
                            bbox=(x,y,x+width,y+height)
                        elif kind=="center":
                            bbox=match_box_geometry((0,0,image.width,image.height),reference,image.size)
                        elif kind=="counterfactual":
                            bbox=reference
                        else:
                            raise ValueError(kind)
                        crop=image.crop(bbox)
                        if kind=="counterfactual":
                            others=[r for r in rows[index+1:]+rows[:index] if r["image_path"]!=row["image_path"]]
                            assert others,"Counterfactual requires another image"
                            other=others[0]
                            crop=Image.open(other["image_path"]).convert("RGB").resize(crop.size)
                            extra["counterfactual_source_id"]=other["sample_id"]
                        crop.save(trace/(name+"_crop.png"))
                        inputs=reference_inputs if kind=="baseline" else prepare([image,crop],prompt)
                        assert count(inputs)==reference_tokens,(name,count(inputs),reference_tokens)
                    prediction=generate(inputs)
                    prediction.update(extra)
                    prediction["bbox"]=bbox
                    independent=kind in ["direct","budget_direct"]
                    prediction["standalone_prefill_visual_tokens"]=prediction["generation_cost"]["visual_tokens"]+(0 if independent else extraction["visual_tokens"])
                    prediction["standalone_forward_calls"]=prediction["generation_cost"]["calls"]+(0 if independent else extraction["calls"])
                    prediction["standalone_dense_attention_pairs"]=prediction["generation_cost"]["dense_attention_pairs"]+(0 if independent else extraction["dense_attention_pairs"])
                    prediction["method_wall_seconds"]=cost(method_started)["seconds"]
                    prediction["standalone_accounted_seconds"]=prediction["method_wall_seconds"]+(0 if independent else extraction["seconds"])
                    prediction["standalone_peak_allocated_bytes"]=max(torch.cuda.max_memory_allocated(),0 if independent else extraction_peak)
                    predictions[name]=prediction
                result={"sample_id":row["sample_id"],"question":row["question"],"status":"ok","predictions":predictions,
                    "shared_extraction_cost":extraction,"peak_memory_bytes":torch.cuda.max_memory_allocated(),
                    "image_sha256":hashlib.sha256(Path(row["image_path"]).read_bytes()).hexdigest()}
        except Exception as error:
            result={"sample_id":row["sample_id"],"status":"failed","error":repr(error),"predictions":predictions}
            (trace/"failure.json").write_text(json.dumps(result,indent=2))
            raise
        finally:
            with (out/"predictions.jsonl").open("a") as stream:
                stream.write(json.dumps(result,default=str)+"\n")
        print(json.dumps({"sample_id":row["sample_id"],"completed":index+1,"total":len(rows),"answers":{k:v["answer"] for k,v in predictions.items()}}),flush=True)


if __name__=="__main__":
    main()
