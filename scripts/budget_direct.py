"""Single-pass high-resolution reading within ViCrop's cumulative visual budget.

The native view has N visual tokens. ViCrop requires 2*N for localization and
N+crop_tokens for its final answer. This reader uses at most 3*N total, with
no localization forwards, no answer-based selection and no model updates.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import torch
import transformers
from PIL import Image
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration

parser=argparse.ArgumentParser()
for key in ["questions","model","upstream","output"]:
    parser.add_argument("--"+key,required=True)
parser.add_argument("--precreated-isolated-output",action="store_true")
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
out=Path(args.output)
if args.precreated_isolated_output:
    assert sorted(p.name for p in out.iterdir())==["isolation.json"]
else:
    out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,args.upstream)
from utils import encode_base64,prepare_qwen2_5_input
torch.manual_seed(42)
processor=AutoProcessor.from_pretrained(args.model,max_pixels=256*784,use_fast=False,local_files_only=True)
processor.image_processor.size["longest_edge"]=256*784
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model,torch_dtype=torch.bfloat16,
    attn_implementation="eager",local_files_only=True).to("cuda").eval()
stats={"calls":0,"visual_tokens":0}
def hook(module,positional,keyword):
    stats["calls"]+=1
    ids=keyword.get("input_ids")
    if ids is not None:
        stats["visual_tokens"]+=int((ids==model.config.image_token_id).sum())
model.register_forward_pre_hook(hook,with_kwargs=True)
rows=[json.loads(line) for line in Path(args.questions).read_text().splitlines()]
assert all(set(r)=={"sample_id","image_path","question"} for r in rows)
manifest={"config":{"phase":"fixed-cumulative-budget-reallocation","multiplier":3,
    "methods":[{"name":"selected","kind":"budget_direct"}]},
    "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "questions_sha256":hashlib.sha256(Path(args.questions).read_bytes()).hexdigest(),
    "model_provenance":json.loads((root/"verified_model.json").read_text()),
    "torch":torch.__version__,"transformers":transformers.__version__,"processor":processor.to_dict(),
    "cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(),"torch_dtype":"bfloat16","seed":42,
    "image_token_id":model.config.image_token_id,"spatial_merge_size":model.config.vision_config.spatial_merge_size,
    "generation":{"max_new_tokens":20,"do_sample":False},"localization_forward_calls":0}
if args.precreated_isolated_output:
    manifest["isolation"]=json.loads((out/"isolation.json").read_text())
(out/"manifest.json").write_text(json.dumps(manifest,indent=2,default=str))
for index,row in enumerate(rows):
    trace=out/str(index)
    trace.mkdir()
    before=dict(stats)
    torch.cuda.synchronize()
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    image=Image.open(row["image_path"]).convert("RGB")
    prompt=row["question"]+" Answer the question using a single word or phrase."
    messages=[{"role":"user","content":[{"type":"image","image":"data:image;base64,"+encode_base64(image)},
        {"type":"text","text":prompt}]}]
    def prepare(pixels):
        processor.image_processor.size["longest_edge"]=pixels
        return prepare_qwen2_5_input(messages,processor)
    native=prepare(256*784)
    native_tokens=int((native.input_ids==model.config.image_token_id).sum())
    budget=3*native_tokens
    pixels=budget*784
    inputs=prepare(pixels)
    while int((inputs.input_ids==model.config.image_token_id).sum())>budget:
        pixels-=784
        inputs=prepare(pixels)
    inputs=inputs.to(model.device,torch.bfloat16)
    with torch.inference_mode():
        gpu_start=time.perf_counter()
        ids=model.generate(**inputs,max_new_tokens=20,do_sample=False)
        torch.cuda.synchronize()
        generation_seconds=time.perf_counter()-gpu_start
    answer=processor.batch_decode(ids[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
    elapsed=time.perf_counter()-start
    visual_tokens=int((inputs.input_ids==model.config.image_token_id).sum())
    assert visual_tokens<=budget
    actual={k:stats[k]-before[k] for k in stats}
    assert actual["visual_tokens"]==visual_tokens
    prediction={"answer":answer,"bbox":None,"crop_count":0,"native_visual_tokens":native_tokens,
        "final_visual_tokens":visual_tokens,"standalone_prefill_visual_tokens":actual["visual_tokens"],
        "standalone_forward_calls":actual["calls"],"generation_cost":{**actual,"seconds":generation_seconds},
        "standalone_seconds":elapsed,"visual_token_upper_bound":budget}
    result={"sample_id":row["sample_id"],"question":row["question"],"status":"ok",
        "predictions":{"selected":prediction},"image_sha256":hashlib.sha256(Path(row["image_path"]).read_bytes()).hexdigest(),
        "peak_memory_bytes":torch.cuda.max_memory_allocated()}
    (trace/"input.json").write_text(json.dumps({"image_grid_thw":inputs.image_grid_thw.tolist(),
        "input_ids":inputs.input_ids.tolist(),"native_visual_tokens":native_tokens,"budget":budget},indent=2))
    with (out/"predictions.jsonl").open("a") as stream:
        stream.write(json.dumps(result)+"\n")
    print(json.dumps({"sample_id":row["sample_id"],"completed":index+1,"total":len(rows),"answer":answer,
        "visual_tokens":visual_tokens,"budget":budget}),flush=True)
