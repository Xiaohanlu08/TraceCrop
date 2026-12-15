"""Synthetic Direct/Original ViCrop/size-matched Random Crop smoke test.

Inference consumes questions only. Synthetic answers are stored in a separate
file and never read here. This is an instrumented compatibility run, not a
benchmark reproduction or an equivalence claim for the bundled Transformers.
"""
import argparse
import hashlib
import importlib.metadata
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--precreated-isolated-output", action="store_true")
    args = parser.parse_args()
    output = Path(args.output)
    if args.precreated_isolated_output:
        assert sorted(p.name for p in output.iterdir())==["isolation.json"], "Isolated output must contain only proof"
    else:
        output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, args.upstream)
    from qwen2_5_methods import rel_attention_qwen2_5, ATT_LAYER
    from utils import bbox_from_att_image_adaptive, encode_base64, prepare_qwen2_5_input
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    processor = AutoProcessor.from_pretrained(args.model, max_pixels=256*28*28, local_files_only=True)
    processor.image_processor.size["longest_edge"] = 256*28*28
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="eager",
        local_files_only=True).to("cuda").eval()
    assert ATT_LAYER < model.config.num_hidden_layers
    forward_stats={"calls":0,"prefill_visual_tokens":0}
    def record_forward(module, positional, keyword):
        forward_stats["calls"]+=1
        ids=keyword.get("input_ids")
        if ids is not None:
            forward_stats["prefill_visual_tokens"]+=int((ids==model.config.image_token_id).sum())
    model.register_forward_pre_hook(record_forward,with_kwargs=True)
    def checkpoint():
        torch.cuda.synchronize()
        return time.perf_counter(),dict(forward_stats)
    def measurement(before):
        torch.cuda.synchronize()
        return {"seconds":time.perf_counter()-before[0],
            **{key:forward_stats[key]-before[1][key] for key in forward_stats}}
    manifest = {"seed":42, "torch":torch.__version__, "cuda":torch.version.cuda,
        "transformers":transformers.__version__, "transformers_path":transformers.__file__,
        "gpu":torch.cuda.get_device_name(), "attention_layer":ATT_LAYER,
        "num_hidden_layers":model.config.num_hidden_layers,
        "processor":processor.to_dict(), "model":args.model,
        "questions_sha256":hashlib.sha256(Path(args.questions).read_bytes()).hexdigest(),
        "generation":{"max_new_tokens":20,"do_sample":False},
        "classification":"instrumented compatibility smoke; no benchmark score"}
    manifest["model_provenance"]=json.loads((Path(__file__).resolve().parents[1]/"verified_model.json").read_text())
    manifest["runner_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.precreated_isolated_output:
        manifest["isolation"]=json.loads((output/"isolation.json").read_text())
    manifest["upstream_source_sha256"]={name:hashlib.sha256((Path(args.upstream)/name).read_bytes()).hexdigest()
        for name in ["qwen2_5_methods.py","utils.py"]}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2,default=str))
    def answer(images, question):
        messages=[{"role":"user","content":[
            *[{"type":"image","image":"data:image;base64,"+encode_base64(im)} for im in images],
            {"type":"text","text":question}]}]
        inputs=prepare_qwen2_5_input(messages,processor).to(model.device,torch.bfloat16)
        count=int((inputs.input_ids==model.config.image_token_id).sum())
        ids=model.generate(**inputs,max_new_tokens=20,do_sample=False)
        return processor.batch_decode(ids[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0], count
    records=[json.loads(line) for line in Path(args.questions).read_text().splitlines()]
    for index,record in enumerate(records):
        assert set(record)=={"sample_id","image_path","question"}, "Unexpected inference fields"
        trace=output/str(index)
        trace.mkdir()
        image=Image.open(record["image_path"]).convert("RGB")
        prompt=record["question"]+" Answer the question using a single word or phrase."
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        try:
            with torch.inference_mode():
                before=checkpoint()
                direct,direct_tokens=answer([image],prompt)
                direct_cost=measurement(before)
                before=checkpoint()
                attention=rel_attention_qwen2_5(image,prompt,
                    "Write a general description of the image. Answer the question using a single word or phrase.",model,processor)
                np.save(trace/"attention.npy",attention)
                assert np.isfinite(attention).all(), "Non-finite original relative attention"
                bbox=bbox_from_att_image_adaptive(attention,image.size,224)
                x1,y1,x2,y2=map(int,bbox)
                assert 0<=x1<x2<=image.width and 0<=y1<y2<=image.height
                crop=image.crop(bbox)
                crop.save(trace/"crop.png")
                vicrop,vi_tokens=answer([image,crop],prompt)
                vicrop_cost=measurement(before)
                rng=random.Random(42+index)
                width,height=x2-x1,y2-y1
                rx=rng.randint(0,image.width-width)
                ry=rng.randint(0,image.height-height)
                rb=(rx,ry,rx+width,ry+height)
                random_crop=image.crop(rb)
                random_crop.save(trace/"random_crop.png")
                before=checkpoint()
                rand,random_tokens=answer([image,random_crop],prompt)
                random_cost=measurement(before)
                assert vi_tokens==random_tokens
            result={"sample_id":record["sample_id"],"question":record["question"],
                "direct":direct,"vicrop":vicrop,"random_crop":rand,"bbox":list(bbox),
                "random_bbox":rb,"final_visual_tokens":[direct_tokens,vi_tokens,random_tokens],
                "costs":{"direct":direct_cost,"vicrop":vicrop_cost,"random_crop":random_cost},
                "seconds":time.perf_counter()-start,"peak_memory_bytes":torch.cuda.max_memory_allocated(),
                "status":"ok"}
        except Exception as error:
            result={"sample_id":record["sample_id"],"status":"failed","error":repr(error)}
            (trace/"failure.json").write_text(json.dumps(result,indent=2))
            raise
        finally:
            if "result" in locals():
                with (output/"predictions.jsonl").open("a") as stream:
                    stream.write(json.dumps(result,default=str)+"\n")
        print(json.dumps(result,default=str),flush=True)


if __name__=="__main__":
    main()
