"""Reconstruct prefill lengths from saved grids + actual tokenizer template.

No pixel processing or labels. Confirm the template identity against a real
saved processor input before interpreting these counts as a work proxy.
"""
import argparse
import json
from pathlib import Path
import statistics
import numpy as np
from transformers import AutoProcessor,AutoConfig

parser=argparse.ArgumentParser()
for key in ["run","model","output","processor-reference"]:
    parser.add_argument("--"+key,required=True)
args=parser.parse_args()
processor=AutoProcessor.from_pretrained(args.model,max_pixels=256*784,use_fast=False,local_files_only=True)
model=AutoConfig.from_pretrained(args.model,local_files_only=True)
def raw(prompt,count):
    content=[*[{"type":"image"} for _ in range(count)],{"type":"text","text":prompt}]
    text=processor.apply_chat_template([{"role":"user","content":content}],tokenize=False,add_generation_prompt=True)
    ids=processor.tokenizer([text],padding=True,return_tensors="pt").input_ids[0].tolist()
    assert ids.count(model.image_token_id)==count
    return ids
# Independent saved budget input contains the full exact processor IDs.
reference=json.loads(Path(args.processor_reference).read_text())
prompt=reference["question"]+" Answer the question using a single word or phrase."
ids=raw(prompt,1)
count=reference["visual_tokens"]
expanded=[v for token in ids for v in ([token]*count if token==model.image_token_id else [token])]
assert expanded==reference["input_ids"],"Template expansion differs from actual processor IDs"
run=Path(args.run)
manifest=json.loads((run/"manifest.json").read_text())
rows=[json.loads(line) for line in (run/"predictions.jsonl").read_text().splitlines()]
records=[]
for i,row in enumerate(rows):
    prompt=row["question"]+" Answer the question using a single word or phrase."
    general="Write a general description of the image. Answer the question using a single word or phrase."
    q,g,f=raw(prompt,1),raw(general,1),raw(prompt,2)
    work={}
    for method in manifest["config"]["methods"]:
        name,kind=method["name"],method["kind"]
        attention=np.load(run/str(i)/("attention.npy" if kind=="baseline" else name+"_attention.npy"),mmap_mode="r",allow_pickle=False)
        assert attention.ndim==2
        n=attention.size
        final=row["predictions"][name]["final_visual_tokens"]
        qlen,glen,flen=len(q)+n-1,len(g)+n-1,len(f)+final-2
        prefix=q.index(model.vision_end_token_id)+n
        pairs=qlen**2+glen**2+flen**2 if kind=="baseline" else qlen**2+(glen-prefix)*glen+(flen-prefix)*flen
        work[name]={"prefill_dense_qk_pairs_per_layer":pairs,"question_length":qlen,"general_length":glen,"final_length":flen,"reused_prefix_length":0 if kind=="baseline" else prefix}
    records.append({"sample_id":row["sample_id"],"methods":work})
report={"samples":len(rows),"scope":"dense LLM prefill Q*K pairs per layer; excludes vision/MLP/projections/decode; not total FLOPs",
    "template_expansion_verified_against_actual_processor_ids":True,
    "mean_pairs":{m["name"]:statistics.mean(r["methods"][m["name"]]["prefill_dense_qk_pairs_per_layer"] for r in records) for m in manifest["config"]["methods"]},"records":records}
Path(args.output).write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!="records"},indent=2))
