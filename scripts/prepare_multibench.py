"""Freeze cross-domain evaluation inputs and keep labels in separate files."""
import base64
import collections
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import pyarrow.parquet as pq
from PIL import Image

root=Path(__file__).resolve().parents[1]/"data/multibench_v1"
cache=root/"cache"
seed=20261221
instruction=" Answer the question using a single word or phrase."

def choose(rows,n,key=None):
    if key is None:
        indices=list(range(len(rows)))
        random.Random(seed).shuffle(indices)
        return sorted(indices[:n])
    groups=collections.defaultdict(list)
    for i,row in enumerate(rows):
        groups[str(row[key])].append(i)
    allocation={k:int(n*len(v)/len(rows)) for k,v in groups.items()}
    remainder=sorted(groups,key=lambda k:(-(n*len(groups[k])/len(rows)-allocation[k]),k))
    for k in remainder[:n-sum(allocation.values())]:
        allocation[k]+=1
    indices=[]
    for k,values in sorted(groups.items()):
        random.Random(str(seed)+k).shuffle(values)
        indices.extend(values[:allocation[k]])
    assert len(indices)==n
    return sorted(indices)

def write(name,rows,selected):
    output=root/name
    output.mkdir(exist_ok=False)
    images=output/"images"
    images.mkdir()
    questions=[]
    labels=[]
    provenance=[]
    for index in selected:
        row=rows[index]
        if name=="vstar":
            original=cache/name/row["image"]
            binary=original.read_bytes()
            question=row["text"]
            target=row["label"].strip().upper()
            assert target in "ABCD" and len(target)==1
            annotation={"answer":target,"choices":["A","B","C","D"],"category":row["category"],"metric":"choice_letter"}
            identifier=row["question_id"]
        elif name=="hrbench4k":
            binary=base64.b64decode(row["image"],validate=True)
            choices={c:str(row[c]) for c in "ABCD"}
            question=row["question"].strip()+"\n"+"\n".join(c+". "+v for c,v in choices.items())+"\nAnswer with only the option letter."
            target=row["answer"].strip().upper()
            assert target in choices
            annotation={"answer":target,"choices":list(choices),"choice_text":choices,"category":row["category"],
                "cycle_category":str(row["cycle_category"]),"metric":"choice_letter","source_index":row["index"],
                "unit_id":hashlib.sha256((hashlib.sha256(binary).hexdigest()+row["question"]).encode()).hexdigest()}
            identifier=str(index)
        else:
            assert isinstance(row["image"],dict) and row["image"]["bytes"]
            binary=row["image"]["bytes"]
            question=row["question"]+instruction
            if name=="docvqa":
                assert row["data_split"] in ["val","validation"]
                annotation={"answers":row["answers"],"metric":"anls_lmms","doc_id":row["docId"]}
                assert annotation["answers"] and all(isinstance(a,str) for a in annotation["answers"])
                identifier=str(row["questionId"])
            else:
                annotation={"answers":[row["answer"]],"metric":"chartqa_relaxed","category":row["type"]}
                identifier=str(index)
        digest=hashlib.sha256(binary).hexdigest()
        with Image.open(BytesIO(binary)) as image:
            width,height=image.size
            extension={"JPEG":"jpg","PNG":"png","WEBP":"webp","TIFF":"tiff"}.get(image.format,"img")
            image.verify()
        path=images/(digest+"."+extension)
        if not path.exists():
            path.write_bytes(binary)
        sid=name+":"+identifier
        questions.append({"sample_id":sid,"image_path":str(path),"question":question})
        labels.append({"sample_id":sid,"image_sha256":digest,**annotation})
        provenance.append({"sample_id":sid,"source_row":index,"image_sha256":digest,"image_bytes":len(binary),"width":width,"height":height})
    assert all(set(q)=={"sample_id","image_path","question"} for q in questions)
    assert len(questions)==len({q["sample_id"] for q in questions})
    for name_file,values in [("questions.jsonl",questions),("ground_truth.jsonl",labels)]:
        (output/name_file).write_text("".join(json.dumps(r)+"\n" for r in values))
    selection={"dataset":name,"seed":seed,"selected_questions":len(questions),"source_questions":len(rows),
        "selected_unique_images":len({r["image_sha256"] for r in provenance}),"source_row_indices":selected,
        "question_ids":[q["sample_id"] for q in questions],"sampling":"full source split" if len(rows)==len(selected) else "fixed uniform question sample; ChartQA stratified by human/augmented type",
        "heldout_cross_domain_screening":True,"no_method_or_prompt_selection_on_this_set":True,
        "source":json.loads((cache/name/"provenance.json").read_text()),
        "questions_sha256":hashlib.sha256((output/"questions.jsonl").read_bytes()).hexdigest()}
    (output/"selection.json").write_text(json.dumps(selection,indent=2))
    (output/"image_provenance.json").write_text(json.dumps(provenance,indent=2))
    (output/"ready.json").write_text(json.dumps({"status":"ready","samples":len(rows),"selected":len(selected)}))
    print(json.dumps({"dataset":name,"stage":"frozen","questions":len(questions),"images":selection["selected_unique_images"]}),flush=True)

for name in ["chartqa","docvqa","vstar","hrbench4k"]:
    assert (cache/name/"provenance.json").is_file(),"Wait until source download finishes"
    if name=="vstar":
        rows=[json.loads(line) for line in (cache/name/"test_questions.jsonl").read_text().splitlines()]
    else:
        rows=[]
        for path in sorted((cache/name).glob("*.parquet")):
            rows.extend(pq.read_table(path).to_pylist())
    expected={"docvqa":5349,"chartqa":2500,"vstar":191,"hrbench4k":800}[name]
    assert len(rows)==expected,(name,len(rows),expected)
    selected=list(range(len(rows))) if name in ["vstar","hrbench4k"] else choose(rows,200,"type" if name=="chartqa" else None)
    write(name,rows,selected)
