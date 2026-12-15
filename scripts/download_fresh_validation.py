"""Freeze unseen official TextVQA image groups; fetch only their ZIP members.

HTTP Range + ZipFile CRC validation avoids downloading the full 7 GB archive.
Existing inspected/cached image IDs are excluded before choosing any samples.
"""
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import zipfile
import requests
import argparse
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from PIL import Image

parser=argparse.ArgumentParser()
parser.add_argument("cached_images",type=Path)
parser.add_argument("--output-name",default="fresh_validation500")
parser.add_argument("--seed",type=int,default=20261217)
parser.add_argument("--min-questions",type=int,default=500)
parser.add_argument("--exclude-selection",type=Path,action="append",default=[])
args=parser.parse_args()
assert args.min_questions>0
assert Path(args.output_name).name==args.output_name
root=Path(__file__).resolve().parents[1]
output=root/"data"/args.output_name
output.mkdir(parents=True,exist_ok=False)
images=output/"images"
images.mkdir()
annotation=root/"data/textvqa_official/val.json"
cached=args.cached_images
groups={}
excluded=set()
for selection_path in args.exclude_selection:
    excluded.update(json.loads(selection_path.read_text())["image_ids"])
for row in json.loads(annotation.read_text())["data"]:
    if row["image_id"] in excluded or (cached/(row["image_id"]+".jpg")).is_file():
        excluded.add(row["image_id"])
        continue
    assert row["image_id"].isalnum()
    groups.setdefault(row["image_id"],[]).append(row)
keys=sorted(groups)
random.Random(args.seed).shuffle(keys)
selected=[]
selected_images=[]
for key in keys:
    selected.extend(groups[key])
    selected_images.append(key)
    if len(selected)>=args.min_questions:
        break
assert len(selected)>=args.min_questions
selected.sort(key=lambda row:row["question_id"])
url="https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip"
selection={"phase":"fresh-independent-validation","seed":args.seed,
    "selected_questions":len(selected),"selected_images":len(selected_images),"excluded_cached_images":len(excluded),
    "selection":f"shuffle unseen official-val image groups; include all questions in each selected group until >={args.min_questions}",
    "annotation_sha256":hashlib.sha256(annotation.read_bytes()).hexdigest(),"image_archive_url":url,
    "question_ids":[str(row["question_id"]) for row in selected],"image_ids":selected_images,
    "additional_exclusion_sha256":[hashlib.sha256(p.read_bytes()).hexdigest() for p in args.exclude_selection],
    "inference_policy":"freeze candidate before inference; no tuning on this set"}
(output/"selection.json").write_text(json.dumps(selection,indent=2))
print(json.dumps({"stage":"selection_frozen","questions":len(selected),"images":len(selected_images)}),flush=True)

class RangeReader(io.RawIOBase):
    def __init__(self,url):
        self.session=requests.Session()
        self.session.headers["Accept-Encoding"]="identity"
        self.session.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=0.5,status_forcelist=[429,500,502,503,504])))
        response=self.session.head(url,timeout=(8,30))
        response.raise_for_status()
        self.size=int(response.headers["Content-Length"])
        self.metadata={key:response.headers.get(key) for key in ["ETag","Last-Modified","x-amz-version-id","Content-Length"]}
        self.url=url
        self.position=0
        self.cache_start=0
        self.cache=b""
        self.downloaded=0
        self.requests=0
    def seekable(self):
        return True
    def readable(self):
        return True
    def tell(self):
        return self.position
    def seek(self,offset,whence=0):
        position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        if not 0<=position<=self.size:
            raise ValueError("ZIP seek outside archive")
        self.position=position
        return position
    def read(self,n=-1):
        n=self.size-self.position if n<0 else min(n,self.size-self.position)
        if n==0:
            return b""
        if n>64*1024*1024:
            raise ValueError("Unexpected bulk read; refusing full archive download")
        if not self.cache_start<=self.position or self.position+n>self.cache_start+len(self.cache):
            end=min(self.size,self.position+max(n,256*1024))-1
            response=self.session.get(self.url,headers={"Range":f"bytes={self.position}-{end}"},timeout=(8,60),stream=True)
            if response.status_code!=206:
                response.close()
                raise RuntimeError("Archive server did not honor byte Range")
            self.cache_start=self.position
            self.cache=response.content
            response.close()
            assert len(self.cache)==end-self.position+1
            self.downloaded+=len(self.cache)
            self.requests+=1
        start=self.position-self.cache_start
        value=self.cache[start:start+n]
        self.position+=len(value)
        return value

reader=RangeReader(url)
with zipfile.ZipFile(reader) as archive:
    members={Path(info.filename).stem:info for info in archive.infolist() if info.filename.lower().endswith(".jpg")}
    assert set(selected_images)<=set(members),"Chosen image absent in official ZIP"
    provenance=[]
    for i,key in enumerate(selected_images):
        info=members[key]
        assert info.file_size<32*1024*1024
        content=archive.read(info)  # built-in CRC check, with no path extraction
        path=images/(key+".jpg")
        path.write_bytes(content)
        with Image.open(path) as image:
            row=groups[key][0]
            assert image.size==(row["image_width"],row["image_height"])
        provenance.append({"image_id":key,"archive_member":info.filename,"zip_crc32":info.CRC,
            "image_sha256":hashlib.sha256(content).hexdigest(),"bytes":len(content)})
        if (i+1)%20==0 or i+1==len(selected_images):
            print(json.dumps({"downloaded_images":i+1,"total":len(selected_images),"range_bytes":reader.downloaded}),flush=True)
questions=[{"sample_id":str(row["question_id"]),"image_path":str(images/(row["image_id"]+".jpg")),"question":row["question"]} for row in selected]
labels=[{"sample_id":str(row["question_id"]),"labels":row["answers"]} for row in selected]
for name,rows in [("questions.jsonl",questions),("ground_truth.jsonl",labels)]:
    (output/name).write_text("".join(json.dumps(row)+"\n" for row in rows))
(output/"image_provenance.json").write_text(json.dumps({"archive_metadata":reader.metadata,
    "downloaded_range_bytes":reader.downloaded,"http_range_requests":reader.requests,"images":provenance},indent=2))
print(json.dumps({"stage":"completed","questions":len(questions),"images":len(selected_images)}),flush=True)
