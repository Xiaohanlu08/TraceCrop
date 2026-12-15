"""Freeze 100 official validation questions using available original-image IDs."""
import hashlib
import json
from pathlib import Path
import random
import sys
from PIL import Image

source=Path(sys.argv[1])
images=Path(sys.argv[2])
output=Path(sys.argv[3])
output.mkdir(parents=True,exist_ok=False)
records=json.loads(source.read_text())["data"]
eligible=[]
for row in records:
    image=images/(row["image_id"]+".jpg")
    if not image.is_file():
        continue
    with Image.open(image) as im:
        assert im.size==(row["image_width"],row["image_height"]),(image,im.size)
    assert len(row["answers"])==10
    eligible.append(row)
assert len(eligible)>=100,len(eligible)
selected=sorted(random.Random(20261215).sample(eligible,100),key=lambda r:r["question_id"])
questions=[]
labels=[]
manifest=[]
for row in selected:
    image=images/(row["image_id"]+".jpg")
    sid=str(row["question_id"])
    questions.append({"sample_id":sid,"image_path":str(image),"question":row["question"]})
    labels.append({"sample_id":sid,"labels":row["answers"]})
    manifest.append({"sample_id":sid,"image_id":row["image_id"],
        "image_sha256":hashlib.sha256(image.read_bytes()).hexdigest()})
for name,rows in [("questions.jsonl",questions),("ground_truth.jsonl",labels)]:
    (output/name).write_text("".join(json.dumps(row)+"\n" for row in rows))
(output/"selection.json").write_text(json.dumps({
    "source":"https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json",
    "annotations_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
    "total_validation":len(records),"eligible_cached_images":len(eligible),"selected":100,
    "seed":20261215,"selection":"uniform sample among official val questions with cached images; no use of answers or predictions",
    "limitation":"image availability limits population; cached image IDs and sizes verified, but original archive byte identity not independently verified",
    "samples":manifest},indent=2))
print(json.dumps({"eligible":len(eligible),"selected":len(selected)}))
