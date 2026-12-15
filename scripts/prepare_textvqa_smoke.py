"""Fixed first-20 adapted TextVQA smoke inputs, never an official benchmark."""
import hashlib
import json
import sys
from pathlib import Path

source=Path(sys.argv[1])
images=Path(sys.argv[2])
output=Path(sys.argv[3])
output.mkdir(parents=True,exist_ok=False)
records=json.loads(source.read_text())
questions=[]
labels=[]
suffix=" Please provide the bounding box coordinate of the region that can help you answer the question better."
for i,row in enumerate(records[:20]):
    image=images/row["image"]
    assert image.is_file(),image
    question=row["question"]
    if question.endswith(suffix):
        question=question[:-len(suffix)]
    sid="textvqa-adapted-val-"+str(i)
    questions.append({"sample_id":sid,"image_path":str(image),"question":question})
    labels.append({"sample_id":sid,"labels":[row["answer"]]})
for name,rows in [("questions.jsonl",questions),("ground_truth.jsonl",labels)]:
    (output/name).write_text("".join(json.dumps(row)+"\n" for row in rows))
(output/"provenance.json").write_text(json.dumps({
    "source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
    "selection":"first 20 records in existing adapted validation file; no outcome filtering",
    "limitation":"VisReason-adapted TextVQA subset, single target; not official TextVQA accuracy",
    "question_transform":"remove exact localization-instruction suffix",
    "count":len(questions)},indent=2))
