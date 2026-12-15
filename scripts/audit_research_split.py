"""Check image content isolation without reading answer files."""
import hashlib
import json
from pathlib import Path
import sys

root=Path(sys.argv[1])
hashes={}
details={}
for split in ["dev","holdout","reserve"]:
    rows=[json.loads(line) for line in (root/split/"questions.jsonl").read_text().splitlines()]
    seen={}
    for row in rows:
        path=Path(row["image_path"])
        if str(path) not in hashes:
            hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        seen[row["sample_id"]]=hashes[str(path)]
    details[split]={"questions":len(rows),"unique_image_contents":len(set(seen.values())),"sample_image_hashes":seen}
for a,b in [("dev","holdout"),("dev","reserve"),("holdout","reserve")]:
    assert not set(details[a]["sample_image_hashes"].values()) & set(details[b]["sample_image_hashes"].values()),(a,b)
result={"status":"passed","cross_split_content_overlap":0,"splits":details}
(root/"split_integrity.json").write_text(json.dumps(result,indent=2))
print(json.dumps({"status":"passed","cross_split_content_overlap":0}))
