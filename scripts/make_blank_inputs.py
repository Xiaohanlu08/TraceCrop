"""Produce a blank-image ablation using inference-only records."""
import json
import sys
from pathlib import Path
from PIL import Image

source=Path(sys.argv[1])
output=Path(sys.argv[2])
output.mkdir(parents=True,exist_ok=False)
rows=[]
for i,line in enumerate(source.read_text().splitlines()):
    row=json.loads(line)
    assert set(row)=={"sample_id","image_path","question"}
    with Image.open(row["image_path"]) as image:
        size=image.size
    path=output/(str(i)+".png")
    Image.new("RGB",size,"black").save(path)
    rows.append({**row,"image_path":str(path)})
(output/"questions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
