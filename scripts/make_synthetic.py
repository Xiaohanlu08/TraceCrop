"""Create fresh synthetic scenes and physically separate questions/answers."""
import json
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parents[1]/"data"/"synthetic"
root.mkdir(parents=True,exist_ok=False)
rng=random.Random(20261215)
font=ImageFont.truetype("DejaVuSans.ttf",24)
questions=[]
labels=[]
for i in range(3):
    number=str(rng.randrange(10000,99999))
    image=Image.new("RGB",(1400,1000),"white")
    draw=ImageDraw.Draw(image)
    x,y=rng.randrange(100,1100),rng.randrange(100,800)
    draw.rectangle((x-12,y-10,x+110,y+42),outline="red",width=3)
    draw.text((x,y),number,font=font,fill="black")
    path=root/(str(i)+".png")
    image.save(path)
    questions.append({"sample_id":"synthetic-"+str(i),"image_path":str(path),"question":"What five-digit number is inside the red rectangle?"})
    labels.append({"sample_id":"synthetic-"+str(i),"labels":[number]})
for name,rows in [("questions.jsonl",questions),("ground_truth.jsonl",labels)]:
    (root/name).write_text("".join(json.dumps(row)+"\n" for row in rows))
print(root)
