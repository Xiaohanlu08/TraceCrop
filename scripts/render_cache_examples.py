"""Render a development diagnostic, including selected wins and losses."""
import json
from pathlib import Path
import sys
import textwrap
from PIL import Image,ImageDraw,ImageFont,ImageOps

folder=Path(sys.argv[1])
rows=json.loads((folder/"examples.json").read_text())
font_path="C:/Windows/Fonts/arial.ttf"
font=ImageFont.truetype(font_path,20)
small=ImageFont.truetype(font_path,17)
title=ImageFont.truetype(font_path,28)
canvas=Image.new("RGB",(1500,140+len(rows)*310),"#f5f6f8")
draw=ImageDraw.Draw(canvas)
draw.text((25,15),"TraceCrop V4: development diagnostics",font=title,fill="#17212c")
draw.text((25,55),"Two largest losses + two largest wins (selected after development scoring). Not independent test evidence.",font=font,fill="#394859")
for col,label in [(25,"Full image: orange=ViCrop; blue=cache-fixed"),(530,"Original ViCrop crop"),(1010,"Cache-fixed crop")]:
    draw.text((col,95),label,font=small,fill="#394859")
for index,row in enumerate(rows):
    y=140+index*310
    sid=row["sample_id"]
    delta=row["scores"]["cache_fixed"]-row["scores"]["vicrop"]
    draw.text((25,y),f'{sid} | delta={delta:+.2f} | '+row["question"],font=font,fill="#17212c")
    image=Image.open(folder/sid/"original.jpg").convert("RGB")
    shown=ImageOps.contain(image,(460,210))
    xy=(25,y+35)
    canvas.paste(shown,xy)
    sx,sy=shown.width/image.width,shown.height/image.height
    for name,color in [("vicrop","#ff9600"),("cache_fixed","#008bff")]:
        a,b,c,d=row["predictions"][name]["bbox"]
        draw.rectangle((xy[0]+a*sx,xy[1]+b*sy,xy[0]+c*sx,xy[1]+d*sy),outline=color,width=3)
    for x,name in [(530,"vicrop"),(1010,"cache_fixed")]:
        crop=Image.open(folder/sid/(name+"_crop.png")).convert("RGB")
        canvas.paste(ImageOps.contain(crop,(430,200)),(x,y+35))
        answer=row["predictions"][name]["answer"]
        for line,text in enumerate(textwrap.wrap(f'Answer: {answer}',43)[:2]):
            draw.text((x,y+240+line*20),text,font=small,fill="#17212c")
        draw.text((x,y+282),f'MMF score: {row["scores"][name]:.2f}',font=small,fill="#394859")
canvas.save(folder/"development_diagnostics.png")
print(str(folder/"development_diagnostics.png"))
