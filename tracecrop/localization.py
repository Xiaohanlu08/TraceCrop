"""Find complementary fixed-area bands from a map, without labels."""
import numpy as np
from .attention import match_box_geometry


def iou(a,b):
    area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return area/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area)


def complementary_bands(attention,image_size,reference,grid):
    gh,gw=map(int,grid)
    parts=[gh//2,gh-gh//2]
    if min(parts)<1 or min(parts)*gw<4:
        return [reference],[(gw*28,gh*28)]
    width=reference[2]-reference[0]
    total_height=reference[3]-reference[1]
    h,w=attention.shape
    boxes=[]
    for part in parts:
        height=max(1,int(round(total_height*part/gh)))
        bw=max(1,min(w,int(round(width/image_size[0]*w))))
        bh=max(1,min(h,int(round(height/image_size[1]*h))))
        best=None
        for y in range(h-bh+1):
            for x in range(w-bw+1):
                cx=(x+bw/2)*image_size[0]/w
                cy=(y+bh/2)*image_size[1]/h
                box=match_box_geometry((cx,cy,cx,cy),(0,0,width,height),image_size)
                if boxes and max(iou(box,previous) for previous in boxes)>0.3:
                    continue
                score=float(attention[y:y+bh,x:x+bw].sum())
                if best is None or score>best[0]:
                    best=(score,box)
        if best is None:
            return [reference],[(gw*28,gh*28)]
        boxes.append(best[1])
    return boxes,[(gw*28,part*28) for part in parts]
