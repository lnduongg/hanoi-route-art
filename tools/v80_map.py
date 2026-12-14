"""Clean full-screen Hanoi map; all bright strokes come from real road IDs."""
import cv2
import numpy as np
from PIL import Image,ImageDraw
from v62_cartography import font,clock
from v71_features_routing import pixels

W,H=1280,720
DRAW_W=880.

def project(xy,camera):
    return np.rint((pixels(xy,camera)-[239.5,179.5])*DRAW_W/480.+[W/2,H/2]).astype(np.int32)

class FinalMap:
    def __init__(self,roads,pois=(),stroke=3,boundaries=None):
        self.roads=roads; self.pois=list(pois); self.stroke=stroke; self.cached=None
        from v802_districts import DistrictContext
        self.district_context=DistrictContext(boundaries) if boundaries else None
        self.location=None

    def background(self,camera):
        camera=tuple(camera)
        if self.cached is not None and self.cached[0]==camera:
            return self.cached[1:]
        xy=project(self.roads.xy,camera)
        bg=np.full((H,W,3),(24,21,19),np.uint8)
        for a in range(0,len(self.roads.edges),50000):
            seg=xy[self.roads.edges[a:a+50000]]
            keep=(seg[:,:,0].max(1)>=0)&(seg[:,:,0].min(1)<W)&(seg[:,:,1].max(1)>=0)&(seg[:,:,1].min(1)<H)
            cv2.polylines(bg,seg[keep],False,(43,37,34),1,cv2.LINE_AA)
        if self.district_context:
            self.district_context.boundaries(bg,camera,project)
            self.location=self.district_context.describe(camera,W,H,DRAW_W)
        img=Image.fromarray(cv2.cvtColor(bg,cv2.COLOR_BGR2RGB))
        d=ImageDraw.Draw(img)
        occupied=[(0,H-72,205,H),(W-265,H-48,W,H)]
        if self.district_context:occupied.append((W-194,8,W-8,232))
        used=set(); labels=pois=0
        def place(name,center,size,fill,bold=False):
            f=font(size,bold); box=d.textbbox((0,0),name,font=f,stroke_width=1)
            w,h=box[2]-box[0],box[3]-box[1]
            x,y=map(int,center);x-=w//2;y-=h//2
            r=(x-5,y-4,x+w+5,y+h+4)
            if r[0]<8 or r[1]<8 or r[2]>W-8 or r[3]>H-8:return False
            if any(r[0]<b[2] and r[2]>b[0] and r[1]<b[3] and r[3]>b[1] for b in occupied):return False
            d.text((x-box[0],y-box[1]),name,font=f,fill=fill,stroke_width=1,stroke_fill="#171513")
            occupied.append(r);used.add(name);return True
        if self.location:
            # Place district names first; minor road labels cannot obscure them.
            for name,_,point in self.location["labels"]:
                place(name,project(point,camera),17,"#bcc9d4",True)
        for name,point in self.pois:
            if pois>=10:break
            if name not in used and place(name,project(point,camera),14,"#81968d",True):pois+=1
        # Real names from GraphML; prioritize major visible roads.
        for length,name,a,b,mid in self.roads.names:
            if labels>=20:break
            if name in used or length*DRAW_W/camera[2]<16:continue
            if place(name,project(mid,camera),13,"#777f86"):labels+=1
        if self.district_context:
            img.paste(self.district_context.locator(self.location),(W-194,8))
            d.text((W-245,H-56),"Boundaries: OCHA ROAP / Viet Nam (2020)",font=font(9),fill="#90a0ac")
        # True map scale bar; source rectangle and entire map use the same transform.
        mpp=camera[2]/DRAW_W
        meters=min((100,200,500,1000,2000,5000),key=lambda m:abs(m/mpp-85))
        width=int(round(meters/mpp))
        d.rounded_rectangle((12,H-48,max(130,30+width),H-10),radius=5,fill="#171b20")
        d.line((20,H-18,20+width,H-18),fill="#c6d3dc",width=2)
        d.text((20,H-42),f"{meters/1000:g} km" if meters>=1000 else f"{meters} m",font=font(12),fill="#c6d3dc")
        d.rounded_rectangle((W-255,H-44,W-12,H-10),radius=5,fill="#171b20")
        d.text((W-245,H-39),"Map: OpenStreetMap contributors",font=font(12),fill="#b6c2ca")
        d.text((W-245,H-23),"openstreetmap.org/copyright",font=font(11),fill="#8f9da6")
        out=cv2.cvtColor(np.asarray(img),cv2.COLOR_RGB2BGR)
        self.cached=(camera,out,labels,pois)
        return out,labels,pois

    def render(self,camera,result,sec,total):
        bg,labels,pois=self.background(camera); bg=bg.copy()
        paths=result["paths"]
        if len(paths):
            seg=project(paths,camera)
            # Draw exact world subedges, never infer lines across gaps.
            for a in range(0,len(seg),50000):
                cv2.polylines(bg,seg[a:a+50000],False,(235,209,150),self.stroke,cv2.LINE_AA)
        # No title badge. Keep timestamp beside the scale at bottom left.
        cv2.putText(bg,clock(sec),(18,H-57),cv2.FONT_HERSHEY_SIMPLEX,.45,(160,170,178),1,cv2.LINE_AA)
        return bg,labels,pois
