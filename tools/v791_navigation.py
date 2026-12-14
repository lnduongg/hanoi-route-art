"""Street-level navigation preview. Labels come from the graph or optional POI CSV."""
import csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from pyproj import Transformer
from v62_cartography import font,clock
from v71_features_routing import pixels

MAP_W,MAP_H=960,720
DRAW_W=840.

def project(xy,camera):
    return np.rint((pixels(xy,camera)-[239.5,179.5])*DRAW_W/480.+[MAP_W/2,MAP_H/2]).astype(np.int32)

def read_pois(path):
    if path is None: return []
    tr=Transformer.from_crs("EPSG:4326","EPSG:32648",always_xy=True)
    out=[]
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            name=row["name"].strip()
            lat,lon=float(row["lat"]),float(row["lon"])
            if not name or not (-90<=lat<=90 and -180<=lon<=180):
                raise ValueError("Invalid POI record")
            out.append((name,np.asarray(tr.transform(lon,lat))))
    return out

def read_graph_pois(path):
    """Only actual named tagged nodes already present in the source GraphML."""
    from v63_global import graph_records
    crs="EPSG:4326"; raw=[]
    tags=("amenity","leisure","tourism","historic","shop","railway","public_transport","natural")
    for kind,_,data in graph_records(path):
        if kind=="data": crs=data.get("crs",crs)
        if kind!="node": continue
        name=(data.get("name") or "").strip()
        if not name or name.startswith("[") or len(name)>120: continue
        if not any(data.get(k) not in (None,"","no") for k in tags): continue
        if "x" in data and "y" in data:
            raw.append((name,float(data["x"]),float(data["y"])))
    tr=Transformer.from_crs(crs,"EPSG:32648",always_xy=True)
    out=[]
    for name,x,y in raw:
        xy=np.asarray(tr.transform(x,y))
        if np.isfinite(xy).all(): out.append((name,xy))
    return out

def named_candidates(roads,camera):
    out=[]
    for length,name,a,b,mid in roads.names:
        if length*DRAW_W/camera[2]<26: continue
        p0,p1,center=project([a,b,mid],camera)
        x,y=map(int,center)
        if not (15<=x<MAP_W-15 and 15<=y<MAP_H-30): continue
        # Prefer the named graph segment, not an invented point.
        out.append((name,(x,y),float(length)))
    out.sort(key=lambda z:-z[2])
    return out

def readable_name_count(roads,camera):
    return len(set(name for name,_,_ in named_candidates(roads,camera)))

class StreetMap:
    def __init__(self,roads,pois=(),poi_source=None):
        self.roads=roads; self.pois=list(pois); self.poi_source=poi_source
        self.cached=None

    def background(self,camera):
        if self.cached is not None and self.cached[0]==camera:
            return self.cached[1:]
        xy=project(self.roads.xy,camera); bg=np.full((MAP_H,MAP_W,3),(235,237,239),np.uint8)
        for i in range(0,len(self.roads.edges),100000):
            seg=xy[self.roads.edges[i:i+100000]]
            visible=(seg[:,:,0].max(1)>=0)&(seg[:,:,0].min(1)<MAP_W)&(seg[:,:,1].max(1)>=0)&(seg[:,:,1].min(1)<MAP_H)
            cv2.polylines(bg,seg[visible],False,(191,197,202),2,cv2.LINE_AA)
        img=Image.fromarray(cv2.cvtColor(bg,cv2.COLOR_BGR2RGB)); draw=ImageDraw.Draw(img)
        occupied=[]; used=set(); labels=poi_count=0
        def place(name,center,size,color,poi=False):
            nonlocal labels,poi_count
            f=font(size,poi); box=draw.textbbox((0,0),name,font=f,stroke_width=1)
            w,h=box[2]-box[0],box[3]-box[1]
            x,y=map(int,center); x-=w//2; y-=h//2
            rect=(x-4,y-3,x+w+4,y+h+3)
            if rect[0]<5 or rect[1]<5 or rect[2]>MAP_W-5 or rect[3]>MAP_H-36:
                return False
            if any(rect[0]<r[2] and rect[2]>r[0] and rect[1]<r[3] and rect[3]>r[1] for r in occupied):
                return False
            if poi: draw.ellipse((center[0]-3,center[1]+h//2+4,center[0]+3,center[1]+h//2+10),fill=color)
            draw.text((x-box[0],y-box[1]),name,font=f,fill=color,stroke_width=1,stroke_fill="#ffffff")
            occupied.append(rect)
            if poi: poi_count+=1
            else: labels+=1
            return True
        # POIs are optional verified input coordinates, never inferred names.
        for name,xy0 in self.pois:
            if poi_count>=14: break
            if name not in used and place(name,project(xy0,camera),13,"#34664a",True): used.add(name)
        for name,center,_ in named_candidates(self.roads,camera):
            if labels>=42: break
            if name not in used and place(name,center,13,"#46515a"): used.add(name)
        bg=cv2.cvtColor(np.asarray(img),cv2.COLOR_RGB2BGR)
        self.cached=(camera,bg,labels,poi_count)
        return bg,labels,poi_count

    def render(self,camera,result,sec,total):
        bg,labels,poi_count=self.background(camera); bg=bg.copy()
        paths=result["paths"]
        # Route casing + navigation blue, both follow exactly the real geometry.
        for p in paths: cv2.polylines(bg,[project(p,camera)],False,(250,250,250),6,cv2.LINE_AA)
        for p in paths: cv2.polylines(bg,[project(p,camera)],False,(230,105,35),3,cv2.LINE_AA)
        # Only mark the longest route to keep the map readable.
        if paths:
            main=max(paths,key=lambda p:float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()))
            a,b=project(main[[0,-1]],camera)
            for pt,color in ((a,(69,158,66)),(b,(55,70,210))):
                cv2.circle(bg,tuple(pt),7,(255,255,255),-1,cv2.LINE_AA)
                cv2.circle(bg,tuple(pt),5,color,-1,cv2.LINE_AA)
        frame=Image.new("RGB",(1280,720),"#f8fafb")
        frame.paste(Image.fromarray(cv2.cvtColor(bg,cv2.COLOR_BGR2RGB)),(0,0))
        d=ImageDraw.Draw(frame)
        def text(x,y,s,size=14,bold=False,color="#25313a"):
            d.text((x,y),str(s),font=font(size,bold),fill=color)
        d.line((960,0,960,720),fill="#c7cfd5",width=1)
        text(980,24,"Hanoi Route Art",22,True)
        text(980,55,"Bad Apple!! / V7.9.1",15)
        text(980,100,"Street-level view",16,True)
        text(980,130,f"Width: {camera[2]*MAP_W/DRAW_W/1000:.2f} km")
        text(980,155,f"Map bearing: {camera[3]:g} deg")
        text(980,200,"Verified directed routes",15,True)
        text(980,228,result["route_count"],32,True,"#2369d9")
        text(980,285,f"Traced length: {result['length_m']/1000:.2f} km")
        text(980,313,f"Road names shown: {labels}")
        text(980,338,f"POIs shown: {poi_count}")
        text(980,380,"Green: route start",13,False,"#34664a")
        text(980,405,"Red: route end",13,False,"#b83c36")
        text(980,448,"Separate routes allowed",13)
        text(980,472,"No artificial connectors",13)
        if self.poi_source: text(980,511,"POIs: "+self.poi_source[:25],12)
        text(980,646,"Map: OpenStreetMap contributors",12)
        text(980,670,"openstreetmap.org/copyright",12)
        # Actual map scale bar.
        meters_per_pixel=camera[2]/DRAW_W
        bar_m=min((100,200,500,1000,2000),key=lambda m:abs(m/meters_per_pixel-100))
        width=int(round(bar_m/meters_per_pixel))
        d.rectangle((15,675,20+width,707),fill="#ffffff")
        d.line((20,696,20+width,696),fill="#25313a",width=3)
        text(20,676,f"{bar_m} m",12)
        text(795,685,clock(sec)+" / "+clock(total),12,True)
        return cv2.cvtColor(np.asarray(frame),cv2.COLOR_RGB2BGR),labels,poi_count
