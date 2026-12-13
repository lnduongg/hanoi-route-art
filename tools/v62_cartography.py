"""Cached cartography for the adaptive preview; original road geometry only."""
from functools import lru_cache
from pathlib import Path
import math

import cv2
import networkx as nx
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib.font_manager import findfont, FontProperties
from pyproj import Transformer
from shapely import wkt
from v6_shape_lab import Roads

W,H=960,720
PAPER='#171b20'; INK='#e2e7eb'; MUTED='#9ba6ad'; ACCENT='#80baf1'; RULE='#353d45'


@lru_cache(maxsize=24)
def font(size,bold=False):
    return ImageFont.truetype(findfont(FontProperties(family='DejaVu Sans',weight='bold' if bold else 'normal')),size)


def polygon_parts(g):
    if g.geom_type=='Polygon': yield g
    elif hasattr(g,'geoms'):
        for p in g.geoms: yield from polygon_parts(p)


def clock(sec):
    s=max(0,int(sec)); return f'{s//60:02d}:{s%60:02d}'


class Cartography:
    def __init__(self,specs,regions,boundaries=None,context=None):
        self.specs=specs; self.regions=list(regions); self.districts=[]; self.labels={}; self.last=None; self.locators={}
        if context and all(Path(p).resolve()!=context.resolve() for _,p in specs):
            self.regions.append(('Context',Roads(context)))
        if boundaries:
            import geopandas as gpd
            df=gpd.read_file(boundaries).to_crs('EPSG:32648')
            self.districts=[(str(r.name_vi),r.geometry) for r in df.itertuples()]
    def named(self,r):
        if r in self.labels: return self.labels[r]
        g=nx.read_graphml(self.specs[r][1],force_multigraph=True)
        tr=Transformer.from_crs(g.graph.get('crs','EPSG:4326'),'EPSG:32648',always_xy=True)
        out=[]; seen=set()
        for u,v,data in g.edges(data=True):
            name=data.get('name'); highway=str(data.get('highway',''))
            if not name or name.startswith('[') or not any(k in highway for k in ('primary','secondary','tertiary','residential','trunk','unclassified')): continue
            key=(min(u,v),max(u,v),name)
            if key in seen: continue
            seen.add(key)
            if 'geometry' in data: p=np.asarray(wkt.loads(data['geometry']).coords)
            else: p=np.array([[float(g.nodes[n]['x']),float(g.nodes[n]['y'])] for n in (u,v)])
            p=np.column_stack(tr.transform(p[:,0],p[:,1])); length=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
            if length>100: out.append((length,name,p[0],p[-1],p[len(p)//2] if len(p)>2 else p.mean(0)))
        self.labels[r]=sorted(out,key=lambda x:-x[0]); return self.labels[r]
    def background(self,r,c):
        if self.last and self.last[0]==(r,c): return self.last[1:]
        x,y,scale,angle=c; a=np.deg2rad(angle); rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        def pix(p): return np.rint((np.asarray(p)-[x,y])@rot/scale*[840,-840]+[W/2,H/2]).astype('int32')
        bg=np.full((H,W,3),(26,23,20),np.uint8)
        radius=scale*math.hypot(W,H)/1680
        for _,roads in self.regions:
            if np.any(roads.lo>[x+radius,y+radius]) or np.any(roads.hi<[x-radius,y-radius]): continue
            seg=pix(roads.xy)[roads.edges]
            visible=(seg[:,:,0].max(1)>=0)&(seg[:,:,0].min(1)<W)&(seg[:,:,1].max(1)>=0)&(seg[:,:,1].min(1)<H)
            cv2.polylines(bg,seg[visible].reshape(-1,2,2),False,(59,51,44),1,cv2.LINE_AA)
        for name,g in self.districts:
            for poly in polygon_parts(g):
                for ring in (poly.exterior,*poly.interiors):
                    pts=pix(ring.coords); cv2.polylines(bg,[pts],True,(91,81,72),1,cv2.LINE_AA)
        img=Image.fromarray(cv2.cvtColor(bg,cv2.COLOR_BGR2RGB)); used=[]; names=set()
        def place(name,xy,size,rotation=0,bold=False):
            f=font(size,bold); box=f.getbbox(name); tile=Image.new('RGBA',(box[2]-box[0]+8,box[3]-box[1]+8)); draw=ImageDraw.Draw(tile)
            draw.text((4-box[0],4-box[1]),name,font=f,fill='#929da5' if bold else '#7d8993',stroke_width=1,stroke_fill='#14171a')
            if rotation: tile=tile.rotate(rotation,expand=True,resample=Image.Resampling.BICUBIC)
            xx,yy=round(xy[0]-tile.width/2),round(xy[1]-tile.height/2); rect=(xx-4,yy-4,xx+tile.width+4,yy+tile.height+4)
            if rect[0]<5 or rect[1]<5 or rect[2]>W-5 or rect[3]>H-35 or any(rect[0]<b[2] and rect[2]>b[0] and rect[1]<b[3] and rect[3]>b[1] for b in used): return False
            img.paste(tile,(xx,yy),tile); used.append(rect); return True
        for name,g in self.districts:
            p=g.representative_point(); place(name,pix([[p.x,p.y]])[0],13,bold=True)
        for length,name,a,b,mid in self.named(r):
            if len(names)>=20: break
            if name in names or length*840/scale<55: continue
            p0,p1,center=pix([a,b,mid]); delta=p1-p0; rotation=(-math.degrees(math.atan2(delta[1],delta[0]))+90)%180-90
            if place(name,center,11,rotation): names.add(name)
        bg=cv2.cvtColor(np.asarray(img),cv2.COLOR_RGB2BGR); self.last=((r,c),bg,pix); return bg,pix
    def locator(self,name,used):
        active=set(name) if isinstance(name,(tuple,list)) else {name}; key=(tuple(sorted(active)),tuple(used))
        if key in self.locators: return self.locators[key]
        img=Image.new('RGB',(280,158),PAPER); d=ImageDraw.Draw(img)
        bounds=np.asarray([g.bounds for _,g in self.districts]); lo=bounds[:,:2].min(0); hi=bounds[:,2:].max(0); center=(lo+hi)/2
        scale=min(260/(hi[0]-lo[0]),146/(hi[1]-lo[1]));
        def pix(coords): return [tuple(p) for p in (np.asarray(coords)-center)*[scale,-scale]+[140,79]]
        for n,g in self.districts:
            for p in polygon_parts(g):
                d.polygon(pix(p.exterior.coords),fill='#466886' if n in active else '#344751' if n in used else '#252d35',outline=ACCENT if n in active else '#66717a')
                for ring in p.interiors: d.polygon(pix(ring.coords),fill=PAPER)
        if len(self.locators)>32: self.locators.clear()
        self.locators[key]=img; return img
    def compose(self,bg,pix,paths,name,used,sec,total,m):
        art=bg.copy()
        for p in paths: cv2.polylines(art,[pix(p)],False,(249,181,112),2,cv2.LINE_AA)
        img=Image.new('RGB',(1280,720),PAPER); img.paste(Image.fromarray(cv2.cvtColor(art,cv2.COLOR_BGR2RGB)),(0,0)); d=ImageDraw.Draw(img)
        def text(x,y,s,size=13,color=MUTED,bold=False): d.text((x,y),str(s),font=font(size,bold),fill=color)
        d.line((960,0,960,720),fill=RULE); text(979,24,'Hanoi Route Art',20,INK,True); text(979,53,'Bad Apple!! / '+getattr(self,'version','V6.2'),13); d.line((980,81,1258,81),fill=RULE)
        active=m.get('current_areas',[]); area_name=active[0] if active else name
        if len(active)>1: area_name+=f' +{len(active)-1}'
        text(979,99,'Current areas' if len(active)>1 else 'Current area',12); text(979,120,area_name,20,INK,True)
        text(979,153,'Historical district / 2020' if name in {n for n,_ in self.districts} else 'Cross-district road network' if self.districts else 'Road network view',12)
        text(979,186,'Traced road length',12); text(979,205,f"{m['length_m']/1000:.2f} km",24,INK,True)
        y=259
        if self.districts:
            text(979,y,'District locator',12); img.paste(self.locator(tuple(active) if active else name,used),(979,y+20)); y+=190
        text(979,y,'Areas used',12)
        for i,n in enumerate(used[-5:]): text(979,y+22+i*22,n,14,ACCENT if n in (active or [name]) else MUTED)
        d.line((980,628,1258,628),fill=RULE)
        if self.districts:
            text(979,641,'Boundaries: geoBoundaries / OCHA ROAP',10); text(979,658,'Government of Viet Nam (2020)',10); text(979,675,'CC BY 3.0 IGO / geoboundaries.org',10)
        text(15,666,'Map data: OpenStreetMap contributors',11,INK); text(15,685,f'{clock(sec)} / {clock(total)}',13,INK)
        d.rectangle((15,707,945,709),fill=RULE); d.rectangle((15,707,15+int(930*min(sec/max(total,1),1)),709),fill=ACCENT)
        return cv2.cvtColor(np.asarray(img),cv2.COLOR_RGB2BGR)
