"""V8.0.5 comparison-ready sidebar and unchanged geographic map.

Map and artwork share one projection. The side panel never covers artwork.
District statistics are attributed by actual selected road-subedge midpoints.
"""
import cv2
import numpy as np
from PIL import Image,ImageDraw
from v62_cartography import font,clock,polygon_parts
from v71_features_routing import pixels

W,H=1280,720
MAP_W=960
DRAW_W=880.
PAPER="#171c21"
# Reserved empty 4:3 source-video rectangle (x, y, width, height).
SOURCE_BOX=(980,12,280,210)
CREDITS="""Road data: © OpenStreetMap contributors (ODbL)
https://www.openstreetmap.org/copyright

Historical urban district boundaries (2020):
geoBoundaries (VNM-ADM2-81297802), OCHA ROAP / Government of Viet Nam.
CC BY 3.0 IGO. Selected historic districts and simplified display.
https://www.geoboundaries.org/
https://creativecommons.org/licenses/by/3.0/igo/
"""

def project(xy,camera):
    return np.rint((pixels(xy,camera)-[239.5,179.5])*DRAW_W/480.+[MAP_W/2,H/2]).astype(np.int32)

class FinalMap:
    def __init__(self,roads,pois=(),stroke=3,boundaries=None):
        from v802_districts import DistrictContext
        self.roads=roads;self.pois=list(pois);self.stroke=stroke;self.cached=None
        self.district_context=DistrictContext(boundaries) if boundaries else None
        self.location=None;self.history=[];self.active=[];self.locators={}
        self.sidebar_fonts={}

    def background(self,camera):
        camera=tuple(camera)
        if self.cached is not None and self.cached[0]==camera:return self.cached[1:]
        xy=project(self.roads.xy,camera)
        bg=np.full((H,MAP_W,3),(24,21,19),np.uint8)
        for a in range(0,len(self.roads.edges),50000):
            seg=xy[self.roads.edges[a:a+50000]]
            keep=(seg[:,:,0].max(1)>=0)&(seg[:,:,0].min(1)<MAP_W)&(seg[:,:,1].max(1)>=0)&(seg[:,:,1].min(1)<H)
            cv2.polylines(bg,seg[keep],False,(43,37,34),1,cv2.LINE_AA)
        if self.district_context:
            self.district_context.boundaries(bg,camera,project)
            self.location=self.district_context.describe(camera,MAP_W,H,DRAW_W)
        img=Image.fromarray(cv2.cvtColor(bg,cv2.COLOR_BGR2RGB));d=ImageDraw.Draw(img)
        occupied=[(0,H-65,185,H)]
        used=set();labels=pois=0
        def place(name,center,size,fill,bold=False):
            f=font(size,bold);box=d.textbbox((0,0),name,font=f,stroke_width=1)
            w,h=box[2]-box[0],box[3]-box[1];x,y=map(int,center);x-=w//2;y-=h//2
            r=(x-5,y-4,x+w+5,y+h+4)
            if r[0]<8 or r[1]<8 or r[2]>MAP_W-8 or r[3]>H-8:return False
            if any(r[0]<b[2] and r[2]>b[0] and r[1]<b[3] and r[3]>b[1] for b in occupied):return False
            d.text((x-box[0],y-box[1]),name,font=f,fill=fill,stroke_width=1,stroke_fill="#171513")
            occupied.append(r);used.add(name);return True
        if self.location:
            for name,_,point in self.location["labels"]:
                place(name,project(point,camera),16,"#b4c3cf",True)
        for name,point in self.pois:
            if pois>=12:break
            if name not in used and place(name,project(point,camera),13,"#81968d",True):pois+=1
        for length,name,a,b,mid in self.roads.names:
            if labels>=32:break
            if name in used or length*DRAW_W/camera[2]<13:continue
            if place(name,project(mid,camera),12,"#85909a"):labels+=1
        mpp=camera[2]/DRAW_W
        meters=min((100,200,500,1000,2000,5000),key=lambda m:abs(m/mpp-85))
        width=int(round(meters/mpp))
        d.rounded_rectangle((12,H-48,max(130,30+width),H-10),radius=5,fill=PAPER)
        d.line((20,H-18,20+width,H-18),fill="#c6d3dc",width=2)
        d.text((20,H-42),f"{meters/1000:g} km" if meters>=1000 else f"{meters} m",font=font(12),fill="#c6d3dc")
        frame=Image.new("RGB",(W,H),PAPER);frame.paste(img,(0,0))
        out=cv2.cvtColor(np.asarray(frame),cv2.COLOR_RGB2BGR)
        self.cached=(camera,out,labels,pois)
        return out,labels,pois

    def areas(self,paths):
        if self.district_context is None or not len(paths):return []
        from shapely import intersects_xy
        # Subedges are real graph segments (normally <=20 m). Assign each
        # midpoint once; the tiny boundary-crossing error is documented.
        p=np.asarray(paths,float).reshape(-1,2,2)
        mid=p.mean(1);length=np.linalg.norm(p[:,1]-p[:,0],axis=1)
        assigned=np.zeros(len(p),bool);out=[]
        for name,g in self.district_context.districts:
            use=(~assigned)&intersects_xy(g,mid[:,0],mid[:,1])
            value=float(length[use].sum());assigned|=use
            if value>0:out.append((name,value))
        return sorted(out,key=lambda item:(-item[1],item[0]))

    def locator(self,active):
        if not self.district_context:return None
        dc=self.district_context;key=(tuple(sorted(active)),tuple(sorted(self.history)))
        if key in self.locators:return self.locators[key]
        w,h=280,175;im=Image.new("RGB",(w,h),PAPER);d=ImageDraw.Draw(im)
        mid=(dc.lo+dc.hi)/2;span=np.maximum(dc.hi-dc.lo,1.)
        factor=min((w-20)/span[0],(h-12)/span[1])
        def pix(coords):
            return [tuple(p) for p in (np.asarray(coords)-mid)*[factor,-factor]+[w/2,h/2]]
        for name,g in dc.draw_geoms:
            fill="#466886" if name in active else "#344751" if name in self.history else "#252d35"
            outline="#8ad7ed" if name in active else "#66717a"
            for poly in polygon_parts(g):
                d.polygon(pix(poly.exterior.coords),fill=fill,outline=outline)
                for ring in poly.interiors:d.polygon(pix(ring.coords),fill=PAPER)
        if len(self.locators)>48:self.locators.clear()
        self.locators[key]=im;return im

    def remember_areas(self,active):
        # Stable discovery order: repeated visits do not reshuffle the sidebar.
        for name in active:
            if name not in self.history:self.history.append(name)

    def render(self,camera,result,sec,total):
        bg,labels,pois=self.background(camera);bg=bg.copy();paths=result["paths"]
        if len(paths):
            seg=project(paths,camera);art=bg[:,:MAP_W].copy()
            for a in range(0,len(seg),50000):
                cv2.polylines(art,seg[a:a+50000],False,(235,209,150),self.stroke,cv2.LINE_AA)
            bg[:,:MAP_W]=art
        area=self.areas(paths);self.active=[n for n,_ in area]
        self.remember_areas(self.active)
        length=float(np.linalg.norm(np.diff(np.asarray(paths),axis=1),axis=2).sum()) if len(paths) else 0.
        frame=Image.fromarray(cv2.cvtColor(bg,cv2.COLOR_BGR2RGB));d=ImageDraw.Draw(frame)
        x=MAP_W+20
        def text(y,s,size=14,bold=False,color="#a0adb7"):
            key=(size,bold)
            if key not in self.sidebar_fonts:self.sidebar_fonts[key]=font(size,bold)
            f=self.sidebar_fonts[key]
            while size>11 and d.textlength(str(s),font=f)>W-x-16:
                size-=1;f=font(size,bold)
            d.text((x,y),str(s),font=f,fill=color)
        d.line((MAP_W,0,MAP_W,H),fill="#35434e")
        # The top of the sidebar is intentionally empty for Premiere.
        # 280x210 at x=980, y=12, matching the original 4:3 video.
        d.line((x,235,W-20,235),fill="#35434e")
        text(245,"Current areas")
        name=self.active[0] if self.active else "No highlighted roads" if not len(paths) else "Outside district data"
        if len(self.active)>1:name+=f" +{len(self.active)-1}"
        text(265,name,25,True,"#e4edf3")
        text(303,"Traced road length")
        text(322,f"{length/1000:.2f} km",27,True,"#e4edf3")
        text(365,"District locator")
        mini=self.locator(self.active)
        if mini is not None:frame.paste(mini,(x,385))
        else:text(420,"District data unavailable")
        text(572,"Areas used")
        for i,name in enumerate(reversed(self.history[-5:])):
            text(594+i*21,name,16,False,"#8bd5ea" if name in self.active else "#a0adb7")
        # Consolidated map-data attribution outside the sidebar, below the
        # artwork viewport. Keep the full attribution in credits.txt.
        credit="© OpenStreetMap contributors"
        if self.district_context:credit+=" · geoBoundaries (CC BY 3.0 IGO)"
        cf=font(11)
        cw=int(d.textlength(credit,font=cf))
        cx=MAP_W-14-cw
        d.rounded_rectangle((cx-6,H-24,MAP_W-8,H-7),radius=3,fill=PAPER)
        d.text((cx,H-22),credit,font=cf,fill="#a0adb7")
        d.text((18,H-65),clock(sec)+" / "+clock(total),font=font(12),fill="#a0adb7")
        d.line((15,H-3,MAP_W-15,H-3),fill="#35434e",width=2)
        d.line((15,H-3,15+int((MAP_W-30)*min(max(sec/max(total,1.),0.),1.)),H-3),fill="#8bd5ea",width=2)
        return cv2.cvtColor(np.asarray(frame),cv2.COLOR_RGB2BGR),labels,pois
