"""Historic district context for the V8 map; no fabricated boundaries."""
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon
from v62_cartography import font, polygon_parts
from v71_features_routing import world

DEFAULT_BOUNDARIES=Path(__file__).resolve().parents[1]/"data/boundaries/hanoi_legacy_districts_2020.geojson"

class DistrictContext:
    def __init__(self,path):
        import geopandas as gpd
        df=gpd.read_file(path)
        if df.crs is None or "name_vi" not in df.columns:
            raise ValueError("Expected georeferenced historic district data with name_vi")
        df=df.to_crs("EPSG:32648")
        self.districts=[(str(r.name_vi),r.geometry) for r in df.itertuples()
                        if r.geometry is not None and not r.geometry.is_empty]
        if not self.districts or any(not g.is_valid for _,g in self.districts):
            raise ValueError("Invalid district polygons")
        self.draw_geoms=[(n,g.simplify(20.,preserve_topology=True)) for n,g in self.districts]
        bounds=np.asarray([g.bounds for _,g in self.districts])
        self.lo=bounds[:,:2].min(0);self.hi=bounds[:,2:].max(0)
        self.cached=None

    def view(self,camera,width,height,draw_width):
        x=width/(2*draw_width);y=height/(2*draw_width)
        return world(np.array([[-x,y],[x,y],[x,-y],[-x,-y]]),camera)

    def describe(self,camera,width,height,draw_width):
        key=(tuple(camera),width,height,draw_width)
        if self.cached is not None and self.cached[0]==key:return self.cached[1]
        corners=self.view(camera,width,height,draw_width)
        viewport=Polygon(corners);point=Point(*camera[:2])
        center=[n for n,g in self.districts if g.covers(point)]
        visible=[]
        for n,g in self.districts:
            if not g.intersects(viewport):continue
            part=g.intersection(viewport)
            if part.area<max(1.,viewport.area*.001):continue
            p=part.representative_point()
            visible.append((n,part.area,np.array([p.x,p.y])))
        visible.sort(key=lambda t:(-t[1],t[0]))
        out=dict(center_district=" / ".join(center) if center else None,
                 visible_districts=[v[0] for v in visible],labels=visible,corners=corners)
        self.cached=(key,out);return out

    def boundaries(self,bg,camera,project):
        for _,g in self.draw_geoms:
            for poly in polygon_parts(g):
                for ring in (poly.exterior,*poly.interiors):
                    pts=project(np.asarray(ring.coords),camera)
                    cv2.polylines(bg,[pts],True,(106,91,72),1,cv2.LINE_AA)

    def locator(self,info):
        # The viewport may extend beyond the historic urban dataset.
        # Scale the overview to include the real viewport instead of inventing other districts.
        w,h=182,216
        img=Image.new("RGB",(w,h),"#171b20");d=ImageDraw.Draw(img)
        d.rounded_rectangle((0,0,w-1,h-1),radius=7,outline="#3c4b57",width=1)
        d.text((9,7),"TÂM BẢN ĐỒ",font=font(11,True),fill="#a9bfce")
        name=info["center_district"] or "Ngoài vùng dữ liệu"
        # Long names are wrapped, not cropped.
        words=name.split();lines=[];line=""
        for word in words:
            trial=(line+" "+word).strip()
            if line and d.textlength(trial,font=font(13,True))>w-18:
                lines.append(line);line=word
            else:line=trial
        if line:lines.append(line)
        for i,line in enumerate(lines[:2]):
            d.text((9,23+i*15),line,font=font(13,True),fill="#e2edf5")
        corners=info["corners"]
        lo=np.minimum(self.lo,corners.min(0));hi=np.maximum(self.hi,corners.max(0))
        mid=(lo+hi)/2;span=np.maximum(hi-lo,1.)
        factor=min((w-20)/span[0],112/span[1])
        def pix(xy):
            return [tuple(v) for v in (np.asarray(xy)-mid)*[factor,-factor]+[w/2,112]]
        active=set(info["visible_districts"])
        center=set(name.split(" / ")) if info["center_district"] else set()
        for n,g in self.draw_geoms:
            color="#456b83" if n in center else "#304b5c" if n in active else "#253039"
            for poly in polygon_parts(g):
                d.polygon(pix(poly.exterior.coords),fill=color,outline="#788f9b")
                for ring in poly.interiors:d.polygon(pix(ring.coords),fill="#171b20")
        outline=pix(corners);d.line(outline+[outline[0]],fill="#76d4ec",width=2)
        p=pix(corners.mean(0)[None,:])[0];x,y=p
        d.ellipse((x-2,y-2,x+2,y+2),fill="#e7faff")
        d.text((9,173),"Khung cyan: vùng nhìn",font=font(10),fill="#b7c6cf")
        d.text((9,188),"Quận cũ / 2020",font=font(10,True),fill="#b7c6cf")
        d.text((9,202),"geoBoundaries · CC BY 3.0 IGO",font=font(8),fill="#90a0ac")
        return img
