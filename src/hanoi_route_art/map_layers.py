"""Real map layers and stable, collision-checked labels in pixel space."""
import ast
from functools import lru_cache
import math
import tomllib
from PIL import Image, ImageDraw, ImageFont
from matplotlib.font_manager import findfont, FontProperties
import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union, linemerge
from .config import ROOT
from .quality import world_to_pixels

MAP_W, MAP_H = 1440, 960
MAJOR = {"motorway","trunk","primary","secondary","tertiary",
         "motorway_link","trunk_link","primary_link","secondary_link","tertiary_link"}
LOCAL = {"residential","unclassified","living_street","road"}


def tags(value):
    if isinstance(value,str):
        value = value.strip()
        if value.startswith("["):
            try:
                value = ast.literal_eval(value)
            except (ValueError,SyntaxError):
                return []
        else:
            value = [value]
    if not isinstance(value,(tuple,list,set)):
        return []
    return sorted({v.strip() for v in value if isinstance(v,str) and v.strip()})


def road_class(value):
    values = set(tags(value))
    return "major" if values & MAJOR else "local" if values & LOCAL else "minor"


def road_name(value):
    names = tags(value)
    return names[0] if len(names)==1 else None


def line_parts(geom):
    if geom is None or geom.is_empty:
        return
    if geom.geom_type in ("LineString","LinearRing"):
        yield geom
    elif hasattr(geom,"geoms"):
        for part in geom.geoms:
            yield from line_parts(part)


def polygon_parts(geom):
    if geom is None or geom.is_empty:
        return
    if geom.geom_type=="Polygon":
        yield geom
    elif hasattr(geom,"geoms"):
        for part in geom.geoms:
            yield from polygon_parts(part)


def style_for(mode, *, no_road_labels=False, no_boundaries=False):
    if mode not in ("cinematic","debug"):
        raise ValueError("Unknown map style")
    with (ROOT/"configs"/"styles"/f"{mode}.toml").open("rb") as f:
        style = tomllib.load(f)
    if no_road_labels:
        style["map"]["show_road_names"] = False
    if no_boundaries:
        style["map"]["show_boundaries"] = False
    return style


@lru_cache(maxsize=32)
def font(size,bold=False):
    path = findfont(FontProperties(family="DejaVu Sans",weight="bold" if bold else "normal"))
    return ImageFont.truetype(path,size=int(size))


def points(geom,bounds,width=MAP_W,height=MAP_H):
    return [tuple(map(int,p)) for p in world_to_pixels(geom.coords,bounds,width,height)]


def draw_dashed(draw,coords,color,width,dash=9,gap=6):
    phase = 0.
    period = dash+gap
    for a,b in zip(coords,coords[1:]):
        x,y = a
        dx,dy = b[0]-x,b[1]-y
        length = math.hypot(dx,dy)
        if not length:
            continue
        offset = 0.
        while offset < length:
            on = phase < dash
            amount = min(length-offset,(dash if on else period)-phase)
            if amount <= 1e-8:
                phase = 0. if phase>=period-1e-8 else float(dash)
                continue
            if on:
                draw.line([(x+dx*offset/length,y+dy*offset/length),
                           (x+dx*(offset+amount)/length,y+dy*(offset+amount)/length)],
                          fill=color,width=width)
            offset += amount
            phase = (phase+amount)%period


def place_label(image,used,text,xy,size,color,angle=0,bold=False):
    f = font(size,bold)
    bbox = f.getbbox(text,stroke_width=1)
    width,height = bbox[2]-bbox[0]+6,bbox[3]-bbox[1]+6
    tile = Image.new("RGBA",(width,height))
    ImageDraw.Draw(tile).text((3-bbox[0],3-bbox[1]),text,font=f,fill=color,
                              stroke_width=1,stroke_fill="#101820")
    if angle:
        tile = tile.rotate(angle,resample=Image.Resampling.BICUBIC,expand=True)
    x,y = round(xy[0]-tile.width/2),round(xy[1]-tile.height/2)
    a = (x-4,y-4,x+tile.width+4,y+tile.height+4)
    if a[0]<0 or a[1]<0 or a[2]>image.width or a[3]>image.height:
        return False
    if any(a[0]<b[2] and a[2]>b[0] and a[1]<b[3] and a[3]>b[1] for b in used):
        return False
    image.paste(tile,(x,y),tile)
    used.append(a)
    return True


def draw_background(edges,districts,bounds,style,water=None):
    m,r,l = style["map"],style["roads"],style["labels"]
    image = Image.new("RGB",(MAP_W,MAP_H),m["background"])
    draw = ImageDraw.Draw(image)
    left,right,bottom,top = bounds
    viewport = box(left,bottom,right,top)
    scale = MAP_W/(right-left)
    if water is not None and m["show_water"]:
        for geom in water.geometry.iloc[water.sindex.query(viewport,predicate="intersects")]:
            for p in polygon_parts(geom.intersection(viewport)):
                draw.polygon(points(p.exterior,bounds),fill=m["water"])
                for ring in p.interiors:
                    draw.polygon(points(ring,bounds),fill=m["background"])
    by_class = {"minor":[],"local":[],"major":[]}
    named = {}
    seen = set()
    if m["show_roads"]:
        visible = edges.iloc[edges.sindex.query(viewport,predicate="intersects")]
        for row in visible.itertuples():
            geom = row.geometry
            cls = road_class(getattr(row,"highway",None))
            name = road_name(getattr(row,"name",None))
            for line in line_parts(geom.intersection(viewport)):
                if line.length<=0:
                    continue
                # Opposite directed copies of a single street are drawn only once.
                xy = tuple(tuple(c) for c in line.coords)
                key = (min(xy,xy[::-1]),cls,name)
                if key in seen:
                    continue
                seen.add(key)
                by_class[cls].append(line)
                if name and m["show_road_names"] and cls!="minor":
                    named.setdefault((cls,name),[]).append(line)
        for cls in ("minor","local","major"):
            for line in by_class[cls]:
                draw.line(points(line,bounds),fill=r[cls+"_color"],width=r[cls+"_width"],joint="curve")
    if m["show_boundaries"]:
        boundary = unary_union([g.boundary for g in districts.geometry])
        for line in line_parts(boundary.intersection(viewport)):
            draw_dashed(draw,points(line,bounds),m["boundary_color"],m["boundary_width"])
    used = [(0,MAP_H-24,MAP_W,MAP_H)]  # reserved source strip
    if m["show_district_names"]:
        for row in districts.sort_values("district_id").itertuples():
            visible = row.geometry.intersection(viewport)
            if visible.area <= .025*viewport.area:
                continue
            p = visible.representative_point()
            xy = world_to_pixels([(p.x,p.y)],bounds,MAP_W,MAP_H)[0]
            place_label(image,used,row.name_vi,xy,l["district_size"],l["color"],bold=True)
    candidates = []
    for (cls,name),lines in named.items():
        geom = unary_union(lines)
        if geom.geom_type=="MultiLineString":
            geom = linemerge(geom)
        for line in line_parts(geom):
            if line.length*scale>=l["min_length"]:
                candidates.append((cls!="major",-line.length,name,line))
    placed,names = 0,set()
    for _,_,name,line in sorted(candidates,key=lambda t:t[:3]):
        if placed>=l["max_roads"]:
            break
        if name in names:
            continue
        p = line.interpolate(.5,normalized=True)
        a,b = line.interpolate(.4,normalized=True),line.interpolate(.6,normalized=True)
        angle = math.degrees(math.atan2(b.y-a.y,b.x-a.x))
        angle = (angle+90)%180-90
        xy = world_to_pixels([(p.x,p.y)],bounds,MAP_W,MAP_H)[0]
        if place_label(image,used,name,xy,l["font_size"],l["color"],angle):
            names.add(name)
            placed += 1
    ImageDraw.Draw(image).text((10,MAP_H-21),"Map data: OpenStreetMap contributors",
                               font=font(13),fill="#A4B0BD")
    return image


def draw_route(background,result,targets,bounds,style,debug=False):
    image = background.copy()
    draw = ImageDraw.Draw(image)
    for line in result.lines:
        draw.line(points(line,bounds),fill=style["route"]["color"],
                  width=style["route"]["width"],joint="curve")
    if debug:
        for coords,_ in targets:
            xy = [tuple(map(int,p)) for p in world_to_pixels(coords,bounds,MAP_W,MAP_H)]
            draw_dashed(draw,xy,"#F5A623",2,8,5)
    return image
