"""A restrained cartographic information panel, with English UI and native place names."""
from PIL import Image, ImageDraw
from .map_layers import font, polygon_parts, points, MAP_W, MAP_H
from .map_engine import fit_bounds

WIDTH, HEIGHT = 1920,1080
PANEL_X = 1440
PAPER = "#14191D"
INK = "#E3E5E4"
MUTED = "#98A2A7"
RULE = "#343D42"
ACCENT = "#91B9D8"


def clock(value):
    sec = max(0,int(value))
    return f"{sec//60:02d}:{sec%60:02d}"


def minimap(districts,current,history=()):
    width,height = 424,260
    image = Image.new("RGB",(width,height),PAPER)
    draw = ImageDraw.Draw(image)
    bounds = fit_bounds(districts.total_bounds,aspect=width/height,padding=1.08)
    for row in districts.itertuples():
        active = row.district_id==current
        visited = getattr(row,"name_vi",None) in history
        for p in polygon_parts(row.geometry):
            draw.polygon(points(p.exterior,bounds,width,height),
                         fill="#607F96" if active else "#364B55" if visited else "#222B30",
                         outline=ACCENT if active else "#566269",width=2 if active else 1)
            for ring in p.interiors:
                draw.polygon(points(ring,bounds,width,height),fill=PAPER)
    return image


def compose(map_image,district,result,metrics,districts,*,time=0.,duration=None,history=(),locator=None):
    image = Image.new("RGB",(WIDTH,HEIGHT),PAPER)
    image.paste(map_image,(0,(HEIGHT-MAP_H)//2))
    draw = ImageDraw.Draw(image)
    draw.line((PANEL_X,0,PANEL_X,HEIGHT),fill=RULE,width=1)
    x, right = PANEL_X+28, WIDTH-28

    def text(y,value,size=18,color=MUTED,bold=False):
        draw.text((x,y),str(value),font=font(size,bold),fill=color)

    def row(y,label,value):
        text(y,label,18)
        draw.text((right,y),str(value),font=font(21),fill=INK,anchor="ra")

    text(34,"Hanoi Route Art",24,INK)
    text(68,"Bad Apple!!  /  District edition",16)
    draw.line((x,108,right,108),fill=RULE,width=1)

    text(145,district.name,36,INK)
    text(197,"Historical district  /  2020",17)
    angle = getattr(district,"angle",0)
    if angle:
        text(224,f"Map rotation: {angle:+g}°",16)

    row(284,"Route length",f"{result.length/1000:.2f} km")
    if getattr(district,"show_fit",True):
        row(324,"Shape fit (experimental)",f"{metrics['score']:.1f}/100")
    draw.line((x,374,right,374),fill=RULE,width=1)
    text(400,"District locator",16)
    image.paste(locator if locator is not None else minimap(districts,district.key,history),(x,432))
    draw = ImageDraw.Draw(image)

    unique = list(dict.fromkeys(history or [district.name]))
    row(718,"Districts visited",f"{len(unique)} / {len(districts)}")
    # Names stay in their original Vietnamese spelling; show only recent unique areas.
    recent = list(dict.fromkeys(reversed(history or [district.name])))[:4]
    for i,name in enumerate(recent):
        text(758+i*29,name,17,INK if name==district.name else MUTED)

    draw.line((x,944,right,944),fill=RULE,width=1)
    text(960,"Boundaries: geoBoundaries / OCHA ROAP",14)
    text(982,"Government of Viet Nam (2020)",14)
    text(1004,"CC BY 3.0 IGO  /  geoboundaries.org",14)
    draw.text((25,1027),clock(time)+(f" / {clock(duration)}" if duration is not None else ""),
              font=font(18),fill=MUTED)
    if duration and duration>0:
        draw.rectangle((25,1057,MAP_W-25,1059),fill=RULE)
        draw.rectangle((25,1057,25+(MAP_W-50)*min(1.,time/duration),1059),fill=ACCENT)
    return image
