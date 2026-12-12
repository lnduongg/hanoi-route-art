"""Compose a 1080p frame, fixed map camera and historical-area information."""
from PIL import Image, ImageDraw
from .map_layers import font, polygon_parts, points, MAP_W, MAP_H
from .map_engine import fit_bounds

WIDTH, HEIGHT = 1920,1080
PANEL_X = 1440


def clock(value):
    sec = max(0,int(value))
    return f"{sec//60:02d}:{sec%60:02d}"


def minimap(districts,current,history=()):
    width,height = 424,260
    image = Image.new("RGB",(width,height),"#111922")
    draw = ImageDraw.Draw(image)
    bounds = fit_bounds(districts.total_bounds,aspect=width/height,padding=1.1)
    for row in districts.itertuples():
        active = row.district_id==current
        visited = getattr(row,"name_vi",None) in history
        for p in polygon_parts(row.geometry):
            draw.polygon(points(p.exterior,bounds,width,height),
                         fill="#385D82" if active else "#294B5B" if visited else "#273540",
                         outline="#60A5FA" if active else "#5A6C7A",width=2 if active else 1)
            for ring in p.interiors:
                draw.polygon(points(ring,bounds,width,height),fill="#111922")
    return image


def compose(map_image,district,result,metrics,districts,*,time=0.,duration=None,history=(),locator=None):
    image = Image.new("RGB",(WIDTH,HEIGHT),"#101820")
    image.paste(map_image,(0,(HEIGHT-MAP_H)//2))
    draw = ImageDraw.Draw(image)
    draw.rectangle((PANEL_X,0,WIDTH,HEIGHT),fill="#17202A")
    x = PANEL_X+28
    def text(y,value,size=20,color="#A9B8C6",bold=False):
        draw.text((x,y),str(value),font=font(size,bold),fill=color)
    text(30,"HANOI ROUTE ART",30,"#E1EAF2",True)
    text(76,"BAD APPLE!!  /  DISTRICT EDITION",17)
    draw.line((x,112,WIDTH-28,112),fill="#394653",width=1)
    text(135,"KHU VỰC HIỆN TẠI",18)
    text(166,district.name,35,"#60A5FA",True)
    angle = getattr(district,"angle",0)
    epoch = "Quận cũ • Địa giới 2020"
    text(215,epoch+(f" • Góc {angle:+g}°" if angle else ""),17)
    text(260,f"{result.length/1000:.2f} km",30,"#E1EAF2",True)
    text(302,"Tổng chiều dài các lượt qua cạnh",16)
    text(346,"Điểm bám hình (thử nghiệm)",17)
    text(371,f"{metrics['score']:.1f} / 100",28,"#E1EAF2",True)
    image.paste(locator if locator is not None else minimap(districts,district.key),(x,426))
    draw = ImageDraw.Draw(image)
    if getattr(district,"engine",None)=="v5":
        unique = list(dict.fromkeys(reversed(history or [district.name])))
        text(700,f"KHU VỰC ĐÃ SỬ DỤNG • {len(unique)}/{len(districts)}",17)
        recent = list(reversed(unique[:6]))
    else:
        text(700,"KHU VỰC ĐÃ SỬ DỤNG",17)
        recent = list(history)[-6:] or [district.name]
    for i,name in enumerate(recent):
        active = i==len(recent)-1
        text(733+i*33,("●  " if active else "○  ")+name,21,
             "#60A5FA" if active else "#A9B8C6",active)
    draw.line((x,944,WIDTH-28,944),fill="#394653",width=1)
    text(960,"Địa giới: geoBoundaries / OCHA ROAP",15)
    text(985,"Government of Viet Nam (2020)",15)
    text(1010,"CC BY 3.0 IGO • geoboundaries.org",15)
    draw.text((25,1027),clock(time)+(f" / {clock(duration)}" if duration is not None else ""),
              font=font(20),fill="#A9B8C6")
    if duration and duration>0:
        draw.rectangle((25,1057,MAP_W-25,1060),fill="#394653")
        draw.rectangle((25,1057,25+(MAP_W-50)*min(1.,time/duration),1060),fill="#60A5FA")
    return image
