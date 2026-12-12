"""Bounded background reuse; cached files contain only rendered map imagery."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from PIL import Image, __version__ as pillow_version
from .config import CACHE_DIR,load_preset
from .district_engine import DISTRICT_FILE
from .map_layers import draw_background,font,MAP_W,MAP_H
from .viewport import pad_bounds

DIRECTORY = CACHE_DIR/"district_v3_backgrounds"


def fingerprint(water):
    preset = load_preset("full_hanoi")
    paths = [preset.graph_path,preset.boundary_path,DISTRICT_FILE,
             Path(__file__),Path(__file__).with_name("map_layers.py"),Path(__file__).with_name("camera.py"),
             Path(font(15).path)]
    if water is not None:
        paths.append(Path(water))
    try:
        entries = [(str(p.resolve()),p.stat().st_size,p.stat().st_mtime_ns) for p in paths]
    except (OSError,TypeError):
        return None
    return sha256(repr((entries,pillow_version)).encode()).hexdigest()


def get_background(project,district):
    if district.background is not None:
        return district.background
    angle = getattr(district,"angle",0)
    key = sha256(json.dumps([project.cache_stamp,list(district.bounds),project.style,angle,
                             MAP_W,MAP_H],sort_keys=True).encode()).hexdigest()
    memory = project.backgrounds
    if key in memory:
        memory.move_to_end(key)
        return memory[key]
    path = DIRECTORY/(key+".png")
    image = None
    if project.cache_stamp and path.is_file():
        try:
            with Image.open(path) as f:
                if f.size==(MAP_W,MAP_H):
                    image = f.convert("RGB")
            path.touch()
        except OSError:
            image = None
    if image is None:
        edges,districts,water = project.map_edges,project.districts,project.water
        if angle:
            from .camera import rotated_layers
            edges,districts,water = rotated_layers(edges,districts,water,district.bounds,angle)
        image = draw_background(edges,districts,pad_bounds(district.bounds),project.style,water)
        if project.cache_stamp:
            tmp = None
            try:
                DIRECTORY.mkdir(parents=True,exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=DIRECTORY,suffix=".png",delete=False) as handle:
                    tmp = Path(handle.name)
                image.save(tmp)
                tmp.replace(path)
                files = sorted(DIRECTORY.glob("*.png"),key=lambda p:p.stat().st_mtime_ns)
                for p in files[:-48]:
                    p.unlink(missing_ok=True)
            except OSError as exc:
                print(f"[CACHE] Background cache unavailable: {exc}",flush=True)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
    memory[key] = image
    while len(memory)>6:
        memory.popitem(last=False)
    return image
