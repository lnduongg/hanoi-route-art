"""Stream a regional OSM PBF into a small reference-complete highway extract."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

EXTRACT_VERSION = 1
BBOX_MARGIN_DEG = 0.02


def padded_bounds(bounds, margin=BBOX_MARGIN_DEG):
    west, south, east, north = map(float, bounds)
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("Expected geographic boundary bounds in EPSG:4326")
    if margin < 0:
        raise ValueError("Margin cannot be negative")
    return (max(-180., west-margin), max(-90., south-margin),
            min(180., east+margin), min(90., north+margin))


def extract_path(source, bounds, directory, map_name):
    source = Path(source).resolve()
    stat = source.stat()
    identity = [EXTRACT_VERSION, str(source), stat.st_size, stat.st_mtime_ns, list(bounds)]
    fingerprint = hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()[:16]
    return Path(directory) / f"{map_name}_extract_{fingerprint}.osm.pbf"


def collect_local_nodes(nodes, bounds, progress_every=1_000_000):
    west, south, east, north = bounds
    local = set()
    for count, node in enumerate(nodes, 1):
        if node.location.valid() and west <= node.lon <= east and south <= node.lat <= north:
            local.add(node.id)
        if progress_every and count % progress_every == 0:
            print(f"[PBF 1/3] Scanned {count:,} nodes; retained {len(local):,}", flush=True)
    return local


def write_local_ways(ways, local, writer, progress_every=250_000):
    selected = 0
    for count, way in enumerate(ways, 1):
        # Preserve the original tags; OSMnx applies the precise walk filter later.
        if way.tags.get("highway") and any(node.ref in local for node in way.nodes):
            writer.add_way(way)
            selected += 1
        if progress_every and count % progress_every == 0:
            print(f"[PBF 2/3] Scanned {count:,} ways; retained {selected:,}", flush=True)
    return selected


def extract_highways(source, boundary_bounds, directory, map_name):
    try:
        import osmium
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional dependency via uv run --with osmium==4.4.0 ..."
        ) from exc
    source = Path(source).resolve()
    if not source.is_file() or not source.name.lower().endswith(".pbf"):
        raise ValueError(f"Expected a local .pbf file: {source}")
    bounds = padded_bounds(boundary_bounds)
    destination = extract_path(source, bounds, directory, map_name)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"[PBF] Reusing completed local extract: {destination}", flush=True)
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    print(f"[PBF] Source: {source} ({source.stat().st_size/1024**2:.1f} MiB)", flush=True)
    print(f"[PBF] Padded geographic bounds: {bounds}", flush=True)
    print("[PBF 1/3] Scanning node locations (local IDs only)...", flush=True)
    local = collect_local_nodes(osmium.FileProcessor(str(source), osmium.osm.NODE), bounds)
    if not local:
        raise RuntimeError("No nodes in the Hanoi area; check the source and boundary")
    print(f"[PBF 1/3] Complete: {len(local):,} local node IDs", flush=True)

    # BackReferenceWriter obtains required referenced nodes from the original
    # source, including nodes outside the bbox on crossing highways.
    # Keep the temp output on the same drive for atomic publication.
    with TemporaryDirectory(prefix="hanoi-pbf-", dir=destination.parent) as temp_dir:
        temporary = Path(temp_dir) / "extract.osm.pbf"
        print("[PBF 2/3] Selecting highway ways touching the local area...", flush=True)
        with osmium.BackReferenceWriter(str(temporary), str(source), remove_tags=False) as writer:
            selected = write_local_ways(
                osmium.FileProcessor(str(source), osmium.osm.WAY), local, writer
            )
            if not selected:
                raise RuntimeError("No highway ways found in the Hanoi area")
            print(f"[PBF 2/3] Complete: {selected:,} highway ways", flush=True)
            del local
            print("[PBF 3/3] Completing node references and writing local PBF...", flush=True)
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("PBF extract was not written")
        temporary.replace(destination)
    print(f"[PBF] Saved: {destination} ({destination.stat().st_size/1024**2:.1f} MiB)", flush=True)
    print(f"[PBF] Extraction time: {perf_counter()-start:.1f}s", flush=True)
    return destination
