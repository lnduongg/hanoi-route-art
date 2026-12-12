"""Local, non-executable SQLite cache of projected roads and subdivided district graphs."""
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tempfile
from importlib.metadata import version
from dataclasses import replace
import geopandas as gpd
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from shapely import from_wkb
from .config import CACHE_DIR,ROOT,CRS,load_preset
from .district_engine import DISTRICT_FILE,District
from .continuous_routing import ContinuousRouter
from .map_layers import tags

DIRECTORY=CACHE_DIR/"district_v52_prepared"
SCHEMA=1


def stamp(args):
    preset=load_preset("full_hanoi")
    paths=[preset.graph_path,preset.boundary_path,DISTRICT_FILE,
           ROOT/"configs"/"urban.toml",ROOT/"configs"/"full_hanoi.toml"]
    if args.boundary_source is not None:
        paths.append(Path(args.boundary_source))
    try:
        sources=[(str(p.resolve()),p.stat().st_size,p.stat().st_mtime_ns) for p in paths]
        code=[sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
              for p in ("prepared_cache.py","district_engine.py","continuous_routing.py",
                        "map_engine.py","viewport.py","config.py","map_layers.py")]
        versions=[version(p) for p in ("osmnx","networkx","numpy","scipy","shapely","geopandas")]
    except (OSError,ValueError):
        return None
    from .district_engine import DISTRICTS
    payload=[SCHEMA,sources,code,versions,sorted(args.districts or DISTRICTS)]
    return sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def save(path,project,identity):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix=".sqlite",delete=False) as handle:
        tmp=Path(handle.name)
    db=None
    try:
        db=sqlite3.connect(tmp)
        db.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE roads (geometry BLOB, highway TEXT, name TEXT);
            CREATE TABLE contexts (id TEXT PRIMARY KEY, bounds TEXT, spacing REAL);
            CREATE TABLE nodes (district TEXT, idx INTEGER, x REAL, y REAL);
            CREATE TABLE links (district TEXT, u INTEGER, v INTEGER, geometry BLOB);
        """)
        db.executemany("INSERT INTO meta VALUES (?,?)",[("identity",identity),
                       ("schema",str(SCHEMA)),("failures",json.dumps(project.failures))])
        db.executemany("INSERT INTO roads VALUES (?,?,?)",
            ((row.geometry.wkb,repr(tags(getattr(row,"highway",None))),repr(tags(getattr(row,"name",None))))
             for row in project.map_edges.itertuples()))
        for d in project.contexts:
            r=d.router
            index={node:i for i,node in enumerate(r.nodes)}
            db.execute("INSERT INTO contexts VALUES (?,?,?)",(d.key,json.dumps(list(d.bounds)),r.spacing))
            db.executemany("INSERT INTO nodes VALUES (?,?,?,?)",
                           ((d.key,i,float(r.xy[node][0]),float(r.xy[node][1])) for node,i in index.items()))
            db.executemany("INSERT INTO links VALUES (?,?,?,?)",
                           ((d.key,index[u],index[v],data["geometry"].wkb)
                            for u,v,data in r.graph.edges(data=True)))
        db.commit()
        db.close()
        db=None
        tmp.replace(path)
    finally:
        if db is not None:
            db.close()
        tmp.unlink(missing_ok=True)


def load(path,identity,districts):
    # SQLite/WKB only: never unpickle cached Python objects.
    db=sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro",uri=True)
    try:
        meta=dict(db.execute("SELECT key,value FROM meta"))
        if meta.get("identity")!=identity or meta.get("schema")!=str(SCHEMA):
            raise ValueError("Prepared cache version mismatch")
        roads=db.execute("SELECT geometry,highway,name FROM roads ORDER BY rowid").fetchall()
        if not roads:
            raise ValueError("Empty cached map")
        geo,highway,names=zip(*roads)
        edges=gpd.GeoDataFrame({"highway":highway,"name":names},geometry=from_wkb(list(geo)),crs=CRS)
        contexts=[]
        for key,raw_bounds,spacing in db.execute("SELECT id,bounds,spacing FROM contexts ORDER BY rowid"):
            row=districts.loc[districts.district_id==key].iloc[0]
            bounds=tuple(json.loads(raw_bounds))
            if len(bounds)!=4 or not np.isfinite(bounds).all() or not bounds[0]<bounds[1] or not bounds[2]<bounds[3] or not np.isfinite(spacing) or spacing<=0:
                raise ValueError("Invalid cached canvas")
            nodes=db.execute("SELECT idx,x,y FROM nodes WHERE district=? ORDER BY idx",(key,)).fetchall()
            if not nodes or any(i!=j for j,(i,_,_) in enumerate(nodes)):
                raise ValueError("Invalid cached nodes")
            r=ContinuousRouter.__new__(ContinuousRouter)
            r.spacing=float(spacing)
            r.nodes=[i for i,_,_ in nodes]
            xy=np.array([(x,y) for _,x,y in nodes],dtype=float)
            r.xy=dict(zip(r.nodes,xy))
            r.graph=nx.MultiDiGraph()
            r.graph.add_nodes_from((i,{"x":x,"y":y}) for i,x,y in nodes)
            links=db.execute("SELECT u,v,geometry FROM links WHERE district=? ORDER BY rowid",(key,)).fetchall()
            if not links or any(u not in r.xy or v not in r.xy for u,v,_ in links):
                raise ValueError("Invalid cached links")
            geoms=from_wkb([g for _,_,g in links])
            for (u,v,_),geom in zip(links,geoms):
                r.graph.add_edge(u,v,geometry=geom,length=geom.length)
            r.tree=cKDTree(xy)
            width=bounds[1]-bounds[0]
            preset=replace(load_preset("urban"),spacing_m=r.spacing,
                           tolerance_m=max(5.,width*.00625),lazy_costs=True,max_snap_m=max(20.,width*.035))
            # Adaptive V5.2 reads router and polygon, never the pre-subdivision graph.
            contexts.append(District(key,row.name_vi,row.geometry,None,None,bounds,preset,r))
        if not contexts:
            raise ValueError("No cached district")
        return contexts,edges,json.loads(meta["failures"])
    finally:
        db.close()


def load_or_prepare(args,prepare):
    from .district_cli import Project,prepare_layers
    from .background_cache import fingerprint
    identity=stamp(args)
    if identity:
        path=DIRECTORY/(identity+".sqlite")
        if path.is_file():
            try:
                districts=gpd.read_file(DISTRICT_FILE).to_crs(CRS)
                contexts,edges,failures=load(path,identity,districts)
                from .district_engine import DISTRICTS
                wanted=set(args.districts or DISTRICTS)
                if set(d.key for d in contexts)|set(failures)!=wanted:
                    raise ValueError("Incomplete cached district set")
            except Exception as exc:
                print(f"[CACHE] Prepared cache unreadable, rebuilding: {exc}",flush=True)
            else:
                style,water=prepare_layers(args)
                print(f"[CACHE] Prepared map hit: {len(contexts)} districts",flush=True)
                return Project(districts,contexts,style,args.style=="debug",failures,edges,water,
                               fingerprint(args.water),map_cache="hit")
    project=prepare(args)
    identity=stamp(args)
    project.map_cache="miss"
    if identity:
        try:
            path=DIRECTORY/(identity+".sqlite")
            save(path,project,identity)
            print(f"[CACHE] Saved prepared map: {path}",flush=True)
        except Exception as exc:
            project.map_cache="unavailable"
            print(f"[CACHE] Could not save prepared map: {exc}",flush=True)
    else:
        project.map_cache="unavailable"
    return project
