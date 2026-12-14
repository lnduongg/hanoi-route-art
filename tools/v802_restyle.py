"""V8.0.5 comparison layout from existing saved real edge IDs. No solving."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from v63_global import GlobalRoads
from v76_feature_lab import open_writer,publish_video,sha256_file
from v791_full import stitch,write_json
from v791_navigation import read_pois,read_graph_pois
from v80_map import FinalMap,W,H,MAP_W,DRAW_W,CREDITS,SOURCE_BOX
from v802_districts import DEFAULT_BOUNDARIES

def archive(folder,count,num_edges):
    with np.load(folder/"selected_edges.npz",allow_pickle=False) as f:
        ids=f["edge_ids"];offsets=f["offsets"];cameras=f["frame_cameras"]
    if (ids.ndim!=1 or ids.dtype.kind not in "iu" or np.any(ids<0) or np.any(ids>=num_edges)
        or offsets.dtype.kind not in "iu" or offsets.shape!=(count+1,) or offsets[0]!=0
        or offsets[-1]!=len(ids) or np.any(np.diff(offsets)<0)
        or cameras.shape!=(count,4) or not np.isfinite(cameras).all() or np.any(cameras[:,2]<=0)):
        raise ValueError(f"Invalid saved edge archive: {folder}")
    return ids,offsets,cameras

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph",type=Path,required=True);p.add_argument("--video",type=Path,required=True)
    p.add_argument("--baseline",type=Path,default=Path("output/v804_final_balanced"))
    p.add_argument("--output",type=Path,default=Path("output/v805_restyle"))
    p.add_argument("--boundaries",type=Path,default=DEFAULT_BOUNDARIES)
    p.add_argument("--poi-csv",type=Path);p.add_argument("--index-cache",type=Path,default=Path("cache/v63_index"))
    p.add_argument("--preview-chunk",type=int,help="Render only one existing 8-second chunk (1-based), without audio")
    args=p.parse_args()
    if not args.boundaries.is_file():p.error("Historical district GeoJSON missing; supply --boundaries")
    if args.output.exists() and any(args.output.iterdir()):p.error("Choose an empty output folder")
    old=json.loads((args.baseline/"report.json").read_text(encoding="utf-8"))
    if not old.get("complete") or old.get("profile")!="final_direct_v80" or not old.get("chunks"):
        raise ValueError("Expected complete V8/V8.0.1 full render report and chunk archives")
    hashes=(sha256_file(args.video),sha256_file(args.graph))
    if hashes!=(old["source_sha256"],old["graph_sha256"]):raise ValueError("Input hashes differ from baseline")
    if old.get("poi_sha256")!=(sha256_file(args.poi_csv) if args.poi_csv else None):
        raise ValueError("Provide the same POI CSV used by the original render")
    fps=int(old["fps"]);n=int(old["frames"])
    if fps<=0 or n<=0 or sum(int(s["frames"]) for s in old["chunks"])!=n:
        raise ValueError("Invalid frame counts")
    if old.get("boundaries_sha256") and old["boundaries_sha256"]!=sha256_file(args.boundaries):
        raise ValueError("District boundaries differ from the original render")
    all_chunks=old["chunks"]
    if args.preview_chunk is not None and not 1<=args.preview_chunk<=len(all_chunks):
        p.error(f"--preview-chunk must be between 1 and {len(all_chunks)}")
    indexed=list(enumerate(all_chunks,1))
    selected=indexed if args.preview_chunk is None else [indexed[args.preview_chunk-1]]
    for _,s in selected:
        f=args.baseline/s["directory"]/"selected_edges.npz"
        if not f.is_file():raise FileNotFoundError(f"Saved road archive missing: {f}")
    roads=GlobalRoads(args.graph,args.index_cache)
    pois=read_pois(args.poi_csv)
    if old.get("graph_pois"):pois.extend(read_graph_pois(args.graph))
    renderer=FinalMap(roads,pois,int(old.get("stroke",3)),args.boundaries)
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    parts=[];centers=[];start=0
    preview=args.preview_chunk is not None
    if preview:
        start=sum(int(s["frames"]) for s in all_chunks[:args.preview_chunk-1])
        if args.preview_chunk>1:renderer.history=list(all_chunks[args.preview_chunk-2].get("areas_used",[]))
    source_start=start
    output_count=sum(int(s["frames"]) for _,s in selected)
    print(f"[RESTYLE] Reusing {output_count} saved frames. No camera search, reconstruction or gap solving.",flush=True)
    for j,s in selected:
        count=int(s["frames"]);folder=args.baseline/s["directory"]
        ids,offsets,cameras=archive(folder,count,len(roads.edges))
        dest=root/f"chunk_{j:04d}";dest.mkdir()
        tmp=dest/"preview.partial.mp4";final=dest/"preview.mp4"
        writer=open_writer(tmp,fps,(W,H))
        try:
            for i,c in enumerate(cameras):
                camera=tuple(map(float,c));paths=roads.xy[roads.edges[ids[offsets[i]:offsets[i+1]]]]
                frame,_,_=renderer.render(camera,{"paths":paths},(start+i)/fps,n/fps)
                writer.write(frame)
                if not centers or camera!=tuple(centers[-1]["camera"]):
                    info=renderer.district_context.describe(camera,MAP_W,H,DRAW_W)
                    centers.append(dict(frame=start+i,timestamp=(start+i)/fps,camera=list(camera),
                                        center_district=info["center_district"],visible_districts=info["visible_districts"]))
            writer.release();publish_video(tmp,final,count)
        finally:
            writer.release();tmp.unlink(missing_ok=True)
        parts.append(final);start+=count
        print(f"[RESTYLE] {start-source_start}/{output_count} frames",flush=True)
    if start-source_start!=output_count:raise RuntimeError("Unexpected output frame count")
    if preview:
        final=parts[0];audio="video_only"
    else:
        final,audio=stitch(root,parts,args.video,fps,n)
    (root/"credits.txt").write_text(CREDITS,encoding="utf-8")
    write_json(root/"report.json",dict(complete=True,profile="v805_restyle",frames=output_count,fps=fps,
        source_start_frame=source_start,source_frames=n,source_video_box=list(SOURCE_BOX),
        source_sha256=hashes[0],graph_sha256=hashes[1],boundaries_sha256=sha256_file(args.boundaries),
        original_render=str(args.baseline),camera_changes=max(0,len(centers)-1),locations=centers,
        mode="same_cameras_same_edges_new_map",output=final.relative_to(root).as_posix(),audio=audio))
    print("[DONE]",final,flush=True)
if __name__=="__main__":main()
