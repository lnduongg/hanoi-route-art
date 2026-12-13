"""Timestamp-aligned V6.4 / V6.5 acceptance report (no video manipulation)."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def read(directory):
    with (directory/'frames.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    m=json.loads((directory/'metrics.json').read_text(encoding='utf8'))
    j=[float(r['edge_jaccard']) for r in rows if r['edge_jaccard']]
    m['edge_jaccard_mean']=mean(j) if j else None
    return m,rows


def compare(baseline,candidate,baseline_label='V6.4',candidate_label='V6.5'):
    old,aa=read(baseline); new,bb=read(candidate)
    if not aa or len(aa)!=len(bb) or any(
        abs(float(a['timestamp'])-float(b['timestamp']))>1e-6 or
        int(a['contours'])!=int(b['contours']) for a,b in zip(aa,bb)):
        raise ValueError('Use the same source, start, duration and FPS for both runs')
    quality=(new['failed_frames']==0 and new['missing_frames']==0 and
             new['closed_required']==old['closed_required'] and
             new['closed_routed']>=old['closed_routed'] and
             new['complete_frames']>=old['complete_frames'] and
             all(new[k] is not None and old[k] is not None and new[k]+e>=old[k]-1e-9
                 for k,e in [('coverage',.005),('precision',.005),('fine_f1',.01)]))
    print(f'{"Metric":24} {baseline_label:>12} {candidate_label:>12} {"Delta":>11}')
    for k in ('coverage','precision','fine_f1','complete_frames','closed_routed',
              'failed_frames','missing_frames','edge_jaccard_mean','camera_changes',
              'setup_seconds','planning_seconds','render_seconds'):
        a,b=old[k],new[k]
        if a is None or b is None: print(f'{k:24} {str(a):>12} {str(b):>12}'); continue
        print(f'{k:24} {a:12.4f} {b:12.4f} {b-a:+11.4f}')
    speed=old['planning_seconds']/max(new['planning_seconds'],1e-9)
    print(f'Planning speed ratio: {speed:.2f}x (target > 1.0x; not guaranteed)')
    for k in ('route_cache_hits','route_calls','route_seconds','segment_cache_hits','segment_search_calls','segment_search_seconds',
              'temporal_reused_contours','temporal_reused_fragments','temporal_fragment_frames',
              'motion_matched_contours','motion_candidate_fragments','motion_local_accepted_fragments','motion_frame_rejected',
              'search_backend','corridor_factor','certified_search_calls','narrow_search_calls','full_fallback_calls',
              'certified_sources','fallback_sources','narrow_search_seconds','full_fallback_seconds'):
        if k in new: print(f'{k}: {new[k]}')
    print('QUALITY:', 'PASS' if quality else 'REVIEW REQUIRED')
    print('MOTION:', 'FRAGMENTS REUSED' if new.get('temporal_reused_fragments',0) else 'NO FRAGMENT REUSE')
    print('PERFORMANCE:', 'FASTER' if speed>1.0 else 'NO SPEEDUP')
    print('Inspect source-aligned motion visually; high overlap alone does not prove accuracy.')
    return quality


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline',type=Path,required=True)
    ap.add_argument('--candidate',type=Path,required=True)
    args=ap.parse_args()
    if not compare(args.baseline,args.candidate): raise SystemExit(2)


if __name__=='__main__': main()
