"""Compare V6.7 with the exact timestamp-aligned V6.6 baseline."""
import argparse
import json
from pathlib import Path
from compare_v65 import read


def compare(a,b):
    old,aa=read(a); new,bb=read(b)
    if not aa or len(aa)!=len(bb) or any(
        abs(float(x['timestamp'])-float(y['timestamp']))>1e-6 or
        x['region']!=y['region'] or int(x['contours'])!=int(y['contours'])
        for x,y in zip(aa,bb)):
        raise ValueError('Use identical source, start, duration, FPS and graph')
    def camera_plan(p):
        return [(x['start_frame'],x['end_frame'],x['region'],x['camera'])
                for x in json.loads((p/'plan.json').read_text(encoding='utf8'))]
    same_camera=camera_plan(a)==camera_plan(b)
    for m in (old,new):
        m['repeat_ratio']=m['repeated_m']/max(m['length_m'],1e-9)
    print(f'{"Metric":26} {"V6.6":>12} {"V6.7":>12} {"Delta":>12}')
    for k in ('coverage','precision','fine_f1','complete_frames','closed_routed',
              'failed_frames','missing_frames','repeat_ratio','length_m','repeated_m',
              'edge_jaccard_mean','camera_changes','setup_seconds','planning_seconds','render_seconds'):
        x,y=old[k],new[k]
        if x is None or y is None:
            print(f'{k:26} {str(x):>12} {str(y):>12}')
        else:
            print(f'{k:26} {x:12.4f} {y:12.4f} {y-x:+12.4f}')
    regressions=sum(any(float(y[k])+1e-8<float(x[k]) for k in
                       ('coverage','precision','fine_f1','routed','closed_routed'))
                    for x,y in zip(aa,bb))
    quality=(same_camera and regressions==0 and new['failed_frames']==0
             and new['missing_frames']==0 and new['complete_frames']>=old['complete_frames']
             and new['closed_required']==old['closed_required']
             and new['closed_routed']>=old['closed_routed']
             and new['repeat_ratio']<=old['repeat_ratio']+1e-8)
    improved=(new['complete_frames']>old['complete_frames'] or
              any(new[k]>old[k]+1e-5 for k in ('coverage','precision','fine_f1')) or
              new['repeat_ratio']<old['repeat_ratio']-1e-5)
    targets=(new['precision'] is not None and new['precision']>=.92
             and new['fine_f1']>=.80 and new['complete_frames']==new['nonblank']
             and new['repeat_ratio']<=.07 and new['planning_seconds']<=200.)
    print('IDENTICAL CAMERA PLAN:',same_camera)
    print('REGRESSED FRAMES:',regressions)
    for k in ('shape_reroutes','shape_local_searches','shape_accepted','shape_cleaned',
              'shape_local_accepted','shape_adaptive_accepted','shape_completed','shape_rejected',
              'segment_search_calls','segment_search_seconds','search_backend'):
        if k in new:
            print(f'{k}: {new[k]}')
    print('QUALITY:', 'PASS' if quality else 'REVIEW REQUIRED')
    print('SHAPE:', 'IMPROVED' if improved else 'NO MEASURABLE IMPROVEMENT')
    print('STRETCH TARGETS:', 'MET' if targets else 'NOT YET MET')
    print('Compare source-aligned motion visually; quality metrics are not perceptual guarantees.')
    return quality


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline',type=Path,required=True)
    ap.add_argument('--candidate',type=Path,required=True)
    args=ap.parse_args()
    if not compare(args.baseline,args.candidate):
        raise SystemExit(2)
