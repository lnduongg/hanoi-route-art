"""V6.8 acceptance: compare source-aligned frames, camera plans and runtime."""
import argparse
import json
from pathlib import Path
from compare_v65 import read


QUALITY_KEYS = ('coverage', 'precision', 'fine_f1', 'routed', 'closed_routed')


def aligned(a, b):
    return bool(a) and len(a) == len(b) and all(
        int(x['frame']) == int(y['frame'])
        and abs(float(x['timestamp'])-float(y['timestamp'])) <= 1e-6
        and x['region'] == y['region']
        and int(x['contours']) == int(y['contours'])
        and int(x['closed_required']) == int(y['closed_required'])
        for x, y in zip(a, b))


def camera_plan(p):
    return [(x['start_frame'], x['end_frame'], x['region'], x['camera'])
            for x in json.loads((p/'plan.json').read_text(encoding='utf8'))]


def ratio(m):
    return m['repeated_m']/max(m['length_m'], 1e-9)


def compare(baseline, candidate, performance_baseline=None):
    old, aa = read(baseline)
    new, bb = read(candidate)
    if not aligned(aa, bb):
        raise ValueError('Use identical source video, graph, start, duration and FPS')
    same_camera = camera_plan(baseline) == camera_plan(candidate)
    old['repeat_ratio'], new['repeat_ratio'] = ratio(old), ratio(new)
    print(f'{"Metric":28} {"V6.7":>12} {"V6.8":>12} {"Delta":>12}')
    for k in ('coverage', 'precision', 'fine_f1', 'complete_frames', 'closed_routed',
              'failed_frames', 'missing_frames', 'repeat_ratio', 'length_m', 'repeated_m',
              'edge_jaccard_mean', 'camera_changes', 'setup_seconds',
              'planning_seconds', 'render_seconds'):
        x, y = old[k], new[k]
        if x is None or y is None:
            print(f'{k:28} {str(x):>12} {str(y):>12}')
        else:
            print(f'{k:28} {x:12.4f} {y:12.4f} {y-x:+12.4f}')
    regressions = [
        (int(x['frame']), [k for k in QUALITY_KEYS if float(y[k])+1e-8<float(x[k])])
        for x, y in zip(aa, bb)
        if any(float(y[k])+1e-8<float(x[k]) for k in QUALITY_KEYS)
    ]
    recovered = [int(y['frame']) for x, y in zip(aa, bb)
                 if int(x['routed']) < int(x['contours'])
                 and int(y['routed']) == int(y['contours'])]
    incomplete = [int(y['frame']) for y in bb if int(y['routed']) < int(y['contours'])]
    temporal_ok = (old['edge_jaccard_mean'] is None or
                   (new['edge_jaccard_mean'] is not None and
                    new['edge_jaccard_mean'] + .01 >= old['edge_jaccard_mean']))
    passed = (same_camera and not regressions and temporal_ok
              and bool(new['nonblank']) and new['quality_passed']
              and new['failed_frames'] == 0 and new['missing_frames'] == 0
              and new['complete_frames'] >= old['complete_frames']
              and new['closed_required'] == old['closed_required']
              and new['closed_routed'] >= old['closed_routed']
              and new['repeat_ratio'] <= old['repeat_ratio'] + 1e-8)
    speed = old['planning_seconds']/max(new['planning_seconds'], 1e-9)
    print('IDENTICAL CAMERA PLAN:', same_camera)
    print('REGRESSED FRAMES:', len(regressions))
    for i, fields in regressions:
        print('  frame', i, ':', ', '.join(fields))
    print('RECOVERED FRAMES:', recovered)
    print('INCOMPLETE FRAMES:', incomplete)
    print('TEMPORAL GUARD:', 'PASS' if temporal_ok else 'REVIEW REQUIRED')
    for k, v in new.items():
        if k.startswith(('shape_', 'recovery_', 'dp_')) or k in (
                'segment_search_calls', 'segment_search_seconds', 'search_backend'):
            print(f'{k}: {v}')
    print(f'Planning speed vs V6.7: {speed:.2f}x')
    if performance_baseline is not None:
        perf, cc = read(performance_baseline)
        if not aligned(cc, bb) or camera_plan(performance_baseline) != camera_plan(candidate):
            raise ValueError('V6.6 performance baseline must use the same frames and camera plan')
        print(f'Planning speed vs V6.6: {perf["planning_seconds"]/max(new["planning_seconds"],1e-9):.2f}x')
    targets = (new['coverage'] is not None and new['coverage'] >= .985
               and new['precision'] >= .90 and new['fine_f1'] >= .78
               and new['complete_frames'] == new['nonblank']
               and new['repeat_ratio'] <= .08 and new['planning_seconds'] <= 170.)
    print('QUALITY:', 'PASS' if passed else 'REVIEW REQUIRED')
    print('PERFORMANCE:', 'FASTER' if speed > 1. else 'NO SPEEDUP')
    print('STRETCH TARGETS:', 'MET' if targets else 'NOT YET MET')
    print('Inspect source-aligned motion visually; overlap is not a perceptual guarantee.')
    return passed


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline', type=Path, required=True)
    ap.add_argument('--candidate', type=Path, required=True)
    ap.add_argument('--performance-baseline', type=Path)
    args = ap.parse_args()
    if not compare(args.baseline, args.candidate, args.performance_baseline):
        raise SystemExit(2)
