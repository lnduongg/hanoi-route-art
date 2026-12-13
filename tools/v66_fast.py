"""V6.6: certified narrow-corridor Dijkstra with V6.5 motion and quality guards."""
import json

import v65_motion as motion
from v62_video import main as video_main
from v63_global import GlobalCartography
from v66_search import CertifiedSearch


def configure(ap):
    original=motion.configure(ap)
    ap.add_argument('--corridor-factor',type=float,default=2.5,
                    help='Initial narrow radius in tolerance units (1-3)')
    ap.add_argument('--full-search',action='store_true',
                    help='Ablation: retain the original V6.5 segment solver')
    def factories(args):
        if not 1. <= args.corridor_factor <= 3.:
            ap.error('--corridor-factor must be between 1 and 3')
        result=original(args)
        search=None if args.full_search else CertifiedSearch(args.corridor_factor)
        motion.configure.memo.segments.search_fn=search
        configure.search=search
        configure.factor=args.corridor_factor
        return result
    return factories


def main():
    video_main(graph_name='Full Hanoi',default_output='output/v66',
               cartography_factory=GlobalCartography,configure=configure,version='V6.6')
    motion.report(version='V66')
    path=motion.configure.output/'metrics.json'
    m=json.loads(path.read_text(encoding='utf8'))
    search=configure.search
    m.update(search_backend='certified' if search else 'v65_full',
             corridor_factor=configure.factor if search else None)
    if search:
        m.update(search.diagnostics())
    path.write_text(json.dumps(m,indent=2),encoding='utf8')
    print('[V66 SEARCH]',search.diagnostics() if search else 'original V6.5 solver',flush=True)


if __name__=='__main__':
    main()
