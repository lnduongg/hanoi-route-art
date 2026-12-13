"""Timestamp-aligned V6.5 / V6.6 quality and performance comparison."""
import argparse
from pathlib import Path
from compare_v65 import compare


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline',type=Path,required=True)
    ap.add_argument('--candidate',type=Path,required=True)
    args=ap.parse_args()
    if not compare(args.baseline,args.candidate,'V6.5','V6.6'):
        raise SystemExit(2)


if __name__=='__main__':
    main()
