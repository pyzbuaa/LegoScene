"""Overlay calibrated convex corridors on collected upstairs/downstairs RGB-D videos."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from legoscene.navigation.spatial.visualization import annotate

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True)
    parser.add_argument('--output',required=True,help='New directory for annotated copies')
    parser.add_argument('--task',action='append',choices=('upstairs','downstairs'))
    args=parser.parse_args()
    manifest=annotate(args.dataset,args.output,tasks=args.task or ('upstairs','downstairs'))
    print(json.dumps(manifest,indent=2,ensure_ascii=False))
