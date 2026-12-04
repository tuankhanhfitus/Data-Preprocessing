"""Execute all notebooks in order, fail on the first error; save real outputs."""
import argparse, os, sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--no-save',action='store_true');p.add_argument('--only',nargs='*');args=p.parse_args()
if args.smoke:
    os.environ['DP_SMOKE']='1'
    if not args.no_save: p.error('Smoke data must never be written to final notebooks. Use --no-save.')
else: os.environ.pop('DP_SMOKE',None)
# Keep BLAS/Numba threads bounded on laptops and CI.
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[key]='2'
files=sorted((ROOT/'book').glob('*.ipynb'))
if args.only: files=[f for f in files if any(f.name.startswith(x) for x in args.only)]
for f in files:
    print(f'Executing {f.name}',flush=True)
    nb=nbformat.read(f,as_version=4)
    NotebookClient(nb,timeout=3600,kernel_name='python3',resources={'metadata':{'path':str(f.parent)}},allow_errors=False).execute()
    if not args.no_save: nbformat.write(nb,f)
print('Notebook execution finished.',flush=True)
