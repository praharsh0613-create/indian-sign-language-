import subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
resume='--resume' in sys.argv
for name in ('bilstm','bigru','tcn','transformer'):
 if resume and (root/'checkpoints'/name/'selection.json').exists() and (root/'checkpoints'/name/'best.pt').exists():
  print(f'{name}: completed checkpoint found; skipping',flush=True); continue
 result=subprocess.run([sys.executable,str(root/'training'/f'train_{name}.py'),*sys.argv[1:]])
 if result.returncode:
  finished=(root/'checkpoints'/name/'selection.json').exists() and (root/'checkpoints'/name/'best.pt').exists()
  if not (resume and finished): raise SystemExit(result.returncode)
  print(f'{name}: training artifacts were saved before the worker exited',flush=True)
