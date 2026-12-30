import subprocess,sys
from pathlib import Path
raise SystemExit(subprocess.call([sys.executable,str(Path(__file__).with_name('train_model.py')),'--model','transformer',*sys.argv[1:]]))
