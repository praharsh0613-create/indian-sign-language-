import subprocess,sys
from pathlib import Path
raise SystemExit(subprocess.call([sys.executable,str(Path(__file__).with_name('train_model.py')),'--model','tcn',*sys.argv[1:]]))
