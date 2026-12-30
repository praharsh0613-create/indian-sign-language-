from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
SOURCE_DATASET = Path(os.environ.get("ISL_SOURCE_DATASET", str(ROOT / "source_dataset"))).expanduser()
SEED = 2026
FEATURE_DIM = 258
FEATURES_PER_FRAME = FEATURE_DIM
NUM_FRAMES = 30
MAX_EPOCHS = 100
PATIENCE = 12
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
