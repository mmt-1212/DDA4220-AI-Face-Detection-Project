from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / "cache"
OUT = ROOT.parents[1] / "output" / "ablation_rerun_20261211"
