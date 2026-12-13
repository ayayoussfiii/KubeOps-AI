"""Generate logs, then run the whole pipeline."""
import os
import subprocess
import sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
subprocess.run([sys.executable, "data/make_logs.py"], check=True)
subprocess.run([sys.executable, "-m", "kubeops.pipeline"], check=True)
