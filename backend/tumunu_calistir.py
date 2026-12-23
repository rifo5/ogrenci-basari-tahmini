"""
Bütün deneyleri sırayla çalıştırır.

    python backend/tumunu_calistir.py        bütün işlemci çekirdekleri
    python backend/tumunu_calistir.py 4      en fazla 4 çekirdek (bilgisayar yavaşlamasın diye)
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
jobs = sys.argv[1] if len(sys.argv) > 1 else "-1"

steps = [["experiments.py", "tum", jobs], ["feature_selection.py", jobs], ["experiments.py", "secilmis", jobs],
         ["compare_sets.py", jobs]]
for kume in ("tum", "secilmis"):
    steps += [["ablation.py", kume, jobs], ["explain_experiments.py", kume, jobs]]
for s in steps:
    print("\n>>>", " ".join(s), flush=True)
    subprocess.run([sys.executable, str(HERE / s[0]), *s[1:]], check=True)
