# ============================================================
# RUN ALL — Ruleaza tot proiectul in ordine
# ============================================================
# Modifica NUM_EPOCHS in fiecare fisier inainte de rulare
# sau modifica direct constantele de mai jos
# ============================================================

import subprocess
import time
from pathlib import Path

BASE_DIR = Path("/home/jessica/face-mask-detection")

scripts = [
    ("Phase 1 Stage 1 — Unsupervised (Autoencoder)",
     BASE_DIR / "phase1/stage1_unsupervised/phase1_stage1_autoencoder.py"),
    ("Phase 1 Stage 2 — Supervised",
     BASE_DIR / "phase1/stage2_supervised/phase1_stage2_supervised.py"),
    ("Phase 2 Stage 1 — Fine-tuning Frozen",
     BASE_DIR / "phase2/stage1_frozen/phase2_stage1_frozen.py"),
    ("Phase 2 Stage 2 — Fine-tuning Unfrozen",
     BASE_DIR / "phase2/stage2_unfrozen/phase2_stage2_unfrozen.py"),
]

print("=" * 60)
print("RULARE COMPLETA PROIECT FACE MASK DETECTION")
print("=" * 60)

start_total = time.time()

for name, script in scripts:
    print(f"\n{'='*60}")
    print(f"INCEP: {name}")
    print(f"Script: {script}")
    print(f"{'='*60}")
    start = time.time()
    result = subprocess.run(["python3", str(script)], check=True)
    elapsed = time.time() - start
    print(f"\nFINALIZAT: {name} in {elapsed/60:.1f} minute")

total_elapsed = time.time() - start_total
print(f"\n{'='*60}")
print(f"TOT PROIECTUL COMPLET in {total_elapsed/60:.1f} minute!")
print(f"{'='*60}")
