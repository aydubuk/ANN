"""Hasta bazlı, sınıf dengeli 5 kat (tohum 42). Kullanım: python -m on_isleme.kat_olustur <sonuclar klasörü>
Grup = sondaki harf atılmış hasta numarası. Tur r: test = kat r, doğrulama = kat r+1, eğitim = kalan üç kat."""
import csv, sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

cikti = Path(sys.argv[1]); hedef = cikti / "bolmeler.csv"
if hedef.exists(): sys.exit(f"{hedef} zaten var; bölme bir kez oluşturulur, üzerine yazılmaz.")
env = list(csv.DictReader(open(cikti / "envanter.csv")))
y = np.array([int(e["sinif"]) for e in env]); g = np.array([e["kok"] for e in env]); kat = np.zeros(len(env), int)
for k, (_, t) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(y, y, g), 1): kat[t] = k
with open(hedef, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["goruntu", "sinif", "hasta_no", "hasta_grubu", "kat"] + [f"tur{r}" for r in range(1, 6)])
    for e, k in zip(env, kat):
        w.writerow([e["goruntu"], e["sinif"], e["hasta_no"], e["kok"], k] + ["test" if k == r else "dogrulama" if k == r % 5 + 1 else "egitim" for r in range(1, 6)])
