import os
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
MAT = Path(os.getenv("TUMOR_MAT", KOK / "data/mat"))
ENVANTER = KOK / "sonuclar/envanter.csv"
BOLME = KOK / "sonuclar/bolmeler.csv"
CIKTI = KOK / "kosular/v2"
KATLAR = (1, 2, 3, 4, 5)
TOHUMLAR = (42, 1337, 2026)
SINIFLAR = ("Menenjiyom", "Gliom", "Hipofiz")
PARAMETRE = dict(sig=421603, derin=1205923, genis_sig=1208403,
                 uc_uzman=1203852, uc_dal_kontrol=1203657)
BATCH, EPOCH, LR, WD = 32, 80, 0.001, 0.0001
# Yalnız raporlama içindir, eğitimi ve epoch seçimini etkilemez.
OVERFIT_ARALIK, OVERFIT_HAFIF, OVERFIT_BELIRGIN = 20, 0.05, 0.10
