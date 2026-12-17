"""Hasta bazlı bölme, görüntü normalizasyonu, önbellek ve veri yükleme."""

import csv
import hashlib
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from .augmentation import artirma
from .ayarlar import BATCH, BOLME, ENVANTER, KATLAR, KOK, MAT

PARCALAR = ("egitim", "dogrulama", "test")


def oku(yol):
    with yol.open(newline="") as f:
        return list(csv.DictReader(f))


def beklenen_bolum(kat, tur):
    return "test" if kat == tur else "dogrulama" if kat == tur % len(KATLAR) + 1 else "egitim"


def denetle(rows):
    """Bölme satırlarını envanterle birleştir. Sızıntı veya uyuşmazlıkta dur."""
    env = oku(ENVANTER)
    if len(rows) != 3064 or len({r["goruntu"] for r in rows}) != 3064:
        raise ValueError("Eksik veya yinelenen görüntü")
    yer, birlesik = {}, []
    for r, e in zip(rows, env, strict=True):
        if any(r[k] != e[k] for k in ("goruntu", "sinif", "hasta_no")) or r["hasta_grubu"] != e["kok"]:
            raise ValueError("Envanter ile uyuşmuyor")
        bolumler = tuple(r[f"tur{t}"] for t in KATLAR)
        for k in ("hasta_grubu", "hasta_no"):
            v = (bolumler, r["sinif"])
            if yer.setdefault((k, r[k]), v) != v:
                raise ValueError("Hasta sızıntısı veya tutarsız etiket")
        if bolumler != tuple(beklenen_bolum(int(r["kat"]), t) for t in KATLAR):
            raise ValueError("Tur sütunları kat numarasıyla uyuşmuyor")
        birlesik.append({**e, "kat": int(r["kat"]), **{f"tur{t}": r[f"tur{t}"] for t in KATLAR}})
    sinirlar = {"1": (141, 142), "2": (284, 286), "3": (185, 187)}
    for (_, c), n in Counter((r["kat"], r["sinif"]) for r in birlesik).items():
        if not sinirlar[c][0] <= n <= sinirlar[c][1]:
            raise ValueError("Sınıf dağılımı bozuk")
    return birlesik


def bolmeler():
    return denetle(oku(BOLME))


def kat_olustur():
    """Her hasta grubunu tek katta tut ve aynı katları tüm modeller için kaydet."""
    env = oku(ENVANTER)
    y = np.array([int(e["sinif"]) for e in env])
    g = np.array([e["kok"] for e in env])
    kat = np.zeros(len(env), int)
    for k, (_, t) in enumerate(
        StratifiedGroupKFold(len(KATLAR), shuffle=True, random_state=42).split(y, y, g), 1
    ):
        kat[t] = k
    with BOLME.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["goruntu", "sinif", "hasta_no", "hasta_grubu", "kat"] + [f"tur{r}" for r in KATLAR])
        for e, k in zip(env, kat):
            w.writerow(
                [e["goruntu"], e["sinif"], e["hasta_no"], e["kok"], k]
                + [beklenen_bolum(k, r) for r in KATLAR]
            )


def parca(ad, kat, hizli=False):
    if ad not in PARCALAR or kat not in KATLAR:
        raise ValueError((ad, kat))
    rows = [dict(r, sira=i) for i, r in enumerate(bolmeler()) if r[f"tur{kat}"] == ad]
    if hizli:
        # Her sınıftan farklı hasta grupları seç.
        secim = {}
        for r in rows:
            secim.setdefault(r["kok"], r)
        rows = [
            r
            for c in "123"
            for r in [v for v in secim.values() if v["sinif"] == c][: 12 if ad == "egitim" else 4]
        ]
    return rows


def oku_mat(r):
    with h5py.File(MAT / (r["goruntu"] + ".mat")) as f:
        c = f["cjdata"]
        x = c["image"][()]
        pid = "".join(map(chr, c["PID"][()].ravel())).strip()
        if (
            pid != r["hasta_no"]
            or int(c["label"][()].item()) != int(r["sinif"])
            or hashlib.sha256(str(x.shape).encode() + x.tobytes()).hexdigest() != r["sha256"]
        ):
            raise ValueError(f"MAT dosyası değişmiş: {r['goruntu']}")
    lo, hi = np.percentile(x, [1, 99])
    if not hi > lo:
        raise ValueError("Geçersiz yoğunluk aralığı")
    # MATLAB v7.3 eksen sırası. Maske de aynı şekilde çevrilir.
    x = np.clip((x.T.astype("float32") - float(lo)) / float(hi - lo), 0, 1)
    return np.clip(np.asarray(Image.fromarray(x).resize((128, 128), Image.Resampling.LANCZOS)), 0, 1)


def maske(r):
    with h5py.File(MAT / (r["goruntu"] + ".mat")) as f:
        return f["cjdata/tumorMask"][()].T > 0


def onbellek():
    """Tüm görüntülerin kırpılıp küçültülmüş hâli, envanter sırasıyla. Veriden öğrenilen istatistik içermez."""
    rows = bolmeler()
    anahtar = hashlib.sha256(
        ENVANTER.read_bytes() + Path(__file__).read_bytes() + str(MAT).encode()
    ).hexdigest()[:16]
    yol = KOK / "onbellek" / f"{anahtar}.npy"
    if not yol.exists():
        yol.parent.mkdir(exist_ok=True)
        gecici = yol.with_suffix(f".{os.getpid()}.npy")
        np.save(gecici, np.stack([oku_mat(r) for r in rows]))
        gecici.replace(yol)
    return np.load(yol, mmap_mode="r")


@lru_cache(maxsize=4)
def veri(ad, kat, hizli=False):
    rows = parca(ad, kat, hizli)
    x = onbellek()[[r["sira"] for r in rows]]
    y = np.array([int(r["sinif"]) - 1 for r in rows])
    if x.shape != (len(y), 128, 128) or not np.isfinite(x).all():
        raise ValueError("Önbellek hatası")
    x.setflags(write=False)
    return x, y, rows


def yukle(ad, kat, hizli, istatistik, tohum, artir=True):
    """Karıştırma ve artırma yalnız eğitim bölümünde, o da artir=False verilmediyse uygulanır."""
    import torch

    x, y, _ = veri(ad, kat, hizli)
    ort, std = istatistik
    egitim = ad == "egitim" and artir
    donusum = artirma(tohum) if egitim else None

    class Kesitler(torch.utils.data.Dataset):
        def __len__(self):
            return len(y)

        def __getitem__(self, i):
            im = x[i]
            if donusum:
                im = donusum(image=im)["image"]
            return torch.from_numpy(((im - ort) / std)[None]), int(y[i])

    return torch.utils.data.DataLoader(
        Kesitler(),
        batch_size=BATCH,
        shuffle=egitim,
        generator=torch.Generator().manual_seed(tohum),
        num_workers=0,
    )
