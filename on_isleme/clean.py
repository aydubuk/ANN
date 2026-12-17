"""Envanter ve kopya kontrolü. --kayma ek olarak hizalanmış çiftleri denetler."""

import argparse
import csv
import hashlib
import re

import h5py
import numpy as np
from PIL import Image
from scipy import fft
from scipy.fft import dctn

from .ayarlar import BOLME, ENVANTER, MAT
from .veri import bolmeler, kat_olustur

N, HAM, KOR = 3064, 6, 0.98


def kucult(x, n):
    return np.asarray(
        Image.fromarray(x.astype(np.float32)).resize(
            (n, n), Image.Resampling.LANCZOS if n > 64 else Image.Resampling.BOX
        ),
        np.float32,
    )


def norm(x):
    x = x.reshape(len(x), -1).astype(np.float32)
    x = x - x.mean(1, keepdims=True)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def kopya_tara(mat, cikti):
    """Dosyaları doğrula, SHA-256, pHash ve piksel korelasyonlarını karşılaştır."""
    cikti.mkdir(parents=True, exist_ok=True)
    kayit, i64, i256, ph = [], [], [], []
    for i in range(1, N + 1):
        with h5py.File(mat / f"{i}.mat") as f:
            c = f["cjdata"]
            im = c["image"][()]
            pid = "".join(map(chr, c["PID"][()].ravel())).strip()
            et = int(c["label"][()].item())
        sha = hashlib.sha256(str(im.shape).encode() + im.tobytes()).hexdigest()
        a, b = np.percentile(im, [1, 99])
        x = np.clip((im.astype(np.float32) - a) / max(b - a, 1), 0, 1)
        d = dctn(kucult(x, 32), norm="ortho")[:8, :8].ravel()
        ph.append(d > np.median(d[1:]))
        i64.append(kucult(x, 64))
        i256.append(kucult(x, 256))
        kayit.append(
            dict(
                goruntu=i,
                sinif=et,
                hasta_no=pid,
                kok=re.sub(r"(?<=\d)[A-Za-z]+$", "", pid),
                boyut=im.shape[0],
                sha256=sha,
            )
        )
    with open(cikti / "envanter.csv", "w", newline="") as f:
        w = csv.DictWriter(f, kayit[0])
        w.writeheader()
        w.writerows(kayit)

    sha = {}
    for k in kayit:
        sha.setdefault(k["sha256"], []).append(k["goruntu"])
    birebir = [v for v in sha.values() if len(v) > 1]
    p = np.array(ph, np.int32)
    ham = 64 - (p @ p.T + (1 - p) @ (1 - p).T)
    k64 = norm(np.array(i64))
    k64 = k64 @ k64.T
    g = norm(np.array(i256))
    ust = np.triu(np.ones((N, N), bool), 1)
    aday = ust & ((ham <= HAM) | (k64 >= KOR))
    satir = []
    for a, b in zip(*np.where(aday)):
        r = float(g[a] @ g[b])
        A, B = kayit[a], kayit[b]
        iliski = (
            "ayni_hasta"
            if A["hasta_no"] == B["hasta_no"]
            else "ayni_kok"
            if A["kok"] == B["kok"]
            else "farkli_hasta"
        )
        satir.append(
            dict(
                a=A["goruntu"],
                b=B["goruntu"],
                hamming=int(ham[a, b]),
                kor256=round(r, 4),
                kor64=round(float(k64[a, b]), 4),
                iliski=iliski,
                hasta_a=A["hasta_no"],
                hasta_b=B["hasta_no"],
                sinif_a=A["sinif"],
                sinif_b=B["sinif"],
            )
        )
    satir.sort(key=lambda s: -s["kor256"])
    with open(cikti / "benzer_ciftler.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f,
            [
                "a",
                "b",
                "hamming",
                "kor256",
                "kor64",
                "iliski",
                "hasta_a",
                "hasta_b",
                "sinif_a",
                "sinif_b",
            ],
        )
        w.writeheader()
        w.writerows(satir)
    print("birebir kopya grubu:", len(birebir), birebir[:10])
    for ad, kos in (
        ("pHash<=6", lambda s: s["hamming"] <= HAM),
        ("pHash<=6 ve kor>=0.98", lambda s: s["hamming"] <= HAM and s["kor256"] >= KOR),
        ("kor256>=0.98 (tum aday)", lambda s: s["kor256"] >= KOR),
    ):
        print(
            ad,
            {
                t: sum(kos(s) and s["iliski"] == t for s in satir)
                for t in ("ayni_hasta", "ayni_kok", "farkli_hasta")
            },
        )
    kok = np.array([k["kok"] for k in kayit])
    fark = ust & (kok[:, None] != kok[None, :])
    tum = g @ g.T
    tum[~fark] = -1
    print(f"Farklı gruplar arasında en yüksek korelasyon: {tum.max():.4f}")


def kayma_tara(mat, cikti):
    """64, 256 ve tam çözünürlükte kaydırılmış çiftleri ve 600 pozitif kontrolü tara."""
    E1, E2, E3 = 0.80, 0.90, 0.98
    with (cikti / "envanter.csv").open() as f:
        env = list(csv.DictReader(f))
    kok = np.array([e["kok"] for e in env])
    pid = np.array([e["hasta_no"] for e in env])

    def boyut(x, n, y=Image.Resampling.BOX):
        return np.asarray(Image.fromarray(np.asarray(x, np.float32)).resize((n, n), y), np.float32)

    def oku(i):
        with h5py.File(mat / f"{i}.mat") as f:
            im = f["cjdata"]["image"][()].astype(np.float32)
        a, b = np.percentile(im, [1, 99])
        im = np.clip((im - a) / max(b - a, 1), 0, 1)
        return (im if im.shape[0] == 512 else boyut(im, 512, Image.Resampling.BICUBIC)).astype(
            np.float16
        )

    def F(x, n):
        x = boyut(x, n)
        x = x - x.mean()
        return fft.rfft2(x / np.sqrt((x**2).sum())).astype(np.complex64)

    def tepe(A, B, n):
        x = fft.irfft2(A * np.conj(B), s=(n, n))
        k = np.unravel_index(x.argmax(), x.shape)
        return float(x.max()), [int((v + n // 2) % n - n // 2) for v in k]

    def ortusme(a, b, dy, dx):
        H, W = a.shape
        p = a[max(dy, 0) : H + min(dy, 0), max(dx, 0) : W + min(dx, 0)]
        q = b[max(-dy, 0) : H - max(dy, 0), max(-dx, 0) : W - max(dx, 0)]
        p = p.astype(np.float32).ravel()
        q = q.astype(np.float32).ravel()
        p = p - p.mean()
        q = q - q.mean()
        return float(p @ q / np.sqrt((p @ p) * (q @ q) + 1e-9))

    def tam(a, b, k):
        return max(
            (
                (ortusme(a, b, 2 * k[0] + i, 2 * k[1] + j), 2 * k[0] + i, 2 * k[1] + j)
                for i in (-1, 0, 1)
                for j in (-1, 0, 1)
            )
        )

    ham = [oku(i) for i in range(1, N + 1)]
    F64 = np.array([F(x, 64) for x in ham])
    F256 = np.array([F(x, 256) for x in ham])
    rng = np.random.default_rng(7)
    gecen = [0, 0, 0]
    en = []
    sec = rng.choice(N, 600, False)
    for i in sec:
        x = ham[i]
        dy, dx = map(int, rng.integers(-24, 25, 2))
        z = np.zeros_like(x)
        z[max(dy, 0) : 512 + min(dy, 0), max(dx, 0) : 512 + min(dx, 0)] = x[
            max(-dy, 0) : 512 - max(dy, 0), max(-dx, 0) : 512 - max(dx, 0)
        ]
        a = tepe(F64[i], F(z, 64), 64)[0] >= E1
        t, k = tepe(F256[i], F(z, 256), 256)
        c = tam(x, z, k)[0]
        en.append(c)
        gecen[0] += a
        gecen[1] += a and t >= E2
        gecen[2] += a and t >= E2 and c >= E3
    print(
        f"pozitif kontrol (600 kaydirilmis kopya, +-24 piksel): asama1 {gecen[0]}, asama2 {gecen[1]}, sonunda yakalanan {gecen[2]}",
        flush=True,
    )

    n1, aday = 0, []
    for a in range(N - 1):
        t = (
            fft.irfft2(F64[a + 1 :] * np.conj(F64[a]), s=(64, 64), workers=-1)
            .reshape(N - 1 - a, -1)
            .max(1)
        )
        js = a + 1 + np.where(t >= E1)[0]
        n1 += len(js)
        for s in range(0, len(js), 64):
            x = fft.irfft2(F256[a] * np.conj(F256[js[s : s + 64]]), s=(256, 256), workers=-1).reshape(
                len(js[s : s + 64]), -1
            )
            for j, m, v in zip(js[s : s + 64], x.argmax(1), x.max(1)):
                if v >= E2:
                    aday.append(
                        (a, int(j), float(v), [int((q + 128) % 256 - 128) for q in divmod(int(m), 256)])
                    )
    print("asama1 gecen cift", n1, "| asama2 gecen cift", len(aday), flush=True)
    satir = []
    for a, b, v, k in aday:
        c, dy, dx = tam(ham[a], ham[b], k)
        il = "ayni_hasta" if pid[a] == pid[b] else "ayni_kok" if kok[a] == kok[b] else "farkli_hasta"
        satir.append(
            dict(
                a=a + 1,
                b=b + 1,
                kor_tam=round(c, 4),
                kayma=f"{dy},{dx}",
                tepe256=round(v, 4),
                iliski=il,
                hasta_a=pid[a],
                hasta_b=pid[b],
                sinif_a=env[a]["sinif"],
                sinif_b=env[b]["sinif"],
            )
        )
    satir.sort(key=lambda s: -s["kor_tam"])
    with open(cikti / "kaymali_ciftler.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f,
            [
                "a",
                "b",
                "kor_tam",
                "kayma",
                "tepe256",
                "iliski",
                "hasta_a",
                "hasta_b",
                "sinif_a",
                "sinif_b",
            ],
        )
        w.writeheader()
        w.writerows(satir)
    for il in ("farkli_hasta", "ayni_kok", "ayni_hasta"):
        s = [x for x in satir if x["iliski"] == il]
        print(il, "aday", len(s), ">=0.98:", sum(x["kor_tam"] >= E3 for x in s))


def hazirla(kayma=False):
    if not (MAT / "1.mat").is_file():
        raise SystemExit(f"Missing 1.mat in {MAT}. See README.md for data setup.")
    if BOLME.exists() and not ENVANTER.exists():
        raise SystemExit("Incomplete local metadata. Move sonuclar/ aside and retry.")
    if not ENVANTER.exists():
        kopya_tara(MAT, ENVANTER.parent)
    if kayma:
        kayma_tara(MAT, ENVANTER.parent)
    if not BOLME.exists():
        kat_olustur()
    rows = bolmeler()
    if (
        hashlib.sha256(BOLME.read_bytes()).hexdigest()
        != "285fb7f305a2501770ecb94c23c4c07f39bb71e89eebd375f8f3434f3dd8a6de"
    ):
        raise SystemExit("Unexpected fold assignments. Check dataset and package versions.")
    print(f"Verified {len(rows)} slices and {len(set(r['kok'] for r in rows))} patient groups.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kayma", action="store_true", help="Kaydırılmış kopyaları da tara")
    hazirla(parser.parse_args().kayma)
