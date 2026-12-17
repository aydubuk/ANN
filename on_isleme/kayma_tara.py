"""Ek tarama: kaydırılmış kopyalar. Bütün çiftler üç aşamadan geçer:
1) 64x64 çapraz korelasyon tepesi >= 0.80  2) 256x256 tepesi >= 0.90
3) tam çözünürlükte, en iyi kaymada, yalnız örtüşen bölgede korelasyon; >= 0.98 kopya adayıdır.
Aynı yoldan 600 yapay kaydırılmış kopya geçirilir (pozitif kontrol).
Kullanım: python -m on_isleme.kayma_tara <mat klasörü> <sonuclar klasörü>"""
import csv, sys
from pathlib import Path
import h5py, numpy as np
from PIL import Image
from scipy import fft

mat, cikti = Path(sys.argv[1]), Path(sys.argv[2]); N = 3064; E1, E2, E3 = .80, .90, .98
env = list(csv.DictReader(open(cikti / "envanter.csv")))
kok = np.array([e["kok"] for e in env]); pid = np.array([e["hasta_no"] for e in env])
def boyut(x, n, y=Image.Resampling.BOX): return np.asarray(Image.fromarray(np.asarray(x, np.float32)).resize((n, n), y), np.float32)
def oku(i):
    with h5py.File(mat / f"{i}.mat") as f: im = f["cjdata"]["image"][()].astype(np.float32)
    a, b = np.percentile(im, [1, 99]); im = np.clip((im - a) / max(b - a, 1), 0, 1)
    return (im if im.shape[0] == 512 else boyut(im, 512, Image.Resampling.BICUBIC)).astype(np.float16)
def F(x, n): x = boyut(x, n); x = x - x.mean(); return fft.rfft2(x / np.sqrt((x**2).sum())).astype(np.complex64)
def tepe(A, B, n):
    x = fft.irfft2(A * np.conj(B), s=(n, n)); k = np.unravel_index(x.argmax(), x.shape)
    return float(x.max()), [int((v + n // 2) % n - n // 2) for v in k]
def ortusme(a, b, dy, dx):
    H, W = a.shape; p = a[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)]; q = b[max(-dy, 0):H - max(dy, 0), max(-dx, 0):W - max(dx, 0)]
    p = p.astype(np.float32).ravel(); q = q.astype(np.float32).ravel(); p = p - p.mean(); q = q - q.mean()
    return float(p @ q / np.sqrt((p @ p) * (q @ q) + 1e-9))
def tam(a, b, k): return max(((ortusme(a, b, 2*k[0]+i, 2*k[1]+j), 2*k[0]+i, 2*k[1]+j) for i in (-1, 0, 1) for j in (-1, 0, 1)))

ham = [oku(i) for i in range(1, N + 1)]
F64 = np.array([F(x, 64) for x in ham]); F256 = np.array([F(x, 256) for x in ham])
rng = np.random.default_rng(7); gecen = [0, 0, 0]; en = []
sec = rng.choice(N, 600, False)
for i in sec:
    x = ham[i]; dy, dx = map(int, rng.integers(-24, 25, 2)); z = np.zeros_like(x)
    z[max(dy, 0):512 + min(dy, 0), max(dx, 0):512 + min(dx, 0)] = x[max(-dy, 0):512 - max(dy, 0), max(-dx, 0):512 - max(dx, 0)]
    a = tepe(F64[i], F(z, 64), 64)[0] >= E1; t, k = tepe(F256[i], F(z, 256), 256); c = tam(x, z, k)[0]; en.append(c)
    gecen[0] += a; gecen[1] += a and t >= E2; gecen[2] += a and t >= E2 and c >= E3
print(f"pozitif kontrol (600 kaydirilmis kopya, +-24 piksel): asama1 {gecen[0]}, asama2 {gecen[1]}, sonunda yakalanan {gecen[2]}", flush=True)

n1, aday = 0, []
for a in range(N - 1):
    t = fft.irfft2(F64[a + 1:] * np.conj(F64[a]), s=(64, 64), workers=-1).reshape(N - 1 - a, -1).max(1)
    js = a + 1 + np.where(t >= E1)[0]; n1 += len(js)
    for s in range(0, len(js), 64):
        x = fft.irfft2(F256[a] * np.conj(F256[js[s:s + 64]]), s=(256, 256), workers=-1).reshape(len(js[s:s + 64]), -1)
        for j, m, v in zip(js[s:s + 64], x.argmax(1), x.max(1)):
            if v >= E2: aday.append((a, int(j), float(v), [int((q + 128) % 256 - 128) for q in divmod(int(m), 256)]))
print("asama1 gecen cift", n1, "| asama2 gecen cift", len(aday), flush=True)
satir = []
for a, b, v, k in aday:
    c, dy, dx = tam(ham[a], ham[b], k)
    il = "ayni_hasta" if pid[a] == pid[b] else "ayni_kok" if kok[a] == kok[b] else "farkli_hasta"
    satir.append(dict(a=a + 1, b=b + 1, kor_tam=round(c, 4), kayma=f"{dy},{dx}", tepe256=round(v, 4), iliski=il, hasta_a=pid[a], hasta_b=pid[b], sinif_a=env[a]["sinif"], sinif_b=env[b]["sinif"]))
satir.sort(key=lambda s: -s["kor_tam"])
with open(cikti / "kaymali_ciftler.csv", "w", newline="") as f:
    w = csv.DictWriter(f, satir[0]); w.writeheader(); w.writerows(satir)
for il in ("farkli_hasta", "ayni_kok", "ayni_hasta"):
    s = [x for x in satir if x["iliski"] == il]; print(il, "aday", len(s), ">=0.98:", sum(x["kor_tam"] >= E3 for x in s))
    for x in s[:5]: print("  ", x["a"], x["b"], x["kor_tam"], "kayma", x["kayma"], x["hasta_a"], x["hasta_b"], "sinif", x["sinif_a"], x["sinif_b"])
