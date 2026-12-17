"""Kopya ve çok benzer görüntü taraması (bölmeden önce).
Kullanım: python -m on_isleme.kopya_tara <mat klasörü> <çıktı klasörü>
Kurallar: SHA-256 ile birebir kopya; 64 bit pHash, Hamming <= 6 ise piksel korelasyonu;
korelasyon >= 0.98 ise gözle kontrol. Ek güvenlik: bütün çiftlerin 64x64 korelasyonu."""
import csv, hashlib, re, sys
from pathlib import Path
import h5py, numpy as np
from PIL import Image
from scipy.fft import dctn

N, HAM, KOR = 3064, 6, 0.98
mat, cikti = Path(sys.argv[1]), Path(sys.argv[2]); cikti.mkdir(parents=True, exist_ok=True)

def kucult(x, n):
    return np.asarray(Image.fromarray(x.astype(np.float32)).resize((n, n), Image.Resampling.LANCZOS if n > 64 else Image.Resampling.BOX), np.float32)
def norm(x):
    x = x.reshape(len(x), -1).astype(np.float32); x = x - x.mean(1, keepdims=True)
    return x / np.linalg.norm(x, axis=1, keepdims=True)

kayit, i64, i256, ph = [], [], [], []
for i in range(1, N + 1):
    with h5py.File(mat / f"{i}.mat") as f:
        c = f["cjdata"]; im = c["image"][()]
        pid = "".join(map(chr, c["PID"][()].ravel())).strip(); et = int(c["label"][()].item())
    sha = hashlib.sha256(str(im.shape).encode() + im.tobytes()).hexdigest()
    a, b = np.percentile(im, [1, 99]); x = np.clip((im.astype(np.float32) - a) / max(b - a, 1), 0, 1)
    d = dctn(kucult(x, 32), norm="ortho")[:8, :8].ravel(); ph.append(d > np.median(d[1:]))
    i64.append(kucult(x, 64)); i256.append(kucult(x, 256))
    kayit.append(dict(goruntu=i, sinif=et, hasta_no=pid, kok=re.sub(r"(?<=\d)[A-Za-z]+$", "", pid), boyut=im.shape[0], sha256=sha))
with open(cikti / "envanter.csv", "w", newline="") as f:
    w = csv.DictWriter(f, kayit[0]); w.writeheader(); w.writerows(kayit)

sha = {}
for k in kayit: sha.setdefault(k["sha256"], []).append(k["goruntu"])
birebir = [v for v in sha.values() if len(v) > 1]
p = np.array(ph, np.int32); ham = 64 - (p @ p.T + (1 - p) @ (1 - p).T)
k64 = norm(np.array(i64)); k64 = k64 @ k64.T
g = norm(np.array(i256)); ust = np.triu(np.ones((N, N), bool), 1)
aday = ust & ((ham <= HAM) | (k64 >= KOR))
satir = []
for a, b in zip(*np.where(aday)):
    r = float(g[a] @ g[b]); A, B = kayit[a], kayit[b]
    iliski = "ayni_hasta" if A["hasta_no"] == B["hasta_no"] else "ayni_kok" if A["kok"] == B["kok"] else "farkli_hasta"
    satir.append(dict(a=A["goruntu"], b=B["goruntu"], hamming=int(ham[a, b]), kor256=round(r, 4), kor64=round(float(k64[a, b]), 4),
                      iliski=iliski, hasta_a=A["hasta_no"], hasta_b=B["hasta_no"], sinif_a=A["sinif"], sinif_b=B["sinif"]))
satir.sort(key=lambda s: -s["kor256"])
with open(cikti / "benzer_ciftler.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["a", "b", "hamming", "kor256", "kor64", "iliski", "hasta_a", "hasta_b", "sinif_a", "sinif_b"]); w.writeheader(); w.writerows(satir)
print("birebir kopya grubu:", len(birebir), birebir[:10])
for ad, kos in (("pHash<=6", lambda s: s["hamming"] <= HAM), ("pHash<=6 ve kor>=0.98", lambda s: s["hamming"] <= HAM and s["kor256"] >= KOR), ("kor256>=0.98 (tum aday)", lambda s: s["kor256"] >= KOR)):
    print(ad, {t: sum(kos(s) and s["iliski"] == t for s in satir) for t in ("ayni_hasta", "ayni_kok", "farkli_hasta")})
kok = np.array([k["kok"] for k in kayit]); fark = ust & (kok[:, None] != kok[None, :])
tum = g @ g.T; tum[~fark] = -1
print("farkli hastalar arasinda en yuksek 256x256 korelasyonlar (butun ciftler):")
for j in np.argsort(tum, axis=None)[::-1][:15]:
    a, b = divmod(int(j), N); A, B = kayit[a], kayit[b]
    print(f"  {A['goruntu']}-{B['goruntu']} kor={tum[a,b]:.4f} ham={ham[a,b]} {A['hasta_no']}/{B['hasta_no']} sinif {A['sinif']}/{B['sinif']}")
