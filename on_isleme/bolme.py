"""Önerideki hasta bazlı 5 kat. Tur r: test = kat r, doğrulama = kat r+1, eğitim = kalan üç kat."""
import csv
from collections import Counter
from .ayarlar import ENVANTER, BOLME, KATLAR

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


if __name__ == "__main__":
    rows = bolmeler()
    for t in KATLAR:
        for p in PARCALAR:
            a = [r for r in rows if r[f"tur{t}"] == p]
            print("tur", t, p, len(a), "kesit", len({r["kok"] for r in a}), "grup",
                  dict(sorted(Counter(r["sinif"] for r in a).items())))
