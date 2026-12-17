"""Sızıntı testi: hata varsa durur (çıkış kodu 1). Eğitim betikleri de denetle() işlevini çağırır."""
import collections as C, csv, sys
from pathlib import Path

def denetle(satirlar, beklenen=3064):
    ids = [s["goruntu"] for s in satirlar]
    assert len(ids) == len(set(ids)) == beklenen, "eksik ya da yinelenen görüntü"
    for r in range(1, 6):
        for alan in ("hasta_grubu", "hasta_no"):
            yer = C.defaultdict(set)
            for s in satirlar: yer[s[alan]].add(s[f"tur{r}"])
            kotu = [k for k, v in yer.items() if len(v) > 1]
            assert not kotu, f"SIZINTI tur{r} {alan}: {kotu[:5]}"
        for p in ("egitim", "dogrulama", "test"):
            assert {s["sinif"] for s in satirlar if s[f"tur{r}"] == p} == {"1", "2", "3"}, f"tur{r} {p}: eksik sınıf"
    for s in satirlar:
        assert sum(s[f"tur{r}"] == "test" for r in range(1, 6)) == 1, "her görüntü tam bir kez test olmalı"
        assert sum(s[f"tur{r}"] == "dogrulama" for r in range(1, 6)) == 1

if __name__ == "__main__":
    s = list(csv.DictReader(open(Path(sys.argv[1]) / "bolmeler.csv"))); denetle(s); print("sizinti testi GECTI")
    # testin kendisi çalışıyor mu: bilerek sızıntı ekle
    b = [dict(x) for x in s]; i = next(i for i, x in enumerate(b) if x["tur1"] == "test"); b[i]["tur1"] = "egitim"
    try: denetle(b)
    except AssertionError as e: print("bilerek eklenen sizinti yakalandi:", e)
    else: sys.exit("test sızıntıyı yakalamadı")
