import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from on_isleme.ayarlar import (
    BOLME,
    CIKTI,
    EPOCH,
    KATLAR,
    LR,
    OVERFIT_ARALIK,
    OVERFIT_BELIRGIN,
    OVERFIT_HAFIF,
    PARAMETRE,
    TOHUMLAR,
    WD,
)
from on_isleme.modeller.cnn import kayip_kur, model_kur
from on_isleme.veri import veri, yukle

CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"


def imza():
    kok = Path(__file__).resolve().parents[1]
    dosyalar = [
        kok / ad
        for ad in ("ayarlar.py", "veri.py", "augmentation.py", "modeller/cnn.py", "modeller/egitim.py")
    ]
    return hashlib.sha256(b"".join(p.read_bytes() for p in [BOLME, *dosyalar])).hexdigest()


def bir_epoch(model, loader, kriter, cihaz, optimizer=None):
    model.train(optimizer is not None)
    toplam, gercek, tahmin = 0.0, [], []
    with torch.set_grad_enabled(model.training):
        for x, y in loader:
            x, y = x.to(cihaz), y.to(cihaz)
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
            cikti = model(x)
            loss = kriter(cikti, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Sonlu olmayan kayıp")
            if optimizer:
                loss.backward()
                optimizer.step()
            toplam += loss.item() * len(y)
            gercek.extend(y.tolist())
            tahmin.extend(cikti[0].argmax(1).tolist())
    return toplam / len(gercek), float(f1_score(gercek, tahmin, average="macro"))


def overfit_kaydi(epoch, egitim, dogrulama, en_dusuk_kayip):
    """Artırmasız eğitim ve doğrulama (kayıp, macro-F1) çiftlerini karşılaştır."""
    fark = egitim[1] - dogrulama[1]
    durum = "belirgin" if fark >= OVERFIT_BELIRGIN else "hafif" if fark >= OVERFIT_HAFIF else "yok"
    return dict(
        epoch=epoch,
        egitim_f1=egitim[1],
        dogrulama_f1=dogrulama[1],
        fark=fark,
        egitim_kaybi=egitim[0],
        dogrulama_kaybi=dogrulama[0],
        kayip_artisi=dogrulama[0] / en_dusuk_kayip - 1,
        durum=durum,
    )


def kaydet(yol, veri):
    tmp = yol.with_suffix(".tmp")
    torch.save(veri, tmp)
    tmp.replace(yol)


def overfit_yaz(ad, tohum, kat, k):
    print(
        f"OVERFIT kat {kat} {ad} {tohum} | epoch {k['epoch']} | eğitim F1 {k['egitim_f1']:.3f} | "
        f"doğrulama F1 {k['dogrulama_f1']:.3f} | fark {k['fark']:+.3f} | "
        f"doğrulama kaybı en düşüğe göre {k['kayip_artisi']:+.0%} | {k['durum']}",
        flush=True,
    )


def kosu(ad, tohum, mod, kat=1):
    hizli = mod == "pilot"
    klasor = CIKTI / mod / f"kat{kat}" / ad / str(tohum)
    klasor.mkdir(parents=True, exist_ok=True)
    son, iyi = klasor / "son.pt", klasor / "en_iyi.pt"
    ayar = dict(model=ad, tohum=tohum, mod=mod, kat=kat, imza=imza())
    torch.manual_seed(tohum)
    model = model_kur(ad).to(CIHAZ)
    if sum(p.numel() for p in model.parameters()) != PARAMETRE[ad]:
        raise RuntimeError("Parametre sayısı tutmuyor")
    x, y, _ = veri("egitim", kat, hizli)
    ist = (float(x.mean(dtype=np.float64)), float(x.std(dtype=np.float64)))
    kriter = kayip_kur(np.bincount(y).tolist()).to(CIHAZ)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    gecmis, en_iyi, sabir = [], -1.0, 0
    if son.exists():
        s = torch.load(son, map_location="cpu", weights_only=True)
        if s["ayar"] != ayar or s["istatistik"] != ist:
            raise RuntimeError("Deney değişmiş, yeni çıktı sürümü seçin")
        model.load_state_dict(s["model"])
        optimizer.load_state_dict(s["optimizer"])
        gecmis, en_iyi, sabir = s["gecmis"], s["en_iyi"], s["sabir"]
    # Her epoch kendi tohumu ile başlar, kesintiden sonra aynı sıra korunur.
    for epoch in range(len(gecmis) + 1, (2 if hizli else EPOCH) + 1):
        if sabir >= 12:
            break
        basla = time.perf_counter()
        seed = tohum * 1000 + epoch
        torch.manual_seed(seed)
        train = yukle("egitim", kat, hizli, ist, seed)
        val = yukle("dogrulama", kat, hizli, ist, seed)
        tr, _ = bir_epoch(model, train, kriter, CIHAZ, optimizer)
        va, f1 = bir_epoch(model, val, kriter, CIHAZ)
        kayit = dict(
            epoch=epoch,
            egitim_kaybi=tr,
            dogrulama_kaybi=va,
            macro_f1=f1,
            lr=optimizer.param_groups[0]["lr"],
            saniye=time.perf_counter() - basla,
        )
        gecmis.append(kayit)
        if epoch % OVERFIT_ARALIK == 0:
            temiz = yukle("egitim", kat, hizli, ist, seed, artir=False)
            kayit["overfit"] = overfit_kaydi(
                epoch,
                bir_epoch(model, temiz, kriter, CIHAZ),
                (va, f1),
                min(k["dogrulama_kaybi"] for k in gecmis),
            )
            overfit_yaz(ad, tohum, kat, kayit["overfit"])
        print(f"kat {kat} {ad} {tohum} | epoch {epoch} | doğrulama macro-F1 {f1:.4f}", flush=True)
        temel = dict(ayar=ayar, istatistik=ist, model=model.state_dict(), epoch=epoch)
        if f1 > en_iyi:
            en_iyi, sabir = f1, 0
            kaydet(iyi, temel)
        else:
            sabir += 1
            if sabir % 5 == 0:
                for grup in optimizer.param_groups:
                    grup["lr"] *= 0.5
        kaydet(
            son,
            dict(**temel, optimizer=optimizer.state_dict(), gecmis=gecmis, en_iyi=en_iyi, sabir=sabir),
        )
    if not iyi.exists():
        raise RuntimeError("En iyi ağırlık dosyası eksik")
    if not (klasor / "overfit.json").exists():
        # Seçilen ağırlıkların artırmasız eğitim ve doğrulama başarısı.
        s = torch.load(iyi, map_location="cpu", weights_only=True)
        model.load_state_dict(s["model"])
        olc = [
            bir_epoch(model, yukle(b, kat, hizli, ist, tohum, artir=False), kriter, CIHAZ)
            for b in ("egitim", "dogrulama")
        ]
        secilen = overfit_kaydi(s["epoch"], *olc, min(k["dogrulama_kaybi"] for k in gecmis))
        (klasor / "overfit.json").write_text(
            json.dumps(
                dict(secilen=secilen, periyodik=[k["overfit"] for k in gecmis if "overfit" in k]),
                indent=2,
            )
        )
        print(f"BİTTİ kat {kat} {ad} {tohum} | {len(gecmis)} epoch | seçilen {s['epoch']}", flush=True)
        overfit_yaz(ad, tohum, kat, secilen)
    (klasor / "gecmis.json").write_text(json.dumps(gecmis, indent=2))
    return gecmis


def deney_calistir(model, mod="pilot", katlar=KATLAR):
    """Pilot yalnız tur 1 ve tohum 42, tam deney verilen turların üç tohumu."""
    if mod not in ("pilot", "tam"):
        raise ValueError(mod)
    if mod == "pilot":
        katlar, tohumlar = KATLAR[:1], TOHUMLAR[:1]
    else:
        tohumlar = TOHUMLAR
    return {(k, s): kosu(model, s, mod, k) for k in katlar for s in tohumlar}


if __name__ == "__main__":
    # Tam deney: python -m on_isleme.modeller.egitim. Biten koşular atlanır, yarım kalan devam eder.
    for kat in KATLAR:
        for ad in PARAMETRE:
            deney_calistir(ad, "tam", (kat,))
        print(f"KAT TAMAM {kat}", flush=True)
    print("CNN TAMAM", flush=True)
