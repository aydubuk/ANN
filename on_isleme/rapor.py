"""5 katlı test tahminlerinin metrikleri ve eşleştirilmiş hasta bootstrap analizi.

Her metrik önce (tohum, kat) başına hesaplanır, tohumlar ortalanır, sonra katların ortalaması
ve standart sapması verilir. Bootstrap hasta gruplarını kendi katları içinde iadeli örnekler."""

import json
from pathlib import Path

import numpy as np


CNN_MODELLERI = ("sig", "derin", "genis_sig", "uc_uzman", "uc_dal_kontrol")
MODELLER = (*CNN_MODELLERI, "svm")
SINIFLAR = ("menenjiyom", "gliom", "hipofiz_tumoru")
KARSILASTIRMALAR = (
    ("derin", "sig"),
    ("genis_sig", "sig"),
    ("derin", "genis_sig"),
    ("uc_uzman", "derin"),
    ("uc_uzman", "uc_dal_kontrol"),
    *((model, "svm") for model in CNN_MODELLERI),
)
KAZANIM_ESIGI = 0.02


def _oran(pay, payda):
    return np.divide(pay, payda, out=np.zeros_like(pay, dtype=float), where=payda != 0)


def _sinif_metrikleri(matris):
    dogru = np.diagonal(matris, axis1=-2, axis2=-1)
    gercek = matris.sum(axis=-1)
    tahmin = matris.sum(axis=-2)
    return (
        _oran(dogru, tahmin),
        _oran(dogru, gercek),
        _oran(2 * dogru, gercek + tahmin),
    )


def _kat_ozeti(degerler):
    """(tohum, kat) değerlerinde önce tohumları ortala, sonra katları özetle."""
    katlar = degerler.mean(axis=0)
    return float(katlar.mean()), float(katlar.std(ddof=1)) if len(katlar) > 1 else None, katlar.tolist()


def _metrikler(matris):
    """matris: (tohum, kat, gerçek, tahmin) sayıları."""
    kesinlik, duyarlilik, f1 = _sinif_metrikleri(matris)
    gercek = matris.sum(axis=-1)
    dogru = np.trace(matris, axis1=-2, axis2=-1)
    ozet = {}
    for ad, deger in (
        ("makro_f1", f1.mean(axis=-1)),
        ("dogruluk", _oran(dogru, gercek.sum(axis=-1))),
        ("dengeli_dogruluk", duyarlilik.mean(axis=-1)),
    ):
        ozet[ad], ozet[ad + "_std"], ozet[ad + "_katlar"] = _kat_ozeti(deger)
    ozet["siniflar"] = {}
    for i, sinif in enumerate(SINIFLAR):
        sonuc = {"ornek_sayisi": int(gercek[0, :, i].sum())}
        for ad, deger in (("kesinlik", kesinlik), ("duyarlilik", duyarlilik), ("f1", f1)):
            sonuc[ad], sonuc[ad + "_std"], _ = _kat_ozeti(deger[..., i])
        ozet["siniflar"][sinif] = sonuc
    # Karışıklık matrisi tüm katları toplar, böylece her görüntü tam bir kez sayılır.
    toplam = matris.sum(axis=1)
    ozet["karisiklik_sayi"] = toplam.mean(axis=0).tolist()
    ozet["karisiklik_sayi_tohum"] = toplam.tolist()
    ozet["karisiklik_satir_yuzdesi"] = (100 * _oran(toplam, toplam.sum(axis=-1)[..., None])).mean(axis=0).tolist()
    return ozet


def _veriyi_hizala(satirlar):
    kosular = {model: {} for model in MODELLER}
    for satir in satirlar:
        model, tohum, goruntu = (satir[alan] for alan in ("model", "tohum", "goruntu"))
        if model not in kosular:
            raise ValueError(f"Bilinmeyen model: {model}")
        goruntuler = kosular[model].setdefault(tohum, {})
        if goruntu in goruntuler:
            raise ValueError(f"Tekrarlanan test tahmini: {model}/{tohum}/{goruntu}")
        goruntuler[goruntu] = satir

    tohumlar = set(kosular[CNN_MODELLERI[0]])
    if not tohumlar or any(set(kosular[model]) != tohumlar for model in CNN_MODELLERI):
        raise ValueError("Tüm CNN modelleri aynı tohumlarla değerlendirilmelidir.")
    if set(kosular["svm"]) != {42}:
        raise ValueError("SVM için tohum 42 ile tek koşu bekleniyor.")

    referans = kosular["svm"][42]
    goruntuler = sorted(referans)
    alanlar = np.array([referans[g]["alan"] for g in goruntuler], dtype=float)
    gercek = np.array([referans[g]["gercek"] for g in goruntuler])
    if not np.isin(gercek, (0, 1, 2)).all():
        raise ValueError("Sınıf etiketleri 0, 1 veya 2 olmalıdır.")
    gercek = gercek.astype(int)
    if not np.isfinite(alanlar).all() or np.any((alanlar < 0) | (alanlar > 1)):
        raise ValueError("Maske alan oranları 0 ile 1 arasında olmalıdır.")

    gruplar, grup_indisi = np.unique(
        [referans[g]["hasta_grubu"] for g in goruntuler], return_inverse=True
    )
    grup_gercek = np.full(len(gruplar), -1)
    grup_gercek[grup_indisi] = gercek
    if np.any(grup_gercek[grup_indisi] != gercek):
        raise ValueError("Aynı hasta grubunda farklı sınıf etiketleri bulundu.")

    katlar, kat_indisi = np.unique([referans[g]["kat"] for g in goruntuler], return_inverse=True)
    grup_kat = np.full(len(gruplar), -1)
    grup_kat[grup_indisi] = kat_indisi
    if np.any(grup_kat[grup_indisi] != kat_indisi):
        raise ValueError("Aynı hasta grubu birden fazla katta test edilmiş.")

    alan_adlari = ("gercek", "hasta_grubu", "alan", "kat")
    referans_bilgisi = [tuple(referans[g][a] for a in alan_adlari) for g in goruntuler]
    hizalanmis = {}
    for model, model_kosulari in kosular.items():
        model_tohumlari = sorted(model_kosulari)
        skorlar, camlar = [], []
        for tohum in model_tohumlari:
            tahminler = model_kosulari[tohum]
            if tahminler.keys() != referans.keys():
                raise ValueError(f"Test görüntüleri farklı: {model}/{tohum}")
            satirlar = [tahminler[g] for g in goruntuler]
            bilgiler = [tuple(s[a] for a in alan_adlari) for s in satirlar]
            if bilgiler != referans_bilgisi:
                raise ValueError(f"Test görüntü bilgileri farklı: {model}/{tohum}")
            skor = np.array([[s.get("p0"), s.get("p1"), s.get("p2")] for s in satirlar], dtype=float)
            if not np.isfinite(skor).all():
                raise ValueError(f"Sonlu sınıf skoru eksik: {model}/{tohum}")
            cam = np.array([s.get("cam") for s in satirlar], dtype=float)
            if np.any(np.isinf(cam) | (cam < 0) | (cam > 1)):
                raise ValueError(f"Grad-CAM maske payı 0 ile 1 arasında olmalıdır: {model}/{tohum}")
            skorlar.append(skor)
            camlar.append(cam)
        hizalanmis[model] = (model_tohumlari, np.stack(skorlar), np.stack(camlar))
    return gercek, alanlar, grup_indisi, grup_gercek, katlar.tolist(), grup_kat, hizalanmis


def _grup_matrisleri(gercek, tahmin, grup_indisi, grup_sayisi):
    matrisler = np.zeros((len(tahmin), grup_sayisi, len(SINIFLAR), len(SINIFLAR)), dtype=int)
    for i, tohum_tahmini in enumerate(tahmin):
        np.add.at(matrisler[i], (grup_indisi, gercek, tohum_tahmini), 1)
    return matrisler


def _kat_matrisleri(grup_matrisleri, grup_kat, kat_sayisi):
    return np.stack([grup_matrisleri[:, grup_kat == k].sum(axis=1) for k in range(kat_sayisi)], axis=1)


def _bootstrap_agirliklari(grup_kat, kat_sayisi, tekrar):
    """Her satır bir tekrardaki hasta grubu sayılarıdır. Her kat kendi grup sayısını korur."""
    rng = np.random.default_rng(42)
    agirliklar = np.zeros((tekrar, len(grup_kat)), dtype=int)
    for k in range(kat_sayisi):
        secim = np.flatnonzero(grup_kat == k)
        agirliklar[:, secim] = rng.multinomial(len(secim), np.full(len(secim), 1 / len(secim)), size=tekrar)
    return agirliklar


def _bootstrap_makro_f1(grup_matrisleri, agirliklar, grup_kat, kat_sayisi):
    """Ana metrikle aynı istatistik: tohum ve katların eşit ağırlıklı macro-F1 ortalaması."""
    f1 = []
    for k in range(kat_sayisi):
        secim = grup_kat == k
        duz = grup_matrisleri[:, secim].reshape(len(grup_matrisleri), secim.sum(), -1)
        matris = (agirliklar[:, secim] @ duz).reshape(len(duz), len(agirliklar), len(SINIFLAR), len(SINIFLAR))
        f1.append(_sinif_metrikleri(matris)[2].mean(axis=(0, 2)))
    return np.mean(f1, axis=0)


def _boyut_duyarliliklari(gercek, tahmin, boyutlar):
    tablo = {}
    for i, boyut in enumerate(("kucuk", "orta", "buyuk")):
        tablo[boyut] = {}
        for j, sinif in enumerate(SINIFLAR):
            secim = (boyutlar == i) & (gercek == j)
            tablo[boyut][sinif] = {
                "goruntu_sayisi": int(secim.sum()),
                "duyarlilik": float((tahmin[:, secim] == j).mean()) if secim.any() else None,
            }
    return tablo


def _cam_ozeti(cam, dogru):
    ozet = {}
    for ad, secim in (("dogru", dogru), ("yanlis", ~dogru)):
        degerler = cam[secim & np.isfinite(cam)]
        ozet[ad] = {
            "tahmin_sayisi": int(degerler.size),
            "maske_ici_aktivasyon_payi": float(degerler.mean()) if degerler.size else None,
        }
    return ozet


def raporla(satirlar, klasor, tekrar=2000, *, boyut_sinirlari=None):
    """Ortak test tahminlerinden rapor.json üret ve rapor sözlüğünü döndür.

    boyut_sinirlari her kat için o turun eğitim verisinden gelen (alt, üst) alan sınırlarıdır."""
    if tekrar < 1:
        raise ValueError("Bootstrap tekrar sayısı pozitif olmalıdır.")
    gercek, alanlar, grup_indisi, grup_gercek, katlar, grup_kat, kosular = _veriyi_hizala(satirlar)
    kat_sayisi = len(katlar)
    if boyut_sinirlari is not None:
        boyutlar = np.zeros(len(gercek), dtype=int)
        for i, kat in enumerate(katlar):
            alt, ust = map(float, boyut_sinirlari[kat])
            if not 0 <= alt <= ust <= 1:
                raise ValueError("Eğitim boyut sınırları artan sırada ve 0 ile 1 arasında olmalıdır.")
            secim = grup_kat[grup_indisi] == i
            boyutlar[secim] = np.searchsorted([alt, ust], alanlar[secim], side="right")
        boyut_sinirlari = {str(kat): [float(v) for v in boyut_sinirlari[kat]] for kat in katlar}

    grup_sayisi = len(grup_gercek)
    grup_kesit_sayilari = np.bincount(grup_indisi)
    agirliklar = _bootstrap_agirliklari(grup_kat, kat_sayisi, tekrar)
    model_raporlari, bootstrap = {}, {}
    for model, (tohumlar, skorlar, cam) in kosular.items():
        tahmin = skorlar.argmax(axis=-1)
        goruntu_matrisleri = _grup_matrisleri(gercek, tahmin, grup_indisi, grup_sayisi)

        grup_skorlari = np.zeros((len(tohumlar), grup_sayisi, len(SINIFLAR)))
        for i, tohum_skorlari in enumerate(skorlar):
            np.add.at(grup_skorlari[i], grup_indisi, tohum_skorlari)
        grup_skorlari /= grup_kesit_sayilari[None, :, None]
        hasta_matrisleri = _grup_matrisleri(grup_gercek, grup_skorlari.argmax(axis=-1),
                                           np.arange(grup_sayisi), grup_sayisi)

        metrikler = {
            "tohumlar": tohumlar,
            "goruntu": _metrikler(_kat_matrisleri(goruntu_matrisleri, grup_kat, kat_sayisi)),
            "hasta": _metrikler(_kat_matrisleri(hasta_matrisleri, grup_kat, kat_sayisi)),
        }
        bootstrap[model] = {
            "goruntu": _bootstrap_makro_f1(goruntu_matrisleri, agirliklar, grup_kat, kat_sayisi),
            "hasta": _bootstrap_makro_f1(hasta_matrisleri, agirliklar, grup_kat, kat_sayisi),
        }
        if model != "svm":
            metrikler["grad_cam"] = _cam_ozeti(cam, tahmin == gercek)
        if boyut_sinirlari is not None:
            metrikler["boyut_duyarliligi"] = _boyut_duyarliliklari(gercek, tahmin, boyutlar)
        model_raporlari[model] = metrikler

    karsilastirmalar = []
    for model, karsit in KARSILASTIRMALAR:
        karsilastirma = {"model": model, "karsit": karsit}
        for duzey in ("goruntu", "hasta"):
            fark = model_raporlari[model][duzey]["makro_f1"] - model_raporlari[karsit][duzey]["makro_f1"]
            tekrar_farklari = bootstrap[model][duzey] - bootstrap[karsit][duzey]
            alt, ust = np.quantile(tekrar_farklari, (0.025, 0.975)).tolist()
            karsilastirma[duzey] = {"makro_f1_farki": fark, "guven_araligi_95": [alt, ust]}
        sonuc = karsilastirma["goruntu"]
        fark = sonuc["makro_f1_farki"]
        esik_asildi = fark >= KAZANIM_ESIGI or np.isclose(fark, KAZANIM_ESIGI, atol=1e-12, rtol=0)
        karsilastirma["anlamli_kazanim"] = bool(esik_asildi and sonuc["guven_araligi_95"][0] > 0)
        karsilastirmalar.append(karsilastirma)

    rapor = {
        "test_goruntu_sayisi": len(gercek),
        "test_hasta_grubu_sayisi": grup_sayisi,
        "katlar": katlar,
        "bootstrap_tekrar": tekrar,
        "bootstrap_tohumu": 42,
        "kazanim_esigi": KAZANIM_ESIGI,
        "egitim_boyut_sinirlari": boyut_sinirlari,
        "modeller": model_raporlari,
        "karsilastirmalar": karsilastirmalar,
    }
    klasor = Path(klasor)
    klasor.mkdir(parents=True, exist_ok=True)
    (klasor / "rapor.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    return rapor
