"""Rapor testleri yalnızca sentetik tahminlerle çalışır."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import f1_score

from on_isleme.degerlendirme.rapor import CNN_MODELLERI, _bootstrap_agirliklari, raporla

KAT1 = (
    (11, "A", 0, 0.01, 1),
    (12, "A", 0, 0.03, 1),
    (13, "B", 1, 0.05, 1),
    (14, "C", 2, 0.10, 1),
    (15, "D", 2, 0.20, 1),
)
# İkinci katta 'sig' iki tohumda da her şeyi bilir.
KAT2 = ((21, "E", 0, 0.01, 2), (22, "F", 1, 0.03, 2), (23, "G", 2, 0.10, 2))


def _satirlar(goruntuler=KAT1):
    satirlar = []
    for model in (*CNN_MODELLERI, "svm"):
        tohumlar = (42,) if model == "svm" else (42, 1337)
        for tohum in tohumlar:
            for goruntu, grup, gercek, alan, kat in goruntuler:
                tahmin = (gercek + 1) % 3 if model == "sig" and tohum == 1337 and kat == 1 else gercek
                skor = [0.05, 0.05, 0.05]
                skor[tahmin] = 0.9
                if model == "svm" and goruntu in (11, 12):
                    skor = (0, 6, -2) if goruntu == 11 else (9, 1, -2)
                satirlar.append({
                    "model": model, "tohum": tohum, "goruntu": goruntu, "hasta_grubu": grup,
                    "kat": kat, "gercek": gercek, "alan": alan, "p0": skor[0], "p1": skor[1], "p2": skor[2],
                    "cam": None if model == "svm" else (0.8 if tahmin == gercek else 0.2),
                })
    return satirlar


class RaporTesti(unittest.TestCase):
    def test_goruntu_hasta_tohum_boyut_ve_cam_metrikleri(self):
        with TemporaryDirectory() as klasor:
            rapor = raporla(_satirlar(), klasor, tekrar=50, boyut_sinirlari={1: (0.03, 0.10)})
            self.assertEqual(json.loads((Path(klasor) / "rapor.json").read_text()), rapor)

        self.assertEqual(rapor["test_goruntu_sayisi"], 5)
        self.assertEqual(rapor["test_hasta_grubu_sayisi"], 4)
        sig = rapor["modeller"]["sig"]
        self.assertEqual(sig["goruntu"]["makro_f1"], 0.5)
        self.assertEqual(sig["hasta"]["makro_f1"], 0.5)
        self.assertEqual(sig["goruntu"]["karisiklik_sayi_tohum"][0], [[2, 0, 0], [0, 1, 0], [0, 0, 2]])
        self.assertEqual(sig["goruntu"]["karisiklik_satir_yuzdesi"][0], [50, 50, 0])
        self.assertEqual(sig["boyut_duyarliligi"]["orta"]["menenjiyom"], {
            "goruntu_sayisi": 1, "duyarlilik": 0.5,
        })
        self.assertIsNone(sig["boyut_duyarliligi"]["kucuk"]["gliom"]["duyarlilik"])
        self.assertAlmostEqual(sig["grad_cam"]["dogru"]["maske_ici_aktivasyon_payi"], 0.8)
        self.assertAlmostEqual(sig["grad_cam"]["yanlis"]["maske_ici_aktivasyon_payi"], 0.2)
        self.assertEqual(rapor["modeller"]["svm"]["goruntu"]["dogruluk"], 0.8)
        self.assertEqual(rapor["modeller"]["svm"]["hasta"]["makro_f1"], 1.0)

    def test_bootstrap_gruplari_ve_tohum_eslemesi(self):
        tekrar = 100
        with TemporaryDirectory() as klasor:
            rapor = raporla(reversed(_satirlar()), klasor, tekrar=tekrar)
        karsilastirmalar = {(k["model"], k["karsit"]): k for k in rapor["karsilastirmalar"]}
        derin_sig = karsilastirmalar["derin", "sig"]
        self.assertEqual(derin_sig["goruntu"]["makro_f1_farki"], 0.5)
        self.assertTrue(derin_sig["anlamli_kazanim"])
        self.assertEqual(karsilastirmalar["uc_uzman", "derin"]["goruntu"]["guven_araligi_95"], [0, 0])

        # Hasta A'nın birden fazla kesiti, seçildiği her defada birlikte kopyalanır.
        grup_kesitleri = ([0, 0], [1], [2], [2])
        secimler = np.random.default_rng(42).multinomial(4, [0.25] * 4, size=tekrar)
        farklar = []
        for secim in secimler:
            kesitler = [grup * secim[i] for i, grup in enumerate(grup_kesitleri)]
            gercek = np.concatenate(kesitler).astype(int)
            derin = f1_score(gercek, gercek, labels=[0, 1, 2], average="macro", zero_division=0)
            sig_yanlis = f1_score(gercek, (gercek + 1) % 3, labels=[0, 1, 2], average="macro", zero_division=0)
            farklar.append(derin - (derin + sig_yanlis) / 2)
        np.testing.assert_allclose(derin_sig["goruntu"]["guven_araligi_95"], np.quantile(farklar, [0.025, 0.975]))

    def test_katlar_esit_agirlikla_ortalanir(self):
        with TemporaryDirectory() as klasor:
            rapor = raporla(_satirlar(KAT1 + KAT2), klasor, tekrar=200,
                            boyut_sinirlari={1: (0.03, 0.10), 2: (0.5, 0.6)})
        sig = rapor["modeller"]["sig"]["goruntu"]
        # Kat 1'de tohum ortalaması 0,5, kat 2'de 1. Görüntü sayıları farklı olsa da ağırlıklar eşit.
        self.assertEqual(sig["makro_f1_katlar"], [0.5, 1.0])
        self.assertEqual(sig["makro_f1"], 0.75)
        self.assertAlmostEqual(sig["makro_f1_std"], np.std([0.5, 1.0], ddof=1))
        self.assertEqual(np.sum(sig["karisiklik_sayi"]), 8)
        derin_sig = next(k for k in rapor["karsilastirmalar"] if (k["model"], k["karsit"]) == ("derin", "sig"))
        self.assertEqual(derin_sig["goruntu"]["makro_f1_farki"], 0.25)
        # Boyut sınıfı her katın kendi eğitim sınırlarıyla belirlenir.
        kucuk = rapor["modeller"]["sig"]["boyut_duyarliligi"]["kucuk"]
        self.assertEqual([kucuk[s]["goruntu_sayisi"] for s in kucuk], [2, 1, 1])

    def test_bootstrap_kat_icinde_ornekler(self):
        agirlik = _bootstrap_agirliklari(np.array([0, 1, 0, 1, 1]), 2, 50)
        self.assertTrue((agirlik[:, [0, 2]].sum(axis=1) == 2).all())
        self.assertTrue((agirlik[:, [1, 3, 4]].sum(axis=1) == 3).all())

    def test_iki_katta_gorulen_hasta_reddedilir(self):
        bozuk = KAT1 + ((21, "A", 0, 0.01, 2), *KAT2[1:])
        with TemporaryDirectory() as klasor, self.assertRaisesRegex(ValueError, "birden fazla katta"):
            raporla(_satirlar(bozuk), klasor, tekrar=1)

    def test_eksik_tekrarli_ve_sonlu_olmayan_tahmin_reddedilir(self):
        satirlar = _satirlar()
        with TemporaryDirectory() as klasor:
            with self.assertRaisesRegex(ValueError, "Test görüntüleri farklı"):
                raporla(satirlar[1:], klasor, tekrar=1)
            with self.assertRaisesRegex(ValueError, "Tekrarlanan test tahmini"):
                raporla([*satirlar, satirlar[0]], klasor, tekrar=1)
            satirlar[0]["p0"] = float("nan")
            with self.assertRaisesRegex(ValueError, "Sonlu sınıf skoru eksik"):
                raporla(satirlar, klasor, tekrar=1)
            self.assertFalse((Path(klasor) / "rapor.json").exists())


if __name__ == "__main__":
    unittest.main()
