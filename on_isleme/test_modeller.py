"""CNN ve kayıp doğrulamaları. Çalıştırma: python -m unittest discover -s on_isleme."""

import unittest

import torch
from torch import nn
from torch.nn import functional as F

from on_isleme.kayip import kayip_kur
from on_isleme.modeller import cikarim_icin_hazirla, model_kur


class ModelTesti(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        onceki_is_parcacigi = torch.get_num_threads()
        torch.set_num_threads(min(2, onceki_is_parcacigi))
        cls.addClassCleanup(torch.set_num_threads, onceki_is_parcacigi)

    def test_bes_modelde_boyut_parametre_ve_geri_yayilim(self):
        beklenen_parametreler = {
            "sig": 421_603,
            "derin": 1_205_923,
            "genis_sig": 1_208_403,
            "uc_uzman": 1_203_852,
            "uc_dal_kontrol": 1_203_657,
        }
        goruntu = torch.randn(2, 1, 128, 128)
        etiket = torch.tensor([0, 2])
        kayip_fonksiyonu = kayip_kur([5, 8, 6])

        for ad, beklenen in beklenen_parametreler.items():
            with self.subTest(ad=ad):
                model = model_kur(ad)
                self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), beklenen)
                self.assertEqual(len(model.cam_layers), 3 if ad.startswith("uc_") else 1)
                for katman in model.cam_layers:
                    self.assertIsInstance(katman, nn.Conv2d)

                ana, yardimci = model(goruntu)
                self.assertEqual(ana.shape, (2, 3))
                if ad == "uc_uzman":
                    self.assertEqual(yardimci.shape, (2, 3))
                else:
                    self.assertIsNone(yardimci)

                kayip = kayip_fonksiyonu((ana, yardimci), etiket)
                self.assertTrue(torch.isfinite(kayip))
                kayip.backward()
                for parametre in model.parameters():
                    self.assertIsNotNone(parametre.grad)
                    self.assertTrue(torch.isfinite(parametre.grad).all())

    def test_uzman_ve_kontrol_ortak_baslangic(self):
        torch.manual_seed(42)
        uzman = model_kur("uc_uzman")
        uzman_sonrasi = torch.get_rng_state()
        torch.manual_seed(42)
        kontrol = model_kur("uc_dal_kontrol")
        self.assertTrue(torch.equal(uzman_sonrasi, torch.get_rng_state()))

        uzman_durumu = uzman.state_dict()
        for anahtar, tens in kontrol.state_dict().items():
            torch.testing.assert_close(tens, uzman_durumu[anahtar], rtol=0, atol=0)

    def test_yardimci_baslik_kaldirilinca_ana_skor_ayni(self):
        model = model_kur("uc_uzman").eval()
        goruntu = torch.randn(2, 1, 128, 128)
        with torch.no_grad():
            onceki, yardimci = model(goruntu)
            self.assertIsNotNone(yardimci)
            self.assertIs(cikarim_icin_hazirla(model), model)
            sonraki, yardimci = model(goruntu)

        self.assertIsNone(yardimci)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_203_657)
        self.assertEqual(model.state_dict().keys(), model_kur("uc_dal_kontrol").state_dict().keys())
        torch.testing.assert_close(onceki, sonraki, rtol=0, atol=0)


class KayipTesti(unittest.TestCase):
    def test_ana_ve_yardimci_kayip_formulu(self):
        ana = torch.tensor([[0.8, -0.5, 0.9], [-0.2, 0.1, 0.4]])
        yardimci = torch.tensor([[0.2, 0.3, 0.1], [0.4, -0.2, -0.8]])
        etiket = torch.tensor([0, 2])
        kayip = kayip_kur([2, 4, 6])
        ana_beklenen = F.cross_entropy(ana, etiket, weight=torch.tensor([2.0, 1.0, 2.0 / 3]))
        ikili_agirliklar = (5.0, 2.0, 1.0)
        yardimci_beklenen = sum(
            F.binary_cross_entropy_with_logits(
                yardimci[:, i], (etiket == i).float(), pos_weight=torch.tensor(agirlik)
            )
            for i, agirlik in enumerate(ikili_agirliklar)
        ) / 3

        torch.testing.assert_close(kayip((ana, None), etiket), ana_beklenen)
        torch.testing.assert_close(kayip((ana, yardimci), etiket), ana_beklenen + yardimci_beklenen)

    def test_eksik_ve_sifir_sinif_sayisi_gecersiz(self):
        for sayilar in ([5, 3], [5, 0, 3]):
            with self.subTest(sayilar=sayilar), self.assertRaises(ValueError):
                kayip_kur(sayilar)


if __name__ == "__main__":
    unittest.main()
