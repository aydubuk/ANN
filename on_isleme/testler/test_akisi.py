import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

from on_isleme import veri as veri_modulu
from on_isleme.ayarlar import BOLME, KATLAR
from on_isleme.degerlendirme.degerlendir import kontrol
from on_isleme.modeller import egitim as deney
from on_isleme.modeller.egitim import overfit_kaydi
from on_isleme.modeller.svm import siniflandirici
from on_isleme.veri import (
    PARCALAR,
    beklenen_bolum,
    bolmeler,
    denetle,
    maske,
    oku,
    oku_mat,
    parca,
    veri,
    yukle,
)


class AkisTesti(unittest.TestCase):
    def test_bolme_tekrar_uretilir(self):
        rows = bolmeler()
        y, g = (np.array([r[k] for r in rows]) for k in ('sinif', 'kok'))
        for k, (_, t) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(y, y, g), 1):
            self.assertEqual([i for i, r in enumerate(rows) if r['kat'] == k], t.tolist())

    def test_her_goruntu_bir_kez_test_edilir(self):
        testler = []
        for kat in KATLAR:
            parcalar = [parca(p, kat) for p in PARCALAR]
            self.assertEqual(sum(map(len, parcalar)), 3064)
            gruplar = [{r['kok'] for r in p} for p in parcalar]
            self.assertFalse(gruplar[0] & gruplar[1] or gruplar[0] & gruplar[2] or gruplar[1] & gruplar[2])
            testler += [r['goruntu'] for r in parcalar[2]]
        self.assertEqual(len(testler), len(set(testler)))
        self.assertEqual(len(testler), 3064)

    def test_sizinti_yakalanir(self):
        rows = oku(BOLME)
        r = next(r for r in rows if sum(x['hasta_grubu']==r['hasta_grubu'] for x in rows)>1)
        # Hastanın tek kesitini sütunları tutarlı biçimde başka kata taşı.
        r['kat'] = str(int(r['kat']) % 5 + 1)
        r.update({f'tur{t}': beklenen_bolum(int(r['kat']), t) for t in KATLAR})
        with self.assertRaisesRegex(ValueError, 'sızıntısı'):
            denetle(rows)

    def test_tutarsiz_tur_yakalanir(self):
        rows = oku(BOLME)
        rows[0]['tur1'] = 'test' if rows[0]['tur1']!='test' else 'egitim'
        with self.assertRaises(ValueError):
            denetle(rows)

    def test_ayni_artirma(self):
        def ilk():
            return next(iter(yukle('egitim', 1, True, (0.3,0.2), 42)))
        a,b = ilk(), ilk()
        for x,y in zip(a,b):
            self.assertTrue(torch.equal(x,y))

    def test_eksik_egitimde_test_engellenir(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError, 'Eksik koşu'):
            kontrol(Path(tmp), 'tam', (42,), (1,))

    def test_devam(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(deney, 'CIKTI', Path(tmp)):
            kaydet = deney.kaydet
            def dur(yol, veri):
                kaydet(yol, veri)
                if yol.name=='son.pt':
                    raise InterruptedError()
            with patch.object(deney, 'kaydet', dur), self.assertRaises(InterruptedError):
                deney.kosu('sig',42,'pilot')
            gecmis = deney.kosu('sig',42,'pilot')
            self.assertEqual([r['epoch'] for r in gecmis], [1,2])
            self.assertEqual(gecmis, deney.kosu('sig',42,'pilot'))
            # Optimizer geri yüklenmezse adım sayacı baştan başlar.
            son = torch.load(Path(tmp)/'pilot/kat1/sig/42/son.pt', map_location='cpu', weights_only=True)
            self.assertTrue(all(d['step'] == 2*2 for d in son['optimizer']['state'].values()))

    def test_dogrulama_artirilmaz(self):
        # Overfit denetimindeki eğitim görüntüleri de artırılmaz.
        for ad, artir in (('dogrulama', True), ('egitim', False)):
            with self.subTest(ad=ad):
                x, y, _ = veri(ad, 1, True)
                gruplar = list(yukle(ad, 1, True, (0.3,0.2), 42, artir=artir))
                self.assertTrue(torch.equal(torch.cat([b[1] for b in gruplar]), torch.from_numpy(y)))
                np.testing.assert_allclose(torch.cat([b[0] for b in gruplar])[:,0].numpy(), (x-0.3)/0.2, rtol=1e-6)

    def test_goruntu_ve_maske_yonu(self):
        # MATLAB v7.3 dosyası sütun öncelikli; (satır 320-440, sütun 40-120) h5py'de ters okunur.
        blok = np.zeros((512,512), dtype=np.int16)
        blok[40:120, 320:440] = 1000
        ozet = hashlib.sha256(str(blok.shape).encode()+blok.tobytes()).hexdigest()
        r = dict(goruntu='1', hasta_no='P1', sinif='2', sha256=ozet)
        with tempfile.TemporaryDirectory() as tmp, patch.object(veri_modulu, 'MAT', Path(tmp)):
            with h5py.File(Path(tmp)/'1.mat', 'w') as f:
                f['cjdata/image'] = blok
                f['cjdata/tumorMask'] = (blok > 0).astype(np.uint8)
                f['cjdata/PID'] = np.array([[ord(h)] for h in 'P1'], dtype=np.uint16)
                f['cjdata/label'] = np.array([[2.]])
            m, im = maske(r), oku_mat(r)
        beklenen = np.zeros((512,512), dtype=bool)
        beklenen[320:440, 40:120] = True
        np.testing.assert_array_equal(m, beklenen)
        np.testing.assert_array_equal(im > 0.5, beklenen[::4, ::4])


class SecimTesti(unittest.TestCase):
    """Eğitim yerine hazır F1 dizisi verip seçim, öğrenme oranı ve durma kurallarını sınar."""
    F1 = [0.3, 0.6] + [0.6, 0.5]*20

    def kos(self, klasor, kes=None):
        def sahte_epoch(model, loader, kriter, cihaz, optimizer=None):
            if optimizer:
                self.epoch += 1
                with torch.no_grad():
                    next(model.parameters()).fill_(self.epoch)
                return 0., 0.
            return 1., self.F1[self.epoch-1]

        kaydet = deney.kaydet
        def kesen_kaydet(yol, veri):
            kaydet(yol, veri)
            if yol.name == 'son.pt' and veri['epoch'] == kes:
                raise InterruptedError()

        with (patch.object(deney, 'CIKTI', Path(klasor)), patch.object(deney, 'bir_epoch', sahte_epoch),
              patch.object(deney, 'yukle', lambda *a, **k: None), patch.object(deney, 'kaydet', kesen_kaydet),
              patch.object(deney, 'veri', lambda ad, kat, hizli: veri(ad, kat, True))):
            return deney.kosu('sig', 42, 'tam')

    def denetle(self, klasor, gecmis):
        # En iyi epoch 2; 7 ve 12'de oran yarıya iner, 14'te sabır 12'ye ulaşır.
        self.assertEqual([r['epoch'] for r in gecmis], list(range(1,15)))
        self.assertEqual([r['lr'] for r in gecmis], [0.001]*7 + [0.0005]*5 + [0.00025]*2)
        iyi = torch.load(Path(klasor)/'tam/kat1/sig/42/en_iyi.pt', map_location='cpu', weights_only=True)
        self.assertEqual(iyi['epoch'], 2)
        self.assertTrue((next(iter(iyi['model'].values())) == 2).all())

    def test_en_iyi_epoch_oran_ve_erken_durdurma(self):
        self.epoch = 0
        with tempfile.TemporaryDirectory() as tmp:
            self.denetle(tmp, self.kos(tmp))

    def test_overfit_20_epochta_bir_olculur(self):
        self.epoch = 0
        with tempfile.TemporaryDirectory() as tmp, patch.object(self, 'F1', [i/100 for i in range(1,81)]):
            gecmis = self.kos(tmp)
            kayit = json.loads((Path(tmp)/'tam/kat1/sig/42/overfit.json').read_text())
        self.assertEqual([r['epoch'] for r in gecmis if 'overfit' in r], [20,40,60,80])
        self.assertEqual([r['epoch'] for r in kayit['periyodik']], [20,40,60,80])
        self.assertEqual(kayit['secilen']['epoch'], 80)

    def test_overfit_esikleri(self):
        for fark, durum in ((0.04, 'yok'), (0.06, 'hafif'), (0.2, 'belirgin')):
            k = overfit_kaydi(20, (0.1, 0.7+fark), (0.6, 0.7), 0.5)
            self.assertEqual(k['durum'], durum)
            self.assertAlmostEqual(k['kayip_artisi'], 0.2)

    def test_kesinti_secim_durumunu_korur(self):
        self.epoch = 0
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(InterruptedError):
                self.kos(tmp, kes=9)
            self.denetle(tmp, self.kos(tmp))


class SvmTesti(unittest.TestCase):
    def test_secim_ve_test_ayni_sinifi_verir(self):
        # Gürültülü veride ikili oylar sık sık eşitlenir.
        rng = np.random.default_rng(42)
        model = siniflandirici(1, 'scale').fit(rng.normal(size=(90,5)), np.tile([0,1,2], 30))
        x = rng.normal(size=(2000,5))
        np.testing.assert_array_equal(model.predict(x), model.decision_function(x).argmax(1))


if __name__ == '__main__':
    unittest.main()
