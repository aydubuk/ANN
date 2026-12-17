"""HOG-SVM. Varsayılan pilot, --tam ile her turda 24 aday arasından seçim."""
import argparse
import hashlib
import json
import time
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from skimage.feature import hog
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from on_isleme.augmentation import artirma
from on_isleme.ayarlar import CIKTI, KATLAR
from on_isleme.modeller.egitim import imza
from on_isleme.veri import veri


def svm_imza():
    return hashlib.sha256(imza().encode()+Path(__file__).read_bytes()).hexdigest()


def ozellikler(x):
    h = np.stack([hog(im, orientations=9, pixels_per_cell=(16,16),
                      cells_per_block=(2,2), block_norm='L2-Hys') for im in x])
    if h.shape != (len(x),1764):
        raise ValueError('HOG boyutu hatalı')
    return h


def siniflandirici(c, gamma):
    # break_ties: predict, testte kullanılan en yüksek karar skoruyla aynı sınıfı versin.
    return make_pipeline(StandardScaler(), SVC(kernel='rbf', class_weight='balanced', C=c,
                         gamma=gamma, decision_function_shape='ovr', break_ties=True))


def egit(kat=1, tam=False):
    basla = time.perf_counter()
    klasor = CIKTI / ('tam' if tam else 'pilot') / f'kat{kat}' / 'svm'
    klasor.mkdir(exist_ok=True, parents=True)
    secim_yolu = klasor/'secim.joblib'
    if secim_yolu.exists() and joblib.load(secim_yolu)['imza'] == svm_imza():
        return
    x, y, _ = veri('egitim', kat, not tam)
    v, vy, _ = veri('dogrulama', kat, not tam)
    h, hv = ozellikler(x), ozellikler(v)
    aug = artirma(42)
    en_iyi, arama = -1, []
    for kopya in (0,2):
        eg = np.concatenate([h]+[ozellikler([aug(image=a)['image'] for a in x])
                                 for _ in range(kopya)])
        et = np.tile(y,kopya+1)
        adaylar = product([0.1,1,10,100], ['scale',0.0001,0.001]) if tam else [(1,'scale')]
        for c, gamma in adaylar:
            model = siniflandirici(c, gamma)
            model.fit(eg, et)
            f1 = float(f1_score(vy, model.predict(hv), average='macro'))
            kayit = dict(C=c, gamma=gamma, kopya=kopya, macro_f1=f1)
            arama.append(kayit)
            if f1 > en_iyi:
                en_iyi, kazanan, secim = f1, model, kayit
    (klasor/'arama.json').write_text(json.dumps(arama, indent=2))
    joblib.dump(dict(model=kazanan, imza=svm_imza(), secim=secim, tam=tam, kat=kat,
                     saniye=time.perf_counter()-basla), secim_yolu)
    print(f'SVM kat {kat} doğrulama ile seçilen', secim, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tam', action='store_true')
    tam = parser.parse_args().tam
    for kat in KATLAR if tam else KATLAR[:1]:
        egit(kat, tam)
