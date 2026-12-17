"""Pilot yalnız doğrulamada çalışır. --test için tüm tam koşular zorunludur."""
import argparse
import csv
import json
import time

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from on_isleme.ayarlar import BATCH, CIKTI, EPOCH, KATLAR, PARAMETRE, TOHUMLAR
from on_isleme.degerlendirme.rapor import raporla
from on_isleme.modeller.cnn import model_kur
from on_isleme.modeller.egitim import CIHAZ, imza
from on_isleme.modeller.svm import ozellikler, svm_imza
from on_isleme.veri import maske, parca, veri


def grad_cam(model, x):
    aktivasyon = []
    hooks = [layer.register_forward_hook(lambda m, a, b: aktivasyon.append(b))
             for layer in model.cam_layers]
    try:
        logits = model(x)[0]
        grads = torch.autograd.grad(logits.max(1).values.sum(), aktivasyon)
        harita = sum((a * g.mean((2,3), keepdim=True)).sum(1, keepdim=True)
                     for a, g in zip(aktivasyon, grads)).relu()
        # Özgün 8x8 harita ve görüntü boyutuna büyütülmüş hâli.
        buyuk = F.interpolate(harita, size=(128,128), mode='bilinear', align_corners=False)
        return [h.detach().cpu().numpy()[:,0] for h in (harita, buyuk)]
    finally:
        for hook in hooks:
            hook.remove()


def kontrol(klasor, mod, tohumlar, katlar):
    kod, svmler = imza(), {}
    for kat in katlar:
        for ad in PARAMETRE:
            for seed in tohumlar:
                yol = klasor / f'kat{kat}' / ad / str(seed)
                for isim in ['son', 'en_iyi']:
                    dosya = yol / (isim+'.pt')
                    if not dosya.exists():
                        raise RuntimeError(f'Eksik koşu: {dosya}')
                    s = torch.load(dosya, map_location='cpu', weights_only=True)
                    if s['ayar'] != dict(model=ad, tohum=seed, mod=mod, kat=kat, imza=kod):
                        raise ValueError('Koşu sürümü veya kimliği farklı')
                    if isim == 'son' and s['epoch'] < (EPOCH if mod=='tam' else 2) and s['sabir'] < 12:
                        raise RuntimeError(f'Koşu bitmemiş: {yol}')
        dosya = klasor / f'kat{kat}/svm/secim.joblib'
        if not dosya.exists():
            raise RuntimeError(f'Eksik koşu: {dosya}')
        svm = svmler[kat] = joblib.load(dosya)
        if svm['imza'] != svm_imza() or svm['tam'] != (mod=='tam') or svm['kat'] != kat:
            raise ValueError('SVM sürümü farklı')
    return svmler


def kat_degerlendir(kat, svm, klasor, hedef, bolum, hizli, tohumlar):
    x, y, rows = veri(bolum, kat, hizli)
    sinirlar = np.quantile([maske(r).mean() for r in parca('egitim', kat, hizli)], [1/3,2/3])
    masks = [maske(r) for r in rows]
    alan = [float(m.mean()) for m in masks]
    kucuk = np.stack([np.asarray(Image.fromarray(m).resize((128,128), Image.Resampling.NEAREST))
                      for m in masks])
    satirlar, maliyet = [], []

    def ekle(ad, seed, skor, cams):
        for i,r in enumerate(rows):
            satirlar.append(dict(model=ad, tohum=seed, kat=kat, goruntu=int(r['goruntu']),
                hasta_grubu=r['kok'], gercek=int(y[i]), alan=alan[i], cam=cams[i],
                **{f'p{j}':float(skor[i,j]) for j in range(3)}))

    t = time.perf_counter()
    puan = svm['model'].decision_function(ozellikler(x))
    maliyet.append(dict(model='svm', kat=kat, egitim_s=svm['saniye'], cikarim_s=time.perf_counter()-t))
    ekle('svm', 42, puan, [None]*len(y))
    for ad in PARAMETRE:
        for seed in tohumlar:
            yol = klasor / f'kat{kat}' / ad / str(seed)
            s = torch.load(yol/'en_iyi.pt', map_location='cpu', weights_only=True)
            model = model_kur(ad)
            model.load_state_dict(s['model'])
            model.cikarim_icin_hazirla().to(CIHAZ)
            ort, std = s['istatistik']
            batches = torch.from_numpy(((x-ort)/std)[:,None]).split(BATCH)
            with torch.no_grad():
                model(batches[0].to(CIHAZ))[0].cpu()
                t = time.perf_counter()
                skor = torch.cat([model(b.to(CIHAZ))[0].softmax(1).cpu() for b in batches]).numpy()
                sure = time.perf_counter()-t
            gecmis = json.loads((yol/'gecmis.json').read_text())
            maliyet.append(dict(model=ad, kat=kat, tohum=seed, cikarim_s=sure, goruntu=len(y),
                egitim_s=sum(k['saniye'] for k in gecmis), epoch=len(gecmis),
                parametre=sum(p.numel() for p in model.parameters())))
            kaba, harita = (np.concatenate(h) for h in zip(*(grad_cam(model,b.to(CIHAZ)) for b in batches)))
            np.savez_compressed(hedef/f'kat{kat}_{ad}_{seed}_cam.npz', harita=kaba,
                                goruntu=[int(r['goruntu']) for r in rows])
            pay = [min(1., float(h[m].sum(dtype=float)/h.sum(dtype=float))) if h.any() else None
                   for h,m in zip(harita,kucuk)]
            ekle(ad,seed,skor,pay)
    return satirlar, maliyet, sinirlar


def degerlendir(test=False):
    mod = 'tam' if test else 'pilot'
    tohumlar, katlar = (TOHUMLAR, KATLAR) if test else (TOHUMLAR[:1], KATLAR[:1])
    klasor = CIKTI / mod
    svmler = kontrol(klasor, mod, tohumlar, katlar)
    bolum = 'test' if test else 'dogrulama'
    hedef = klasor / bolum
    hedef.mkdir(exist_ok=True)
    satirlar, maliyet, sinirlar = [], [], {}
    for kat in katlar:
        a, b, sinirlar[kat] = kat_degerlendir(kat, svmler[kat], klasor, hedef, bolum, not test, tohumlar)
        satirlar += a
        maliyet += b
    beklenen = 3064 * (len(PARAMETRE)*len(TOHUMLAR) + 1)
    if test and len(satirlar) != beklenen:
        raise RuntimeError(f'{beklenen} tahmin bekleniyordu, {len(satirlar)} bulundu')
    with (hedef/'tahminler.csv').open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=satirlar[0])
        w.writeheader()
        w.writerows(satirlar)
    (hedef/'maliyet.json').write_text(json.dumps(maliyet,indent=2))
    rapor = raporla(satirlar, hedef, tekrar=2000 if test else 50, boyut_sinirlari=sinirlar)
    rapor['bolum'] = bolum
    if not test:
        for k in ('goruntu_sayisi','hasta_grubu_sayisi'):
            rapor['dogrulama_'+k] = rapor.pop('test_'+k)
    (hedef/'rapor.json').write_text(json.dumps(rapor, indent=2, ensure_ascii=False, allow_nan=False))
    print(bolum, len(satirlar), 'tahmin', hedef)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true')
    degerlendir(parser.parse_args().test)
