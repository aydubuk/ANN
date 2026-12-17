"""Tamamlanan v3 ile aynı hasta, kat ve tohumdaki v2 tahminlerini karşılaştır."""
import argparse
import csv
import json

import numpy as np
import torch

from on_isleme.ayarlar import BATCH, CIKTI, KATLAR, TOHUMLAR
from on_isleme.degerlendirme.rapor import (
    _bootstrap_agirliklari,
    _grup_matrisleri,
    _kat_matrisleri,
    _metrikler,
    _sinif_metrikleri,
)
from on_isleme.modeller.uzman_v3 import AD, CIHAZ, KOK, kimlik, model_kur
from on_isleme.veri import veri


def kontrol(mod, katlar, tohumlar):
    yollar = {}
    for k in katlar:
        for s in tohumlar:
            yol = KOK / mod / f'kat{k}' / AD / str(s)
            if not (yol/'ozet.json').exists():
                raise RuntimeError(f'Eğitim tamamlanmadı: {k}/{s}')
            ref, ayar = kimlik(k,s,mod)
            yeni = yol/'en_iyi.pt'
            if torch.load(yeni, map_location='cpu', weights_only=True)['ayar'] != ayar:
                raise ValueError('Kimlik eşleşmedi')
            yollar[k,s] = (ref,yeni)
    return yollar


@torch.no_grad()
def skorlar(yol, x):
    s = torch.load(yol, map_location='cpu', weights_only=True)
    model = model_kur(AD)
    model.load_state_dict(s['model'])
    model.cikarim_icin_hazirla().to(CIHAZ)
    ort, std = s['istatistik']
    b = torch.from_numpy(((x-ort)/std)[:,None]).split(BATCH)
    return torch.cat([model(i.to(CIHAZ))[0].softmax(1).cpu() for i in b]).numpy()


def ozet(satirlar, tohumlar, katlar, hasta=False):
    ref = [r for r in satirlar if r['tohum']==tohumlar[0]]
    grup, ilk, idx = np.unique([r['grup'] for r in ref],return_index=True,return_inverse=True)
    kat = np.array([r['kat']-1 for r in ref])[ilk]
    y = np.array([r['gercek'] for r in ref])
    agirlik = _bootstrap_agirliklari(kat,len(katlar),2000)
    sonuc, fark = {}, {}
    for ad in ['v2','v3']:
        tahminler = []
        for s in tohumlar:
            rows = [r for r in satirlar if r['tohum']==s]
            if [r['goruntu'] for r in rows] != [r['goruntu'] for r in ref]:
                raise ValueError('Görüntü sırası farklı')
            p = np.array([[r[f'{ad}_{i}'] for i in range(3)] for r in rows])
            if not np.isfinite(p).all():
                raise ValueError('Geçersiz skor')
            if hasta:
                toplam = np.zeros((len(grup),3))
                np.add.at(toplam,idx,p)
                p = toplam / np.bincount(idx)[:,None]
            tahminler.append(p.argmax(1))
        m = _grup_matrisleri(y[ilk] if hasta else y, np.array(tahminler),
                             np.arange(len(grup)) if hasta else idx,len(grup))
        sonuc[ad] = _metrikler(_kat_matrisleri(m,kat,len(katlar)))
        # Her bootstrap tekrarında iki sürüm aynı gruplar ve tüm tohumlarla ölçülür.
        for k in range(len(katlar)):
            sec = kat==k
            mat = (agirlik[:,sec] @ m[:,sec].reshape(len(tohumlar),sec.sum(),9)).reshape(
                len(tohumlar),len(agirlik),3,3)
            p,r,f = _sinif_metrikleri(mat)
            for isim,deger in [('men_duyarlilik',r[...,0]),('men_kesinlik',p[...,0]),
                               ('men_f1',f[...,0]),('macro_f1',f.mean(-1))]:
                fark[isim] = fark.get(isim,0) + (1 if ad=='v3' else -1)*deger.mean(0)/len(katlar)
    sonuc['v3_eksi_v2_guven_araligi_95'] = {a:np.quantile(b,[.025,.975]).tolist() for a,b in fark.items()}
    return sonuc


def karsilastir(test=False):
    mod, bolum = ('tam','test') if test else ('pilot','dogrulama')
    katlar, tohumlar = (KATLAR, TOHUMLAR) if test else ((1,), (42,))
    yollar = kontrol(mod,katlar,tohumlar)
    rows = []
    for k in katlar:
        x,y,bilgi = veri(bolum,k,not test)
        for s in tohumlar:
            eski,yeni = [skorlar(yol,x) for yol in yollar[k,s]]
            for i,b in enumerate(bilgi):
                rows.append(dict(kat=k,tohum=s,goruntu=b['goruntu'],grup=b['kok'],gercek=int(y[i]),
                    **{f'{ad}_{j}':float(p[i,j]) for ad,p in [('v2',eski),('v3',yeni)] for j in range(3)}))
    if test and (len(rows)!=9192 or len({(r['goruntu'],r['tohum']) for r in rows})!=9192):
        raise ValueError('Eksik/tekrarlı test tahmini')
    hedef = KOK/mod/bolum
    hedef.mkdir(exist_ok=True)
    sonuc = dict(bolum=bolum, kesifsel=True, goruntu=ozet(rows,tohumlar,katlar),
                 hasta=ozet(rows,tohumlar,katlar,True))
    if test:
        ref = json.loads((CIKTI/'tam/test/rapor.json').read_text())['modeller'][AD]
        if abs(ref['goruntu']['makro_f1']-sonuc['goruntu']['v2']['makro_f1'])>1e-5:
            raise ValueError('Önceki rapor ile eşleşmedi')
    with (hedef/'tahminler.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (hedef/'rapor.json').write_text(json.dumps(sonuc,indent=2,allow_nan=False))
    print('TAMAM',hedef,len(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    karsilastir(parser.parse_args().test)
