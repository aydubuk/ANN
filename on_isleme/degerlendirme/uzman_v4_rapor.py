"""Son karşılaştırma. V2 ve V3'ün saklanan tahminleriyle eşleştirilmiş V4."""
import argparse
import csv
import json

import torch

from on_isleme.degerlendirme.uzman_karsilastir import ozet, skorlar
from on_isleme.modeller.uzman_v4 import AD, KATLAR, KOK, SABIR, SINIR, TOHUMLAR, kimlik
from on_isleme.veri import veri


def kontrol(mod, katlar, tohumlar):
    yollar = {}
    for k in katlar:
        for s in tohumlar:
            yol=KOK/mod/f'kat{k}'/AD/str(s)
            if not (yol/'ozet.json').exists():
                raise RuntimeError(f'Eksik koşu {k}/{s}')
            _,ayar=kimlik(k,s,mod)
            son=torch.load(yol/'son.pt',map_location='cpu',weights_only=True)
            iyi=torch.load(yol/'en_iyi.pt',map_location='cpu',weights_only=True)
            if son['ayar']!=ayar or iyi['ayar']!=ayar:
                raise ValueError('Koşu sürümü değişmiş')
            if son['epoch']<(2 if mod=='pilot' else SINIR) and son['sabir']<SABIR:
                raise ValueError('Koşu bitmedi')
            if iyi['epoch']!=max(son['gecmis'],key=lambda r:r['macro_f1'])['epoch']:
                raise ValueError('Seçilen epoch yanlış')
            yollar[k,s]=yol/'en_iyi.pt'
    return yollar


def karsilastir(test=False):
    mod,bolum=('tam','test') if test else ('pilot','dogrulama')
    katlar,tohumlar=(KATLAR,TOHUMLAR) if test else ((1,),(42,))
    yollar=kontrol(mod,katlar,tohumlar)
    eski=KOK.parent/'v3'/mod/bolum
    with (eski/'tahminler.csv').open() as f:
        ref={(int(r['kat']),int(r['tohum']),r['goruntu']):r for r in csv.DictReader(f)}
    rows=[]
    for k in katlar:
        x,y,bilgi=veri(bolum,k,not test)
        for s in tohumlar:
            prob=skorlar(yollar[k,s],x)
            for i,b in enumerate(bilgi):
                r=ref.pop((k,s,b['goruntu']))
                if r['grup']!=b['kok'] or int(r['gercek'])!=y[i]:
                    raise ValueError('Etiket veya hasta eşleşmedi')
                rows.append(dict(r,kat=k,tohum=s,gercek=int(y[i]),
                                 **{f'v4_{j}':float(prob[i,j]) for j in range(3)}))
    if ref or (test and len({(r['goruntu'],r['tohum']) for r in rows})!=9192):
        raise ValueError('Tahmin sayıları eşleşmedi')
    hedef=KOK/mod/bolum
    hedef.mkdir(exist_ok=True)
    sonuc=dict(bolum=bolum,kesifsel=True,tahmin=len(rows))
    # Mevcut iki model raporlayıcısına her defasında bir referans ve V4 ver.
    for ad in ('v2','v3'):
        cift=[dict(r,**{f'{hedef_ad}_{i}':float(r[f'{kaynak}_{i}'])
                        for hedef_ad,kaynak in [('v2',ad),('v3','v4')] for i in range(3)}) for r in rows]
        for duzey in ('goruntu','hasta'):
            rapor=ozet(cift,tohumlar,katlar,duzey=='hasta')
            d=sonuc.setdefault(duzey,{})
            d[ad]=rapor['v2']
            d['v4']=rapor['v3']
            d[f'v4_eksi_{ad}_guven_araligi_95']=rapor['v3_eksi_v2_guven_araligi_95']
            if test:
                baz=json.loads((eski/'rapor.json').read_text())[duzey][ad]['makro_f1']
                if abs(d[ad]['makro_f1']-baz)>1e-7:
                    raise ValueError('Eski raporla tutarsızlık')
    with (hedef/'tahminler.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (hedef/'rapor.json').write_text(json.dumps(sonuc,ensure_ascii=False,indent=2,allow_nan=False))
    print('TAMAM',hedef,len(rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    karsilastir(parser.parse_args().test)
