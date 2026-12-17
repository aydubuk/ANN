"""Menenjiyom odaklı ek deney. v2 çıktıları yalnızca okunur."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support

from on_isleme.ayarlar import CIKTI, EPOCH, KATLAR, LR, SINIFLAR, TOHUMLAR, WD
from on_isleme.modeller.cnn import kayip_kur, model_kur
from on_isleme.modeller.egitim import CIHAZ, imza, kaydet
from on_isleme.veri import veri, yukle

KOK = CIKTI.parent / 'v3'
AD = 'uc_uzman'


def odak_kaybi(cikti, y, kriter, ogretmen):
    """Temel kaybı koru. Zor pozitiflere ve yanlış menenjiyom alarmlarına ek ceza."""
    z, yard = cikti
    temel = kriter(cikti, y)
    hedef = (y == 0).float()
    hata = (z.softmax(1)[:, 0].detach() - hedef).abs()
    # Zorluk ağırlığı her mini grupta öğrencinin kendi hatasından hesaplanır.
    agirlik = hata.square() * (1 + hedef)
    ana = F.cross_entropy(z, y, weight=kriter.ana_kayip.weight, reduction='none')
    dal = F.binary_cross_entropy_with_logits(yard[:, 0], hedef, reduction='none')
    odak = (agirlik * (ana + dal)).mean()
    # Aynı kat ve tohumun dondurulmuş v2 modeli sadece doğru ve güvenli ise rehber.
    with torch.no_grad():
        guven, sinif = ogretmen.softmax(1).max(1)
        uygun = (sinif == y) & (guven >= 0.80)
        p = (ogretmen / 2).softmax(1)
    kl = F.kl_div((z/2).log_softmax(1), p, reduction='none').sum(1) * 4
    koruma = (kl * uygun).mean()
    return temel + 0.35 * odak + 0.15 * koruma


def olc(model, loader):
    model.eval()
    et, pred = [], []
    with torch.no_grad():
        for x, y in loader:
            z, _ = model(x.to(CIHAZ))
            et.extend(y.tolist())
            pred.extend(z.argmax(1).tolist())
    p, r, f, _ = precision_recall_fscore_support(et, pred, labels=[0,1,2], zero_division=0)
    f2 = 5*p[0]*r[0] / max(4*p[0]+r[0], 1e-12)
    return dict(macro_f1=float(f.mean()), men_f2=float(f2),
                secim=float(0.75*f.mean()+0.25*f2),
                siniflar={a:dict(kesinlik=float(p[i]), duyarlilik=float(r[i]), f1=float(f[i]))
                          for i,a in enumerate(SINIFLAR)})


def kimlik(kat, tohum, mod):
    eski = CIKTI / f'tam/kat{kat}' / AD / str(tohum) / 'en_iyi.pt'
    kod = hashlib.sha256(Path(__file__).read_bytes()+eski.read_bytes()).hexdigest()
    return eski, dict(kat=kat, tohum=tohum, mod=mod, v2=imza(), v3=kod)


def kosu(kat, tohum, mod):
    hizli = mod == 'pilot'
    yol = KOK / mod / f'kat{kat}' / AD / str(tohum)
    yol.mkdir(parents=True, exist_ok=True)
    eski, ayar = kimlik(kat, tohum, mod)
    ref = torch.load(eski, map_location='cpu', weights_only=True)
    if ref['ayar'] != dict(model=AD, kat=kat, tohum=tohum, mod='tam', imza=ayar['v2']):
        raise ValueError('Öğretmen katı, tohumu veya kodu farklı')
    x, y, _ = veri('egitim', kat, hizli)
    ist = (float(x.mean(dtype=np.float64)), float(x.std(dtype=np.float64)))
    if not hizli and ist != ref['istatistik']:
        raise ValueError('Eğitim istatistikleri değişti')
    ogretmen = model_kur(AD)
    ogretmen.load_state_dict(ref['model'])
    ogretmen.cikarim_icin_hazirla().requires_grad_(False).to(CIHAZ)
    torch.manual_seed(tohum)
    model = model_kur(AD).to(CIHAZ)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    kriter = kayip_kur(np.bincount(y).tolist()).to(CIHAZ)
    son, iyi = yol/'son.pt', yol/'en_iyi.pt'
    gecmis, en, sabir = [], -1., 0
    if son.exists():
        s = torch.load(son, map_location='cpu', weights_only=True)
        if s['ayar'] != ayar:
            raise ValueError('Koşu kimliği değişti')
        model.load_state_dict(s['model'])
        opt.load_state_dict(s['opt'])
        gecmis, en, sabir = s['gecmis'], s['en'], s['sabir']
    val = yukle('dogrulama', kat, hizli, ist, tohum, artir=False)
    for epoch in range(len(gecmis)+1, (2 if hizli else EPOCH)+1):
        if sabir >= 12:
            break
        basla = time.perf_counter()
        seed = tohum * 1000 + epoch
        torch.manual_seed(seed)
        model.train()
        toplam = 0.
        for a,b in yukle('egitim', kat, hizli, ist, seed):
            a,b = a.to(CIHAZ), b.to(CIHAZ)
            with torch.no_grad():
                g_ort, g_std = ref['istatistik']
                giris = (a*ist[1]+ist[0]-g_ort)/g_std if hizli else a
                hedef = ogretmen(giris)[0]
            opt.zero_grad(set_to_none=True)
            loss = odak_kaybi(model(a), b, kriter, hedef)
            if not torch.isfinite(loss):
                raise FloatingPointError('Geçersiz kayıp')
            loss.backward()
            opt.step()
            toplam += loss.item()*len(b)
        m = olc(model, val)
        m.update(epoch=epoch, egitim_kaybi=toplam/len(y), saniye=time.perf_counter()-basla,
                 lr=opt.param_groups[0]['lr'])
        gecmis.append(m)
        temel = dict(ayar=ayar, model=model.state_dict(), istatistik=ist, epoch=epoch)
        if m['secim'] > en:
            en, sabir = m['secim'], 0
            kaydet(iyi, temel)
        else:
            sabir += 1
            if sabir % 5 == 0:
                for grup in opt.param_groups:
                    grup['lr'] *= 0.5
        kaydet(son, dict(**temel, opt=opt.state_dict(), gecmis=gecmis, en=en, sabir=sabir))
        (yol/'gecmis.json').write_text(json.dumps(gecmis, ensure_ascii=False, indent=2))
        men = m['siniflar'][SINIFLAR[0]]
        print(f"kat {kat} tohum {tohum} epoch {epoch} | doğrulama macro-F1 {m['macro_f1']:.4f} "
              f"men duyarlılık {men['duyarlilik']:.4f} kesinlik {men['kesinlik']:.4f} "
              f"seçim {m['secim']:.4f} | {m['saniye']:.1f} s", flush=True)
    s = torch.load(iyi, map_location='cpu', weights_only=True)
    model.load_state_dict(s['model'])
    ozet = dict(epoch=s['epoch'], v2=olc(ogretmen,val) if not hizli else None,
                v3=olc(model,val), egitim=olc(model,yukle('egitim',kat,hizli,ist,tohum,artir=False)))
    (yol/'ozet.json').write_text(json.dumps(ozet, ensure_ascii=False, indent=2))
    print('BİTTİ', kat, tohum, 'seçilen epoch', s['epoch'], flush=True)
    return ozet


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tam', action='store_true')
    if parser.parse_args().tam:
        for kat in KATLAR:
            for tohum in TOHUMLAR:
                kosu(kat, tohum, 'tam')
    else:
        kosu(1,42,'pilot')
