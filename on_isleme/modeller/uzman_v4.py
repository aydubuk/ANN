"""Son deney. Eşleşen V2 uzmanını, yalnız kendi eğitim katlarında ince ayarla."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from on_isleme.ayarlar import CIKTI, KATLAR, SINIFLAR, TOHUMLAR, WD
from on_isleme.modeller.cnn import kayip_kur, model_kur
from on_isleme.modeller.egitim import CIHAZ, imza, kaydet
from on_isleme.modeller.uzman_v3 import AD, olc
from on_isleme.veri import veri, yukle

KOK = CIKTI.parent/'v4'
SINIR, SABIR = 12, 5


def kontrast(ozellik, y):
    """Aynı sınıftan başka örneği bulunmayan satırları ortalamaya katma."""
    v = F.normalize(ozellik, dim=1)
    benzer = v @ v.T / 0.15
    benlik = torch.eye(len(y), device=y.device, dtype=torch.bool)
    pozitif = (y[:, None] == y[None, :]) & ~benlik
    logp = benzer.masked_fill(benlik, -1e4).log_softmax(1)
    adet = pozitif.sum(1)
    return (-(pozitif * logp).sum(1) / adet.clamp_min(1)).sum() / (adet > 0).sum().clamp_min(1)


def denge(tp, fp, fn):
    """Kesinlik duyarlılığın altındaysa negatiflere daha fazla ağırlık ver."""
    p, r = tp/max(1,tp+fp), tp/max(1,tp+fn)
    return min(0.75, max(0.25, 0.5 + 1.5*(r-p)))


def zor_kayip(cikti, y, negatif_pay):
    z, dal = cikti
    men = y == 0
    skor = (z.detach().softmax(1)[:,0] + dal.detach()[:,0].sigmoid()) / 2
    # Negatiflerin en zor dörtte biri ve kaçırılma riski yüksek pozitifler.
    hata = (skor - men.float()).abs()
    ce = F.cross_entropy(z, y, reduction='none')
    bce = F.binary_cross_entropy_with_logits(dal[:,0], men.float(), reduction='none')
    def sec(maske):
        h = hata[maske]
        if not h.numel():
            return z.sum()*0
        i = h.topk((len(h)+3)//4).indices
        return ((ce+bce)[maske][i] * h[i]).mean()
    return negatif_pay*sec(~men) + (1-negatif_pay)*sec(men)


def kimlik(k,s,mod):
    path = CIKTI/f'tam/kat{k}'/AD/str(s)/'en_iyi.pt'
    kod = hashlib.sha256(Path(__file__).read_bytes()+Path(olc.__code__.co_filename).read_bytes()
                         +path.read_bytes()).hexdigest()
    return path,dict(kat=k,tohum=s,mod=mod,v2=imza(),v4=kod)


def dogrula(model, loader):
    m = olc(model, loader)
    m['secim'] = m['macro_f1']
    return m


def kosu(k,s,mod):
    hizli = mod=='pilot'
    path,ayar = kimlik(k,s,mod)
    ref = torch.load(path,map_location='cpu',weights_only=True)
    if ref['ayar'] != dict(kat=k,tohum=s,mod='tam',imza=ayar['v2'],model=AD):
        raise ValueError('V2 kat veya sürüm uyuşmazlığı')
    yol = KOK/mod/f'kat{k}'/AD/str(s)
    yol.mkdir(parents=True, exist_ok=True)
    son, iyi = yol/'son.pt', yol/'en_iyi.pt'
    ist = ref['istatistik']
    _,y,_ = veri('egitim',k,hizli)
    kriter = kayip_kur(np.bincount(y).tolist()).to(CIHAZ)
    torch.manual_seed(s)
    model = model_kur(AD).to(CIHAZ)
    model.load_state_dict(ref['model'])
    opt = torch.optim.AdamW(model.parameters(),lr=0.0001,weight_decay=WD)
    val = yukle('dogrulama',k,hizli,ist,s,artir=False)
    gecmis, sabir, pay = [],0,0.5
    if son.exists():
        st = torch.load(son,map_location='cpu',weights_only=True)
        if st['ayar'] != ayar:
            raise ValueError('Kimlik değişti')
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        gecmis,sabir,pay = st['gecmis'],st['sabir'],st['pay']
    # Ek katman eklemeden birleşimin dropout öncesi 192 özelliğini al.
    oz = {}
    def yakala(_,args):
        oz['v'] = args[0]
    for epoch in range(len(gecmis)+1,(2 if hizli else SINIR)+1):
        if sabir >= SABIR:
            break
        basla = time.perf_counter()
        seed = s*1000 + 100 + epoch
        torch.manual_seed(seed)
        model.train()
        toplam = 0.
        say = torch.zeros(3,device=CIHAZ,dtype=torch.long)
        hook = model.birlesim.register_forward_pre_hook(yakala)
        try:
            for a,b in yukle('egitim',k,hizli,ist,seed):
                a,b = a.to(CIHAZ),b.to(CIHAZ)
                opt.zero_grad(set_to_none=True)
                cikti = model(a)
                loss = (kriter(cikti,b) + 0.20*zor_kayip(cikti,b,pay)
                        + 0.05*kontrast(oz.pop('v'),b))
                if not torch.isfinite(loss):
                    raise FloatingPointError('Kayıp geçersiz')
                loss.backward()
                opt.step()
                toplam += loss.item()*len(b)
                t, g = cikti[0].detach().argmax(1)==0,b==0
                say += torch.stack([(t&g).sum(),(t&~g).sum(),(~t&g).sum()])
        finally:
            hook.remove()
        m = dogrula(model,val)
        m.update(epoch=epoch,egitim_kaybi=toplam/len(y),negatif_pay=pay,
                 saniye=time.perf_counter()-basla,lr=opt.param_groups[0]['lr'])
        pay = denge(*say.tolist())
        temel = dict(ayar=ayar,model=model.state_dict(),istatistik=ist,epoch=epoch)
        if m['macro_f1'] > max((r['macro_f1'] for r in gecmis),default=-1):
            kaydet(iyi,temel)
            sabir = 0
        else:
            sabir += 1
            if sabir == 3:
                opt.param_groups[0]['lr'] *= 0.5
        gecmis.append(m)
        kaydet(son,dict(**temel,opt=opt.state_dict(),gecmis=gecmis,sabir=sabir,pay=pay))
        (yol/'gecmis.json').write_text(json.dumps(gecmis,ensure_ascii=False,indent=2))
        men = m['siniflar'][SINIFLAR[0]]
        print(f"kat {k} tohum {s} epoch {epoch} | doğrulama macro-F1 {m['macro_f1']:.4f} "
              f"men duyarlılık {men['duyarlilik']:.4f} kesinlik {men['kesinlik']:.4f} "
              f"negatif pay {m['negatif_pay']:.3f} | {m['saniye']:.1f} s",flush=True)
    best = max(gecmis,key=lambda r:r['macro_f1'])
    (yol/'ozet.json').write_text(json.dumps(best,ensure_ascii=False,indent=2))
    print('BİTTİ',k,s,'seçilen epoch',best['epoch'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tam',action='store_true')
    if parser.parse_args().tam:
        for k in KATLAR:
            for s in TOHUMLAR:
                kosu(k,s,'tam')
    else:
        kosu(1,42,'pilot')
