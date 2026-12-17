import torch
from sklearn.metrics import f1_score
from .ayarlar import OVERFIT_HAFIF, OVERFIT_BELIRGIN


def bir_epoch(model, loader, kriter, cihaz, optimizer=None):
    model.train(optimizer is not None)
    toplam, gercek, tahmin = 0., [], []
    with torch.set_grad_enabled(model.training):
        for x, y in loader:
            x, y = x.to(cihaz), y.to(cihaz)
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
            cikti = model(x)
            loss = kriter(cikti, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Sonlu olmayan kayıp")
            if optimizer:
                loss.backward()
                optimizer.step()
            toplam += loss.item() * len(y)
            gercek.extend(y.tolist())
            tahmin.extend(cikti[0].argmax(1).tolist())
    return toplam / len(gercek), float(f1_score(gercek, tahmin, average='macro'))


def overfit_kaydi(epoch, egitim, dogrulama, en_dusuk_kayip):
    """Artırmasız eğitim ve doğrulama (kayıp, macro-F1) çiftlerini karşılaştır."""
    fark = egitim[1] - dogrulama[1]
    durum = 'belirgin' if fark >= OVERFIT_BELIRGIN else 'hafif' if fark >= OVERFIT_HAFIF else 'yok'
    return dict(epoch=epoch, egitim_f1=egitim[1], dogrulama_f1=dogrulama[1], fark=fark,
                egitim_kaybi=egitim[0], dogrulama_kaybi=dogrulama[0],
                kayip_artisi=dogrulama[0]/en_dusuk_kayip - 1, durum=durum)
