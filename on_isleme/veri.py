import hashlib
import os
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from .ayarlar import KOK, MAT, SINIFLAR, ENVANTER, BATCH, KATLAR
from .bolme import bolmeler, PARCALAR


def parca(ad, kat, hizli=False):
    if ad not in PARCALAR or kat not in KATLAR:
        raise ValueError((ad, kat))
    rows = [dict(r, sira=i) for i, r in enumerate(bolmeler()) if r[f'tur{kat}'] == ad]
    if hizli:
        # Her sınıftan farklı hasta grupları seç.
        secim = {}
        for r in rows:
            secim.setdefault(r['kok'], r)
        rows = [r for c in '123' for r in
                [v for v in secim.values() if v['sinif'] == c][:12 if ad == 'egitim' else 4]]
    return rows


def oku_mat(r):
    with h5py.File(MAT / (r['goruntu'] + '.mat')) as f:
        c = f['cjdata']
        x = c['image'][()]
        pid = ''.join(map(chr, c['PID'][()].ravel())).strip()
        if (pid != r['hasta_no'] or int(c['label'][()].item()) != int(r['sinif'])
                or hashlib.sha256(str(x.shape).encode()+x.tobytes()).hexdigest() != r['sha256']):
            raise ValueError(f"MAT dosyası değişmiş: {r['goruntu']}")
    lo, hi = np.percentile(x, [1, 99])
    if not hi > lo:
        raise ValueError('Geçersiz yoğunluk aralığı')
    # MATLAB v7.3 eksen sırası. Maske de aynı şekilde çevrilir.
    x = np.clip((x.T.astype('float32') - float(lo)) / float(hi-lo), 0, 1)
    return np.clip(np.asarray(Image.fromarray(x).resize((128,128), Image.Resampling.LANCZOS)), 0, 1)


def maske(r):
    with h5py.File(MAT / (r['goruntu'] + '.mat')) as f:
        return f['cjdata/tumorMask'][()].T > 0


def onbellek():
    """Tüm görüntülerin kırpılıp küçültülmüş hâli, envanter sırasıyla. Veriden öğrenilen istatistik içermez."""
    rows = bolmeler()
    anahtar = hashlib.sha256(ENVANTER.read_bytes()+Path(__file__).read_bytes()+str(MAT).encode()).hexdigest()[:16]
    yol = KOK / 'onbellek' / f'{anahtar}.npy'
    if not yol.exists():
        yol.parent.mkdir(exist_ok=True)
        gecici = yol.with_suffix(f'.{os.getpid()}.npy')
        np.save(gecici, np.stack([oku_mat(r) for r in rows]))
        gecici.replace(yol)
    return np.load(yol, mmap_mode='r')


@lru_cache(maxsize=4)
def veri(ad, kat, hizli=False):
    rows = parca(ad, kat, hizli)
    x = onbellek()[[r['sira'] for r in rows]]
    y = np.array([int(r['sinif'])-1 for r in rows])
    if x.shape != (len(y),128,128) or not np.isfinite(x).all():
        raise ValueError('Önbellek hatası')
    x.setflags(write=False)
    return x, y, rows


def artirma(tohum):
    import albumentations as A
    import cv2
    return A.Compose([A.HorizontalFlip(p=0.5), A.Rotate(limit=10, p=1,
                      border_mode=cv2.BORDER_CONSTANT, fill=0)], seed=tohum)


def yukle(ad, kat, hizli, istatistik, tohum, artir=True):
    """Karıştırma ve artırma yalnız eğitim bölümünde, o da artir=False verilmediyse uygulanır."""
    import torch
    x, y, _ = veri(ad, kat, hizli)
    ort, std = istatistik
    egitim = ad == 'egitim' and artir
    donusum = artirma(tohum) if egitim else None

    class Kesitler(torch.utils.data.Dataset):
        def __len__(self):
            return len(y)

        def __getitem__(self, i):
            im = x[i]
            if donusum:
                im = donusum(image=im)['image']
            return torch.from_numpy(((im-ort)/std)[None]), int(y[i])

    return torch.utils.data.DataLoader(Kesitler(), batch_size=BATCH, shuffle=egitim,
        generator=torch.Generator().manual_seed(tohum), num_workers=0)


def ornekler(kat=1, hizli=True):
    import matplotlib.pyplot as plt
    x, y, _ = veri('egitim', kat, hizli)
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    aug = artirma(42)
    for i, baslik in enumerate(SINIFLAR):
        im = x[np.flatnonzero(y == i)[0]]
        axes[0,i].set_title(baslik)
        for ax, a in zip(axes[:,i], [im, aug(image=im)['image']]):
            ax.imshow(a, cmap='gray', vmin=0, vmax=1)
            ax.axis('off')
    fig.tight_layout()
    return fig
