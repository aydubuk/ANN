"""CNN ve SVM için ortak eğitim dönüşümleri ve görsel kontrol."""

import numpy as np

from .ayarlar import SINIFLAR


def artirma(tohum):
    import albumentations as A
    import cv2

    return A.Compose(
        [A.HorizontalFlip(p=0.5), A.Rotate(limit=10, p=1, border_mode=cv2.BORDER_CONSTANT, fill=0)],
        seed=tohum,
    )


def ornekler(kat=1, hizli=True):
    import matplotlib.pyplot as plt

    from .veri import veri

    x, y, _ = veri("egitim", kat, hizli)
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    aug = artirma(42)
    for i, baslik in enumerate(SINIFLAR):
        im = x[np.flatnonzero(y == i)[0]]
        axes[0, i].set_title(baslik)
        for ax, a in zip(axes[:, i], [im, aug(image=im)["image"]]):
            ax.imshow(a, cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
    fig.tight_layout()
    return fig
