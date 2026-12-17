"""Eğitimde kullanılan ağırlıklı ana ve yardımcı kayıplar."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SiniflandirmaKaybi(nn.Module):
    def __init__(self, sayilar: Sequence[int]):
        super().__init__()
        sinif_sayilari = torch.as_tensor(sayilar, dtype=torch.float32)
        if sinif_sayilari.shape != (3,) or not (sinif_sayilari.isfinite() & (sinif_sayilari > 0)).all():
            raise ValueError("Üç sınıfın eğitim örneği sayıları sonlu ve pozitif olmalıdır.")

        toplam = sinif_sayilari.sum()
        self.ana_kayip = nn.CrossEntropyLoss(weight=toplam / (3 * sinif_sayilari))
        self.yardimci_kayip = nn.BCEWithLogitsLoss(
            pos_weight=(toplam - sinif_sayilari) / sinif_sayilari
        )

    def forward(self, cikti: tuple[Tensor, Tensor | None], etiket: Tensor) -> Tensor:
        ana_skorlar, yardimci_skorlar = cikti
        kayip = self.ana_kayip(ana_skorlar, etiket)
        if yardimci_skorlar is not None:
            hedefler = F.one_hot(etiket, num_classes=3).to(yardimci_skorlar.dtype)
            kayip = kayip + self.yardimci_kayip(yardimci_skorlar, hedefler)
        return kayip


def kayip_kur(sayilar: Sequence[int]) -> SiniflandirmaKaybi:
    """Eğitim bölümünde 0, 1 ve 2 etiketli örneklerin sayısını al."""
    return SiniflandirmaKaybi(sayilar)
