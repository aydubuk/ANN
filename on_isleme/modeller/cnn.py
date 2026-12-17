"""Tümör tipi karşılaştırmasındaki beş CNN mimarisi."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_TEK_AG_AYARLARI = {
    "sig": ((32, 64, 128, 256), 1),
    "derin": ((32, 64, 128, 256), 2),
    "genis_sig": ((56, 112, 220, 440), 1),
}
MODEL_ADLARI = (*_TEK_AG_AYARLARI, "uc_uzman", "uc_dal_kontrol")
ModelCiktisi = tuple[Tensor, Tensor | None]


class EvrisimGovdesi(nn.Module):
    def __init__(self, kanallar: tuple[int, ...], evrisim_sayisi: int):
        super().__init__()
        katmanlar = []
        giris_kanali = 1
        for cikis_kanali in kanallar:
            for _ in range(evrisim_sayisi):
                katmanlar.extend(
                    (
                        nn.Conv2d(giris_kanali, cikis_kanali, 3, padding=1, bias=False),
                        nn.BatchNorm2d(cikis_kanali),
                        nn.ReLU(),
                    )
                )
                giris_kanali = cikis_kanali
            katmanlar.append(nn.MaxPool2d(2))
        self.katmanlar = nn.Sequential(*katmanlar)

    @property
    def son_evrisim(self) -> nn.Conv2d:
        return next(katman for katman in reversed(self.katmanlar) if isinstance(katman, nn.Conv2d))

    def forward(self, goruntu: Tensor) -> Tensor:
        return self.katmanlar(goruntu)


class TekAg(nn.Module):
    def __init__(self, kanallar: tuple[int, ...], evrisim_sayisi: int):
        super().__init__()
        self.govde = EvrisimGovdesi(kanallar, evrisim_sayisi)
        self.baslik = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(kanallar[-1], 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 3),
        )

    @property
    def cam_layers(self) -> list[nn.Conv2d]:
        return [self.govde.son_evrisim]

    def forward(self, goruntu: Tensor) -> ModelCiktisi:
        return self.baslik(self.govde(goruntu)), None

    def cikarim_icin_hazirla(self):
        return self.eval()


class UcDalliAg(nn.Module):
    def __init__(self, yardimci_baslikli: bool):
        super().__init__()
        kanallar = (18, 36, 72, 150)
        self.dallar = nn.ModuleList(
            nn.Sequential(
                EvrisimGovdesi(kanallar, 2),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(kanallar[-1], 64),
                nn.ReLU(),
            )
            for _ in range(3)
        )
        self.birlesim = nn.Sequential(nn.Dropout(0.4), nn.Linear(3 * 64, 3))
        self.yardimci_basliklar = None
        if yardimci_baslikli:
            # Ortak katmanlardan sonra kur ve eğitim için CPU RNG durumunu koru.
            with torch.random.fork_rng(devices=[]):
                self.yardimci_basliklar = nn.ModuleList(nn.Linear(64, 1) for _ in range(3))

    @property
    def cam_layers(self) -> list[nn.Conv2d]:
        return [dal[0].son_evrisim for dal in self.dallar]

    def forward(self, goruntu: Tensor) -> ModelCiktisi:
        ozellikler = [dal(goruntu) for dal in self.dallar]
        ana_skorlar = self.birlesim(torch.cat(ozellikler, dim=1))
        if self.yardimci_basliklar is None:
            return ana_skorlar, None

        yardimci_skorlar = torch.cat(
            [baslik(ozellik) for baslik, ozellik in zip(self.yardimci_basliklar, ozellikler)],
            dim=1,
        )
        return ana_skorlar, yardimci_skorlar

    def cikarim_icin_hazirla(self):
        self.yardimci_basliklar = None
        return self.eval()


def model_kur(ad: str) -> TekAg | UcDalliAg:
    """Modeli kur ve ana/yardımcı ham skorları döndüren ağı ver."""
    if ad in _TEK_AG_AYARLARI:
        return TekAg(*_TEK_AG_AYARLARI[ad])
    if ad in ("uc_uzman", "uc_dal_kontrol"):
        return UcDalliAg(yardimci_baslikli=ad == "uc_uzman")
    raise ValueError(f"Bilinmeyen model: {ad!r}. Geçerli adlar: {', '.join(MODEL_ADLARI)}")


def cikarim_icin_hazirla(model: TekAg | UcDalliAg) -> TekAg | UcDalliAg:
    """Yardımcı başlıkları modelden kaldır ve değerlendirme moduna geç."""
    return model.cikarim_icin_hazirla()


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
