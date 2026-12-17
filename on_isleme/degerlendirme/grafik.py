import matplotlib.pyplot as plt


def grafik(gecmis):
    """Eğitim geçmişini kayıp ve Macro F1 grafikleri olarak çizer."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    if gecmis:
        epochlar = [kayit["epoch"] for kayit in gecmis]
        egitim_kayiplari = [kayit["egitim_kaybi"] for kayit in gecmis]
        dogrulama_kayiplari = [kayit["dogrulama_kaybi"] for kayit in gecmis]
        macro_f1_skorlari = [kayit["macro_f1"] for kayit in gecmis]

        ax1.plot(epochlar, egitim_kayiplari, marker="o", label="Eğitim Kaybı")
        ax1.plot(epochlar, dogrulama_kayiplari, marker="s", label="Doğrulama Kaybı")
        ax1.legend()

        ax2.plot(epochlar, macro_f1_skorlari, marker="o", color="tab:green", label="Macro F1")

        en_iyi_kayit = max(gecmis, key=lambda kayit: kayit["macro_f1"])
        en_iyi_epoch = en_iyi_kayit["epoch"]
        en_iyi_f1 = en_iyi_kayit["macro_f1"]

        ax2.axvline(
            en_iyi_epoch,
            color="tab:red",
            linestyle="--",
            alpha=0.7,
            label=f"En İyi Epoch ({en_iyi_epoch})",
        )
        ax2.scatter([en_iyi_epoch], [en_iyi_f1], color="tab:red", zorder=5)
        ax2.annotate(
            f"Epoch {en_iyi_epoch}\nF1: {en_iyi_f1:.4f}",
            xy=(en_iyi_epoch, en_iyi_f1),
            xytext=(8, -15),
            textcoords="offset points",
            fontsize=9,
        )
        ax2.legend()

    ax1.set_title("Eğitim ve Doğrulama Kaybı")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Kayıp")
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.set_title("Macro F1 Skoru")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Macro F1")
    ax2.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    return fig
