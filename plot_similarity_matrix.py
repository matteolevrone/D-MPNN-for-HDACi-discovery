"""
Disegna la matrice di similarità HDAC combinata:
  - triangolo SUPERIORE  -> tabella 1 (similarità)
  - triangolo INFERIORE  -> tabella 2 (Pocket Similarity)
  - diagonale            -> 1

Il file CSV ha la prima colonna "ID" con i nomi delle isoforme e una colonna per
ogni isoforma; i valori mancanti sono scritti come NA e vengono mostrati come "N/A".

Uso:
    python plot_similarity_matrix.py
    python plot_similarity_matrix.py --size-cm 12 --font-size 11 --out matrice
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# =============================================================================
# PARAMETRI MODIFICABILI
# =============================================================================
CSV_FILE = "hdac_similarity_matrix.csv"

TABLE_SIZE_CM = 15.0   # lato della tabella quadrata (solo celle), in cm
FONT_SIZE = 14         # dimensione (pt) dei valori nelle celle; le etichette scalano da questa

# Margini iniziali attorno alla tabella (cm); in salvataggio il bianco in eccesso viene ritagliato
MARGIN_LEFT_CM = 5.0
MARGIN_TOP_CM = 3.0
MARGIN_BOTTOM_CM = 1.2
MARGIN_RIGHT_CM = 0.4

# Etichette dei due triangoli (mostrate sopra e sotto la tabella)
LABEL_UPPER = "Upper triangle: Similarity"
LABEL_LOWER = "Lower triangle: Pocket Similarity"

# Gruppi di classi: (nome, primo indice, ultimo indice) secondo l'ordine del CSV
CLASS_GROUPS = [("Classe I", 0, 3), ("Classe IIa", 4, 6), ("Classe IIb", 7, 7)]

# Scala colori: dal rosso (bassa similarità) al verde (alta), come nelle tabelle originali.
# Per usare la palette del poster sostituisci con es. ["#FFFFFF", "#00B2BD", "#00747B"]
CMAP_COLORS = ["#F4A3A3", "#FFF3B0", "#B9F0B0", "#1FE21F"]
VMIN, VMAX = 0.2, 1.0  # intervallo di valori coperto dalla scala colori

NA_COLOR = "#D9D9D9"    # colore delle celle N/A
GRID_COLOR = "white"    # colore delle linee sottili tra le celle
SEP_COLOR = "black"     # colore delle linee che separano le classi
DPI = 600               # risoluzione dei PNG (alta, per stampa poster)
# =============================================================================


def cm2in(cm):
    """Converte centimetri in pollici (matplotlib lavora in pollici)."""
    return cm / 2.54


def load_matrix(path):
    """Legge il CSV e restituisce (matrice numpy con NaN, lista degli ID)."""
    df = pd.read_csv(path, index_col="ID")
    return df.to_numpy(dtype=float), list(df.columns)


def plot_matrix(values, ids, table_cm, font_size, out_prefix):
    n = len(ids)
    cmap = LinearSegmentedColormap.from_list("sim", CMAP_COLORS)

    # --- Figura dimensionata in modo che la sola tabella misuri esattamente table_cm ---
    fig_w = MARGIN_LEFT_CM + table_cm + MARGIN_RIGHT_CM
    fig_h = MARGIN_BOTTOM_CM + table_cm + MARGIN_TOP_CM
    fig = plt.figure(figsize=(cm2in(fig_w), cm2in(fig_h)))
    # add_axes vuole coordinate frazionarie: [sinistra, basso, larghezza, altezza]
    ax = fig.add_axes([MARGIN_LEFT_CM / fig_w, MARGIN_BOTTOM_CM / fig_h,
                       table_cm / fig_w, table_cm / fig_h])

    # --- Celle colorate (le NaN vengono mostrate con NA_COLOR) ---
    cmap.set_bad(NA_COLOR)
    masked = np.ma.masked_invalid(values)
    ax.imshow(masked, cmap=cmap, vmin=VMIN, vmax=VMAX, aspect="equal")

    # Griglia sottile bianca tra le celle
    for k in range(n + 1):
        ax.axhline(k - 0.5, color=GRID_COLOR, lw=1.2)
        ax.axvline(k - 0.5, color=GRID_COLOR, lw=1.2)

    # --- Valori nelle celle ---
    for i in range(n):
        for j in range(n):
            v = values[i, j]
            if np.isnan(v):
                txt = "N/A"
            elif v == 1:
                txt = "1"
            else:
                txt = f"{v:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=font_size,
                    fontweight="bold" if i == j else "normal", color="#222222")

    # --- Linee nere di separazione tra le classi ---
    for _, start, _ in CLASS_GROUPS[1:]:
        ax.axhline(start - 0.5, color=SEP_COLOR, lw=1.8)
        ax.axvline(start - 0.5, color=SEP_COLOR, lw=1.8)

    # --- Etichette ID: colonne in alto, righe a sinistra ---
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(ids, fontsize=font_size, fontweight="bold")
    ax.set_yticklabels(ids, fontsize=font_size, fontweight="bold")
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=font_size * 0.4)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # --- Nomi delle classi: sopra le colonne (con linea) e a sinistra delle righe ---
    # Le posizioni sono espresse in coordinate dati per le celle e in punti per gli scostamenti
    from matplotlib.transforms import offset_copy
    above = offset_copy(ax.transData, fig=fig, y=font_size * 2.6, units="points")
    left = offset_copy(ax.transData, fig=fig, x=-font_size * 3.0, units="points")
    for name, start, end in CLASS_GROUPS:
        center = (start + end) / 2
        # Etichetta di colonna (per IIb, colonna singola, il nome viene accorciato)
        col_name = name.replace("Classe ", "") if start == end else name
        ax.text(center, -0.5, col_name, transform=above, ha="center", va="bottom",
                fontsize=font_size, fontweight="bold")
        ax.plot([start - 0.4, end + 0.4], [-0.5, -0.5], transform=offset_copy(
            ax.transData, fig=fig, y=font_size * 2.2, units="points"),
            color="black", lw=1, clip_on=False)
        # Etichetta di riga
        ax.text(-0.5, center, name, transform=left, ha="right", va="center",
                fontsize=font_size, fontweight="bold")

    # --- Legenda dei due triangoli ---
    fig.text(1 - MARGIN_RIGHT_CM / fig_w, 1 - 0.25 / fig_h, LABEL_UPPER + "  \u25E5",
             ha="right", va="top", fontsize=font_size * 0.85, style="italic")
    fig.text(MARGIN_LEFT_CM / fig_w, (MARGIN_BOTTOM_CM - 0.3) / fig_h, "\u25E3  " + LABEL_LOWER,
             ha="left", va="top", fontsize=font_size * 0.85, style="italic")

    # --- Salvataggio: PNG ad alta risoluzione + PDF e SVG vettoriali per il poster ---
    # bbox_inches="tight" ritaglia solo i margini bianchi: la tabella resta di table_cm
    # e le etichette non vengono mai tagliate, qualunque sia la dimensione del font
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{out_prefix}.{ext}", dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Salvato: {out_prefix}.png/.pdf/.svg "
          f"(tabella {table_cm} x {table_cm} cm)")


if __name__ == "__main__":
    # Argomenti da riga di comando: sovrascrivono i parametri impostati in alto
    p = argparse.ArgumentParser(description="Matrice di similarità HDAC (sup./inf.)")
    p.add_argument("--csv", default=CSV_FILE, help="file CSV dei dati")
    p.add_argument("--size-cm", type=float, default=TABLE_SIZE_CM, help="lato della tabella in cm")
    p.add_argument("--font-size", type=float, default=FONT_SIZE, help="dimensione testo celle (pt)")
    p.add_argument("--out", default="hdac_similarity_matrix", help="prefisso dei file di output")
    args = p.parse_args()

    mat, labels = load_matrix(args.csv)
    plot_matrix(mat, labels, args.size_cm, args.font_size, args.out)
