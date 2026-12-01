import os
import pandas as pd
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

EXAMEN = "OpenMS_transversal_patient06_tp1"
NB_FIGURES = 5
MARGE_ZOOM = 20
BASE_DIR = ".."
OUT_DIR = "figures"

os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(BASE_DIR, "examens.csv"))
row = df[df["examen"] == EXAMEN].iloc[0]

chemin_flair = next(
    os.path.join(BASE_DIR, f.strip())
    for f in str(row["fichiers_grille_acquisition"]).split(";")
    if "flair" in os.path.basename(f).lower()
)

flair = nib.load(chemin_flair).get_fdata()
c18 = nib.load(f"cartes_labels/c18/{EXAMEN}_lesions_c18.nii.gz").get_fdata().astype(int)
c26 = nib.load(f"cartes_labels/c26/{EXAMEN}_lesions_c26.nii.gz").get_fdata().astype(int)

# Palette très contrastée pour bien distinguer les morceaux en c18
couleurs = ["#ff2a2a", "#00e5ff", "#39ff14", "#ffea00", "#ff00ff", "#ff8800", "#ffffff", "#8a2be2"]
cmap_contraste = ListedColormap(couleurs)

compteur = 0
for lab26 in np.unique(c26)[1:]:
    masque_lesion = (c26 == lab26)
    labs18 = np.unique(c18[masque_lesion])

    if len(labs18) > 1:
        coords = np.argwhere(masque_lesion)
        z_uniques = np.unique(coords[:, 2])

        # Chercher la coupe z où le PLUS de régions c18 différentes apparaissent en même temps
        meilleur_z = z_uniques[0]
        max_regions_sur_coupe = 0
        for z_cand in z_uniques:
            nb_reg = len(np.unique(c18[:, :, z_cand][masque_lesion[:, :, z_cand]]))
            if nb_reg > max_regions_sur_coupe:
                max_regions_sur_coupe = nb_reg
                meilleur_z = int(z_cand)

        # Si les morceaux sont sur des coupes différentes (jamais sur le même z), on passe au cas suivant
        if max_regions_sur_coupe < 2:
            continue

        x_min = max(0, coords[:, 0].min() - MARGE_ZOOM)
        x_max = min(flair.shape[0], coords[:, 0].max() + MARGE_ZOOM)
        y_min = max(0, coords[:, 1].min() - MARGE_ZOOM)
        y_max = min(flair.shape[1], coords[:, 1].max() + MARGE_ZOOM)

        sl_flair = np.rot90(flair[x_min:x_max, y_min:y_max, meilleur_z])
        sl_c18 = np.rot90(c18[x_min:x_max, y_min:y_max, meilleur_z])
        sl_c26 = np.rot90(c26[x_min:x_max, y_min:y_max, meilleur_z])

        # Remapper les labels c18 visibles sur cette coupe en 0, 1, 2... pour forcer des couleurs distinctes
        sl_c18_remap = np.full_like(sl_c18, -1, dtype=float)
        labs_visibles = [l for l in labs18 if np.any(sl_c18 == l)]
        for idx, l in enumerate(labs_visibles):
            sl_c18_remap[sl_c18 == l] = idx % len(couleurs)

        mask_18_aff = np.ma.masked_where(sl_c18_remap < 0, sl_c18_remap)
        mask_26_aff = np.ma.masked_where(sl_c26 != lab26, sl_c26)

        fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), dpi=150)
        fig.suptitle(
            f"{EXAMEN} — Lésion c26 #{lab26} (coupe z={meilleur_z}, {max_regions_sur_coupe} régions visibles en c18)",
            fontsize=11, fontweight="bold"
        )

        axes[0].imshow(sl_flair, cmap="gray")
        axes[0].set_title("FLAIR (original)")

        axes[1].imshow(sl_flair, cmap="gray")
        axes[1].imshow(mask_18_aff, cmap=cmap_contraste, vmin=0, vmax=len(couleurs) - 1, alpha=0.85, interpolation="none")
        axes[1].set_title(f"Connexité 18 ({max_regions_sur_coupe} couleurs)")

        axes[2].imshow(sl_flair, cmap="gray")
        axes[2].imshow(mask_26_aff, cmap=ListedColormap(["#ff8800"]), alpha=0.85, interpolation="none")
        axes[2].set_title("Connexité 26 (1 seule région)")

        for ax in axes:
            ax.axis("off")

        plt.tight_layout()
        nom_fig = os.path.join(OUT_DIR, f"{EXAMEN}_lesion{lab26}_z{meilleur_z}.png")
        plt.savefig(nom_fig, bbox_inches="tight")
        plt.close(fig)
        print(f"Figure sauvegardée : {nom_fig}")

        compteur += 1
        if compteur >= NB_FIGURES:
            break