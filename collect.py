
import os
import time
import pandas as pd
import numpy as np
import nibabel as nib
from scipy.ndimage import label as scipy_label, generate_binary_structure
import cc3d

# Chemin vers le dossier sir_sep_donnees (le dossier parent)
BASE_DIR = ".."
df = pd.read_csv(os.path.join(BASE_DIR, "examens.csv"))

def trouver_masque(fichiers_str):
    if pd.isna(fichiers_str):
        return None
    for f in str(fichiers_str).split(";"):
        if "lesion" in os.path.basename(f).lower():
            return os.path.join(BASE_DIR, f.strip())
    return None

# On commence par les examens avec un masque complet
df_complet = df[df["type_masque"] == "complet"].copy()
df_complet["chemin_masque"] = df_complet["fichiers_grille_acquisition"].apply(trouver_masque)
df_complet = df_complet.dropna(subset=["chemin_masque"])

print(f"Nombre d'examens avec masque complet trouvés : {len(df_complet)}\n")

# --- PARTIE 1 : BENCHMARK SCIPY vs CC3D (sur les 5 plus gros examens en volume) ---
print("=== 1. BENCHMARK SCIPY vs CC3D (connexité 26) ===")
top5 = df_complet.sort_values(by="volume_lesions_ml", ascending=False).head(5)
struct_26 = generate_binary_structure(3, 3)

for _, row in top5.iterrows():
    img = nib.load(row["chemin_masque"])
    masque = (img.get_fdata() > 0).astype(np.uint8)

    t0 = time.time()
    _, n_scipy = scipy_label(masque, structure=struct_26)
    t_scipy = time.time() - t0

    t0 = time.time()
    _, n_cc3d = cc3d.connected_components(masque, connectivity=26, return_N=True)
    t_cc3d = time.time() - t0

    egal = "OK" if n_scipy == n_cc3d else "DIFFÉRENT !"
    print(f"{row['examen']} ({row['volume_lesions_ml']} mL) | SciPy: {n_scipy} ({t_scipy:.4f}s) | cc3d: {n_cc3d} ({t_cc3d:.4f}s) | {egal}")

# --- PARTIE 2 : COMPARAISON DES CONNEXITÉS 6, 18 ET 26 ---
print("\n=== 2. CALCUL DES CONNEXITÉS 6, 18 ET 26 SUR TOUS LES EXAMENS COMPLETS ===")
resultats = []

for i, (_, row) in enumerate(df_complet.iterrows(), 1):
    chemin = row["chemin_masque"]
    if not os.path.exists(chemin):
        continue
    masque = (nib.load(chemin).get_fdata() > 0).astype(np.uint8)

    _, n6 = cc3d.connected_components(masque, connectivity=6, return_N=True)
    _, n18 = cc3d.connected_components(masque, connectivity=18, return_N=True)
    _, n26 = cc3d.connected_components(masque, connectivity=26, return_N=True)

    resultats.append({
        "examen": row["examen"],
        "jeu": row["jeu"],
        "acquisition": row["acquisition"],
        "n_6": n6,
        "n_18": n18,
        "n_26": n26,
        "ecart_6_26": n6 - n26
    })
    if i % 50 == 0 or i == len(df_complet):
        print(f"Traitement : {i}/{len(df_complet)} examens...")

df_res = pd.DataFrame(resultats)
df_res.to_csv("comparaison_connexite.csv", index=False)

print("\n=== RÉSUMÉ DES MÉDIANES PAR JEU DE DONNÉES ===")
resume = df_res.groupby("jeu")[["n_6", "n_18", "n_26", "ecart_6_26"]].median()
print(resume)
print("\n(Références du sujet : ~23 pour MSLesSeg, ~27 pour MSSEG1, ~84 pour OpenMS)")
print("Tableau détaillé sauvegardé dans : comparaison_connexite.csv")
