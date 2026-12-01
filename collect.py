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
        nom = os.path.basename(f).lower()
        if "lesion" in nom or "consensus" in nom:
            return os.path.join(BASE_DIR, f.strip())
    return None

# On prend tous les examens qui possèdent un masque (lesion ou consensus), quel que soit type_masque
df_masques = df.copy()
df_masques["chemin_masque"] = df_masques["fichiers_grille_acquisition"].apply(trouver_masque)
df_masques = df_masques.dropna(subset=["chemin_masque"])

print(f"Nombre total d'examens avec masque trouvés : {len(df_masques)}")
print(df_masques["type_masque"].value_counts(), "\n")

# Structures SciPy pour la 3D :
# rank=3, connectivity=2 -> connexité 18 (faces + arêtes)
# rank=3, connectivity=3 -> connexité 26 (faces + arêtes + coins)
struct_18 = generate_binary_structure(3, 2)
struct_26 = generate_binary_structure(3, 3)

# --- 1 : BENCHMARK SCIPY vs CC3D (sur les 5 plus gros examens en volume) ---
print("=== 1. BENCHMARK SCIPY vs CC3D (connexité 26) ===")
top5 = df_masques.sort_values(by="volume_lesions_ml", ascending=False).head(5)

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

# --- 2 : COMPARAISON DES CONNEXITÉS 18 ET 26 (CC3D + SCIPY) ---
print("\n=== 2. CALCUL DES CONNEXITÉS 18 ET 26 (CC3D + SCIPY) SUR TOUS LES EXAMENS ===")
resultats = []
temps_total_cc3d = 0.0
temps_total_scipy = 0.0

for i, (_, row) in enumerate(df_masques.iterrows(), 1):
    chemin = row["chemin_masque"]
    if not os.path.exists(chemin):
        continue
    masque = (nib.load(chemin).get_fdata() > 0).astype(np.uint8)

    # Calcul avec cc3d
    t0 = time.time()
    _, n18_cc3d = cc3d.connected_components(masque, connectivity=18, return_N=True)
    _, n26_cc3d = cc3d.connected_components(masque, connectivity=26, return_N=True)
    temps_total_cc3d += time.time() - t0

    # Calcul avec SciPy
    t0 = time.time()
    _, n18_scipy = scipy_label(masque, structure=struct_18)
    _, n26_scipy = scipy_label(masque, structure=struct_26)
    temps_total_scipy += time.time() - t0

    resultats.append({
        "examen": row["examen"],
        "jeu": row["jeu"],
        "type_masque": row["type_masque"],
        "acquisition": row["acquisition"],
        "n18_cc3d": n18_cc3d,
        "n18_scipy": n18_scipy,
        "n26_cc3d": n26_cc3d,
        "n26_scipy": n26_scipy,
        "ecart_18_26": n18_cc3d - n26_cc3d,
        "identique_18": n18_cc3d == n18_scipy,
        "identique_26": n26_cc3d == n26_scipy
    })
    if i % 25 == 0 or i == len(df_masques):
        print(f"Traitement : {i}/{len(df_masques)} examens...")

df_res = pd.DataFrame(resultats)
df_res.to_csv("comparaison_connexite.csv", index=False)

print(f"\nTemps total cc3d  : {temps_total_cc3d:.2f} s")
print(f"Temps total SciPy : {temps_total_scipy:.2f} s")
print(f"Résultats identiques en 18-connexité : {df_res['identique_18'].all()}")
print(f"Résultats identiques en 26-connexité : {df_res['identique_26'].all()}")

print("\n=== RÉSUMÉ DES MÉDIANES PAR JEU ET TYPE DE MASQUE ===")
resume = df_res.groupby(["jeu", "type_masque"])[["n18_cc3d", "n18_scipy", "n26_cc3d", "n26_scipy", "ecart_18_26"]].median()
print(resume)
print("\n(Références du sujet pour 'complet' : ~23 pour MSLesSeg, ~27 pour MSSEG1, ~84 pour OpenMS)")
print("Tableau détaillé sauvegardé dans : comparaison_connexite.csv")
