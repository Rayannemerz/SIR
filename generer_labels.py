import os
import pandas as pd
import numpy as np
import nibabel as nib
import cc3d

BASE_DIR = ".."
OUT_DIR = "cartes_labels"
CONNEXITES = [18, 26]

for c in CONNEXITES:
    os.makedirs(os.path.join(OUT_DIR, f"c{c}"), exist_ok=True)

df = pd.read_csv(os.path.join(BASE_DIR, "examens.csv"))

def trouver_masque(fichiers_str):
    if pd.isna(fichiers_str):
        return None
    for f in str(fichiers_str).split(";"):
        nom = os.path.basename(f).lower()
        if "lesion" in nom or "consensus" in nom:
            return os.path.join(BASE_DIR, f.strip())
    return None

def labelliser_ordre_decroissant(masque, connexite):
    """
    Assigne un label unique (1, 2, ..., N) à chaque lésion,
    trié par ordre décroissant de taille (label 1 = plus gros volume).
    Retourne la carte labellisée et la liste des tailles (en voxels) dans l'ordre.
    """
    labels_bruts, n_lesions = cc3d.connected_components(
        masque, connectivity=connexite, return_N=True
    )
    labels_tries = np.zeros_like(labels_bruts, dtype=np.uint16)
    tailles_triees = []

    if n_lesions > 0:
        uniques, counts = np.unique(labels_bruts, return_counts=True)
        masque_fg = uniques > 0
        uniques_fg = uniques[masque_fg]
        counts_fg = counts[masque_fg]

        # Tri par ordre décroissant du nombre de voxels
        ordre = np.argsort(-counts_fg)
        labels_ordonnes = uniques_fg[ordre]
        tailles_triees = counts_fg[ordre]

        lut = np.zeros(labels_bruts.max() + 1, dtype=np.uint16)
        for nouveau_id, ancien_id in enumerate(labels_ordonnes, start=1):
            lut[ancien_id] = nouveau_id
        labels_tries = lut[labels_bruts]

    return labels_tries, tailles_triees

traces_lesions = []
resume_examens = []

for i, (_, row) in enumerate(df.iterrows(), 1):
    examen = row["examen"]
    jeu = row["jeu"]
    type_m = row["type_masque"]
    acq = row["acquisition"]

    ligne_resume = {
        "examen": examen,
        "jeu": jeu,
        "type_masque": type_m,
        "acquisition": acq,
    }

    # Cas sans masque
    if type_m == "aucun":
        for c in CONNEXITES:
            ligne_resume[f"n_{c}"] = 0
        resume_examens.append(ligne_resume)
        continue

    chemin = trouver_masque(row["fichiers_grille_acquisition"])
    if not chemin or not os.path.exists(chemin):
        continue

    img = nib.load(chemin)
    masque = (img.get_fdata() > 0).astype(np.uint8)
    dx, dy, dz = img.header.get_zooms()[:3]
    vol_voxel_mm3 = float(dx * dy * dz)

    for c in CONNEXITES:
        labels_tries, tailles_triees = labelliser_ordre_decroissant(masque, c)
        n_lesions = len(tailles_triees)
        ligne_resume[f"n_{c}"] = n_lesions

        # Sauvegarde du masque labellisé (1 valeur unique par région)
        nom_sortie = f"{examen}_lesions_c{c}.nii.gz"
        chemin_sortie = os.path.join(OUT_DIR, f"c{c}", nom_sortie)
        img_out = nib.Nifti1Image(labels_tries, affine=img.affine)
        img_out.set_data_dtype(np.uint16)
        nib.save(img_out, chemin_sortie)

        # Enregistrement de la trace pour chaque lésion (déjà en ordre décroissant)
        for label_id, nb_vox in enumerate(tailles_triees, start=1):
            vol_mm3 = nb_vox * vol_voxel_mm3
            traces_lesions.append({
                "examen": examen,
                "jeu": jeu,
                "type_masque": type_m,
                "connexite": c,
                "label_id": label_id,
                "nb_voxels": int(nb_vox),
                "volume_mm3": round(vol_mm3, 3),
                "volume_ml": round(vol_mm3 / 1000.0, 6)
            })

    if 18 in CONNEXITES and 26 in CONNEXITES:
        ligne_resume["ecart_18_26"] = ligne_resume["n_18"] - ligne_resume["n_26"]

    resume_examens.append(ligne_resume)

    if i % 50 == 0 or i == len(df):
        print(f"Progression : {i}/{len(df)} examens traités...")

# Sauvegarde des deux fichiers CSV
df_traces = pd.DataFrame(traces_lesions)
df_traces.to_csv("traces_etiquetage_lesions.csv", index=False)

df_resume = pd.DataFrame(resume_examens)
df_resume.to_csv("resume_examens_labels.csv", index=False)

print("\nTerminé !")
print(f"- Cartes NIfTI sauvegardées dans : {OUT_DIR}/c18/ et {OUT_DIR}/c26/")
print(f"- Traces par lésion (ordre décroissant) : traces_etiquetage_lesions.csv ({len(df_traces)} lignes)")
print(f"- Résumé par examen : resume_examens_labels.csv ({len(df_resume)} lignes)")