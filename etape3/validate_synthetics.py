import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from descriptors import compute_shape_3d, compute_shape_2d_max_slice


def make_grid(half_size_mm: float, spacing: tuple[float, float, float]):
    """Crée une grille 3D de coordonnées physiques (X, Y, Z) en mm centrée sur 0."""
    dx, dy, dz = spacing
    xs = np.arange(-half_size_mm, half_size_mm + dx, dx)
    ys = np.arange(-half_size_mm, half_size_mm + dy, dy)
    zs = np.arange(-half_size_mm, half_size_mm + dz, dz)
    return np.meshgrid(xs, ys, zs, indexing="ij")


def generate_objects(spacing: tuple[float, float, float]) -> list[dict]:
    """Génère les objets synthétiques de l'Étape 3.2 et leurs valeurs théoriques."""
    objects = []

    # 1. Sphères de rayon 1, 2, 3, 5 et 10 mm
    for r in [1.0, 2.0, 3.0, 5.0, 10.0]:
        X, Y, Z = make_grid(r + 6.0, spacing)
        mask = (X**2 + Y**2 + Z**2) <= r**2
        objects.append({
            "objet": f"sphere_r{int(r)}mm",
            "categorie": "sphere",
            "rayon_mm": r,
            "mask": mask,
            "vol_theo_mm3": (4.0 / 3.0) * np.pi * (r**3),
            "sphericity_theo": 1.0,
            "elongation_theo": 1.0,
            "flatness_theo": 1.0,
            "feret_theo_mm": 2.0 * r,
            "solidity_theo": 1.0,
        })

    # 2. Ellipsoïde d'axes 10 x 5 x 5 mm (demi-axes a=5, b=2.5, c=2.5 mm)
    a, b, c = 5.0, 2.5, 2.5
    X, Y, Z = make_grid(12.0, spacing)
    mask_ell = ((X / a) ** 2 + (Y / b) ** 2 + (Z / c) ** 2) <= 1.0
    objects.append({
        "objet": "ellipsoide_10x5x5mm",
        "categorie": "autre",
        "rayon_mm": np.nan,
        "mask": mask_ell,
        "vol_theo_mm3": (4.0 / 3.0) * np.pi * a * b * c,
        "sphericity_theo": np.nan,
        "elongation_theo": b / a,   # attendu : 0.5
        "flatness_theo": c / a,     # attendu : 0.5
        "feret_theo_mm": 2.0 * a,   # attendu : 10.0
        "solidity_theo": 1.0,
    })

    # 3. Cube de côté 10 mm
    s = 10.0
    X, Y, Z = make_grid(12.0, spacing)
    mask_cube = (np.abs(X) <= s / 2) & (np.abs(Y) <= s / 2) & (np.abs(Z) <= s / 2)
    objects.append({
        "objet": "cube_10mm",
        "categorie": "autre",
        "rayon_mm": np.nan,
        "mask": mask_cube,
        "vol_theo_mm3": s**3,
        "sphericity_theo": (np.pi / 6.0) ** (1 / 3),  # ~0.806
        "elongation_theo": 1.0,
        "flatness_theo": 1.0,
        "feret_theo_mm": s * np.sqrt(3),              # ~17.32 mm
        "solidity_theo": 1.0,
    })

    # Deux sphères de rayon 5 mm qui se touchent (lésion confluente)
    r2 = 5.0
    X, Y, Z = make_grid(16.0, spacing)
    s1 = ((X + r2) ** 2 + Y**2 + Z**2) <= r2**2
    s2 = ((X - r2) ** 2 + Y**2 + Z**2) <= r2**2
    mask_two = s1 | s2
    objects.append({
        "objet": "deux_spheres_r5mm",
        "categorie": "confluente",
        "rayon_mm": np.nan,
        "mask": mask_two,
        "vol_theo_mm3": 2.0 * (4.0 / 3.0) * np.pi * (r2**3),
        "sphericity_theo": 2.0 ** (-1 / 3),           # ~0.794
        "elongation_theo": np.nan,
        "flatness_theo": np.nan,
        "feret_theo_mm": 4.0 * r2,                    # 20.0 mm
        "solidity_theo": 2.0 / 3.0,                   # ~0.667
    })

    return objects


def main():
    grids = {
        "3D_1x1x1mm": (1.0, 1.0, 1.0),
        "2D_1x1x3mm": (1.0, 1.0, 3.0),
    }

    rows = []
    for grid_name, spacing in grids.items():
        for obj in generate_objects(spacing):
            res_3d = compute_shape_3d(obj["mask"], spacing)
            res_2d = compute_shape_2d_max_slice(obj["mask"], spacing)
            vol_err_pct = 100.0 * (res_3d["volume_voxel_mm3"] - obj["vol_theo_mm3"]) / obj["vol_theo_mm3"]

            rows.append({
                "grille": grid_name,
                "objet": obj["objet"],
                "categorie": obj["categorie"],
                "rayon_mm": obj["rayon_mm"],
                "vol_theo_mm3": round(obj["vol_theo_mm3"], 2),
                "vol_mes_mm3": round(res_3d["volume_voxel_mm3"], 2),
                "err_vol_pct": round(vol_err_pct, 1),
                "sphericity_theo": round(obj["sphericity_theo"], 3) if not np.isnan(obj["sphericity_theo"]) else np.nan,
                "sphericity_mes": round(res_3d["sphericity_3d"], 3),
                "elongation_theo": round(obj["elongation_theo"], 3) if not np.isnan(obj["elongation_theo"]) else np.nan,
                "elongation_mes": round(res_3d["elongation_3d"], 3),
                "flatness_mes": round(res_3d["flatness_3d"], 3),
                "solidity_theo": round(obj["solidity_theo"], 3) if not np.isnan(obj["solidity_theo"]) else np.nan,
                "solidity_mes": round(res_3d["solidity_3d"], 3),
                "feret_theo_mm": round(obj["feret_theo_mm"], 2),
                "feret_mes_mm": round(res_3d["feret_max_3d_mm"], 2),
                "sphericity_2d": round(res_2d["sphericity_2d"], 3),
                "circularity_2d": round(res_2d["circularity_2d"], 3),
            })

    df = pd.DataFrame(rows)
    df.to_csv("validation_synthetique.csv", index=False)

    print("=== RÉSULTATS DE VALIDATION SYNTHÉTIQUE ===")
    cols_print = ["grille", "objet", "vol_theo_mm3", "vol_mes_mm3", "sphericity_mes", "elongation_mes", "flatness_mes", "solidity_mes"]
    print(df[cols_print].to_string(index=False))

    # Graphiques de validation sur les sphères (3D vs 2D)
    df_sph = df[df["categorie"] == "sphere"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for grid_name, grp in df_sph.groupby("grille"):
        axes[0].plot(grp["rayon_mm"], grp["sphericity_mes"], marker="o", label=grid_name)
        axes[1].plot(grp["rayon_mm"], grp["flatness_mes"], marker="o", label=grid_name)
        axes[2].plot(grp["rayon_mm"], grp["err_vol_pct"], marker="o", label=grid_name)

    axes[0].axhline(1.0, linestyle="--", color="gray", label="Théorique (1.0)")
    axes[0].set_title("Sphéricité 3D mesurée (sphères)")
    axes[0].set_xlabel("Rayon (mm)")
    axes[0].set_ylabel("Sphéricité")
    axes[0].set_ylim(0, 1.15)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].axhline(1.0, linestyle="--", color="gray", label="Théorique (1.0)")
    axes[1].set_title("Aplatissement 3D mesuré (sphères)")
    axes[1].set_xlabel("Rayon (mm)")
    axes[1].set_ylabel("Flatness (1 = sphère, 0 = plat)")
    axes[1].set_ylim(-0.05, 1.15)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].axhline(0.0, linestyle="--", color="gray", label="Erreur nulle")
    axes[2].set_title("Erreur relative sur le volume")
    axes[2].set_xlabel("Rayon (mm)")
    axes[2].set_ylabel("Erreur (%)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("validation_spheres.png", dpi=150)
    print("\nSauvegardé : validation_synthetique.csv et validation_spheres.png")


if __name__ == "__main__":
    main()