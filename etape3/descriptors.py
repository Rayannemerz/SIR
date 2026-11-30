import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist
from skimage.measure import marching_cubes, mesh_surface_area, find_contours


def _mesh_volume_3d(verts: np.ndarray, faces: np.ndarray) -> float:
    """Volume d'un maillage 3D fermé (IBSI / PyRadiomics Eq. 1-2), en mm^3."""
    v_centered = verts - verts.mean(axis=0)
    tris = v_centered[faces]
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    return float(abs(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0)


def _contour_signed_area_2d(contour_mm: np.ndarray) -> float:
    """Aire signée d'un contour 2D fermé (formule du lacet / PyRadiomics MeshSurface)."""
    x, y = contour_mm[:, 0], contour_mm[:, 1]
    return 0.5 * float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))


def compute_shape_3d(mask: np.ndarray, spacing: tuple[float, float, float]) -> dict:
    """
    Calcule les descripteurs de forme 3D en mm, conformes IBSI / PyRadiomics,
    plus la solidité et la direction du grand axe (pour les étapes suivantes).
    """
    mask_bool = mask.astype(bool)
    n_voxels = int(mask_bool.sum())
    if n_voxels == 0:
        raise ValueError("Le masque 3D est vide.")

    dx, dy, dz = map(float, spacing)
    volume_voxel_mm3 = n_voxels * dx * dy * dz

    # Recadrage + marge de 1 voxel de zéros pour garantir un maillage fermé
    coords_idx = np.argwhere(mask_bool)
    mins = coords_idx.min(axis=0)
    maxs = coords_idx.max(axis=0) + 1
    cropped = mask_bool[mins[0]:maxs[0], mins[1]:maxs[1], mins[2]:maxs[2]]
    padded = np.pad(cropped.astype(np.float32), pad_width=1, mode="constant", constant_values=0)

    # 1. Descripteurs basés sur le maillage (Marching Cubes en mm)
    verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=(dx, dy, dz))
    surface_mm2 = float(mesh_surface_area(verts, faces))
    volume_mesh_mm3 = _mesh_volume_3d(verts, faces)

    sphericity_3d = (
        float(((36.0 * np.pi * (volume_mesh_mm3 ** 2)) ** (1.0 / 3.0)) / surface_mm2)
        if surface_mm2 > 0
        else np.nan
    )

    try:
        hull = ConvexHull(verts)
        solidity_3d = float(volume_mesh_mm3 / hull.volume) if hull.volume > 0 else np.nan
        hull_verts = verts[hull.vertices]
        feret_max_3d_mm = float(pdist(hull_verts).max()) if len(hull_verts) >= 2 else 0.0
    except QhullError:
        solidity_3d = np.nan
        feret_max_3d_mm = float(pdist(verts).max()) if len(verts) >= 2 else 0.0

    # 2. Descripteurs basés sur l'ACP des centres de voxels en mm (IBSI / PyRadiomics)
    coords_mm = coords_idx * np.array([dx, dy, dz], dtype=float)
    if n_voxels >= 2:
        cov = np.cov(coords_mm, rowvar=False, ddof=0)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]  # lambda1 >= lambda2 >= lambda3
        eigvals = np.clip(eigvals[order], 0.0, None)
        major_vec = eigvecs[:, order[0]]

        major_axis_3d_mm = float(4.0 * np.sqrt(eigvals[0]))
        minor_axis_3d_mm = float(4.0 * np.sqrt(eigvals[1]))
        least_axis_3d_mm = float(4.0 * np.sqrt(eigvals[2]))
        elongation_3d = float(np.sqrt(eigvals[1] / eigvals[0])) if eigvals[0] > 0 else np.nan
        flatness_3d = float(np.sqrt(eigvals[2] / eigvals[0])) if eigvals[0] > 0 else np.nan
    else:
        major_axis_3d_mm = minor_axis_3d_mm = least_axis_3d_mm = 0.0
        elongation_3d = flatness_3d = np.nan
        major_vec = np.array([np.nan, np.nan, np.nan])

    return {
        "n_voxels": n_voxels,
        "volume_voxel_mm3": volume_voxel_mm3,
        "volume_mesh_mm3": volume_mesh_mm3,
        "surface_mm2": surface_mm2,
        "sphericity_3d": sphericity_3d,
        "feret_max_3d_mm": feret_max_3d_mm,
        "major_axis_3d_mm": major_axis_3d_mm,
        "minor_axis_3d_mm": minor_axis_3d_mm,
        "least_axis_3d_mm": least_axis_3d_mm,
        "elongation_3d": elongation_3d,
        "flatness_3d": flatness_3d,
        "solidity_3d": solidity_3d,
        "major_axis_x": float(major_vec[0]),
        "major_axis_y": float(major_vec[1]),
        "major_axis_z": float(major_vec[2]),
    }


def compute_shape_2d_slice(slice_2d: np.ndarray, spacing_2d: tuple[float, float]) -> dict:
    """
    Calcule les descripteurs de forme 2D en mm sur une coupe axiale binaire,
    conformes à PyRadiomics RadiomicsShape2D + circularité, excentricité et solidité.
    """
    slice_bool = slice_2d.astype(bool)
    n_pixels = int(slice_bool.sum())
    if n_pixels == 0:
        raise ValueError("La coupe 2D est vide.")

    dx, dy = map(float, spacing_2d)
    area_pixel_2d_mm2 = n_pixels * dx * dy

    # 1. Contours 2D (Marching Squares) -> MeshSurface, Perimeter, Sphericity, Circularity, Feret, Solidity
    padded = np.pad(slice_bool.astype(np.float32), pad_width=1, mode="constant", constant_values=0)
    contours = find_contours(padded, level=0.5)

    signed_area_sum = 0.0
    perimeter_2d_mm = 0.0
    all_pts = []
    for c in contours:
        c_mm = c * np.array([dx, dy], dtype=float)
        signed_area_sum += _contour_signed_area_2d(c_mm)
        perimeter_2d_mm += float(np.linalg.norm(np.diff(c_mm, axis=0), axis=1).sum())
        all_pts.append(c_mm)

    area_mesh_2d_mm2 = abs(signed_area_sum)
    sphericity_2d = (
        float(2.0 * np.sqrt(np.pi * area_mesh_2d_mm2) / perimeter_2d_mm)
        if perimeter_2d_mm > 0
        else np.nan
    )
    circularity_2d = float(sphericity_2d ** 2) if not np.isnan(sphericity_2d) else np.nan

    pts_concat = np.vstack(all_pts)
    try:
        hull_2d = ConvexHull(pts_concat)
        # Attention SciPy 2D : hull_2d.volume est l'aire 2D, hull_2d.area est le périmètre !
        solidity_2d = float(area_mesh_2d_mm2 / hull_2d.volume) if hull_2d.volume > 0 else np.nan
        hull_pts = pts_concat[hull_2d.vertices]
        feret_2d_mm = float(pdist(hull_pts).max()) if len(hull_pts) >= 2 else 0.0
    except QhullError:
        solidity_2d = np.nan
        feret_2d_mm = float(pdist(pts_concat).max()) if len(pts_concat) >= 2 else 0.0

    # 2. ACP 2D des centres de pixels en mm -> axes, élongation, excentricité
    coords_2d = np.argwhere(slice_bool) * np.array([dx, dy], dtype=float)
    if n_pixels >= 2:
        cov = np.cov(coords_2d, rowvar=False, ddof=0)
        eigvals = np.clip(np.sort(np.linalg.eigvalsh(cov))[::-1], 0.0, None)
        major_axis_2d_mm = float(4.0 * np.sqrt(eigvals[0]))
        minor_axis_2d_mm = float(4.0 * np.sqrt(eigvals[1]))
        elongation_2d = float(np.sqrt(eigvals[1] / eigvals[0])) if eigvals[0] > 0 else np.nan
        eccentricity_2d = float(np.sqrt(max(0.0, 1.0 - eigvals[1] / eigvals[0]))) if eigvals[0] > 0 else 0.0
    else:
        major_axis_2d_mm = minor_axis_2d_mm = 0.0
        elongation_2d = eccentricity_2d = np.nan

    return {
        "n_pixels_2d": n_pixels,
        "area_pixel_2d_mm2": area_pixel_2d_mm2,
        "area_mesh_2d_mm2": area_mesh_2d_mm2,
        "perimeter_2d_mm": perimeter_2d_mm,
        "sphericity_2d": sphericity_2d,
        "circularity_2d": circularity_2d,
        "feret_2d_mm": feret_2d_mm,
        "major_axis_2d_mm": major_axis_2d_mm,
        "minor_axis_2d_mm": minor_axis_2d_mm,
        "elongation_2d": elongation_2d,
        "eccentricity_2d": eccentricity_2d,
        "solidity_2d": solidity_2d,
    }


def compute_shape_2d_max_slice(mask: np.ndarray, spacing: tuple[float, float, float]) -> dict:
    """Sélectionne la coupe axiale (axe Z) d'aire maximale et calcule ses descripteurs 2D."""
    counts_per_slice = mask.astype(bool).sum(axis=(0, 1))
    best_z = int(np.argmax(counts_per_slice))
    res = compute_shape_2d_slice(mask[:, :, best_z], (spacing[0], spacing[1]))
    res["best_slice_z"] = best_z
    return res