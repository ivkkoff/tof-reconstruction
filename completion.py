"""Локальная RBF: заполняет только repair_mask, не изменяя доноров."""
import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from geometry import unproject

# Параметры, общие для всех объектов (глубина в мм, расстояния в пикселях).
NEIGHBORS = 48
SMOOTHING = 0.001
MIN_DONORS = 8
MAX_SUPPORT = 80
DEPTH_MARGIN = 80


def pixel_coords(mask):
    v, u = np.where(mask)
    return np.column_stack((u, v)).astype(float)


def rbf_predict(uv, donor_uv, donor_depth):
    """Thin-plate spline с одинаковым масштабом обеих пиксельных осей."""
    result = np.full(len(uv), np.nan)
    if not len(uv):
        return result
    origin = donor_uv.mean(axis=0)
    mean = donor_depth.mean()
    scale = max(float(donor_depth.std()), 1.)
    try:
        rbf = RBFInterpolator((donor_uv-origin)/100., (donor_depth-mean)/scale,
                              kernel='thin_plate_spline', degree=1,
                              neighbors=min(NEIGHBORS, len(donor_uv)), smoothing=SMOOTHING)
    except (ValueError, np.linalg.LinAlgError):
        return result

    def evaluate(start, end):
        # При вырожденности отдельной окрестности не теряем весь пакет.
        try:
            result[start:end] = rbf((uv[start:end]-origin)/100.)*scale+mean
        except (ValueError, np.linalg.LinAlgError):
            if end-start > 1:
                mid = (start+end)//2
                evaluate(start, mid)
                evaluate(mid, end)
    for i in range(0, len(uv), 1024):
        evaluate(i, min(i+1024, len(uv)))
    return result


def complete_depth(filtered, calibration, bounds):
    depth = filtered['depth_clean']
    donor, repair, sam = (filtered[key] for key in ('donor_mask', 'repair_mask', 'sam_mask'))
    if any(m.shape != depth.shape or m.dtype != bool for m in (donor, repair, sam)):
        raise ValueError('Несовместимые маски')
    if np.any(donor & repair) or np.any((donor | repair) & ~sam):
        raise ValueError('Пересечение масок или выход за SAM')
    if np.any(~np.isfinite(depth[donor]) | (depth[donor] <= 0)) or np.any(depth[~donor] != 0):
        raise ValueError('Некорректная очищенная глубина')
    result = depth.copy()
    filled = np.zeros_like(donor)
    # Не смешиваем доноров разных связных компонент силуэта.
    num, components = cv2.connectedComponents(sam.astype(np.uint8), connectivity=8)
    for component in range(1, num):
        region = components == component
        uv = pixel_coords(repair & region)
        d_uv = pixel_coords(donor & region)
        d = depth[donor & region].astype(float)
        if not len(uv) or len(d) < MIN_DONORS:
            continue
        k = min(NEIGHBORS, len(d))
        distance, idx = cKDTree(d_uv).query(uv, k=k)
        supported = distance[:, -1] <= MAX_SUPPORT
        uv, idx = uv[supported], idx[supported]
        if not len(uv):
            continue
        pred = rbf_predict(uv, d_uv, d)
        nearby = d[idx]
        good = np.isfinite(pred) & (pred >= 300) & (pred <= 4500)
        good &= (pred >= nearby.min(axis=1)-DEPTH_MARGIN)
        good &= (pred <= nearby.max(axis=1)+DEPTH_MARGIN)
        if good.any():
            xyz = unproject(uv[good], pred[good], calibration)
            good[good] = np.all((xyz >= bounds['lo']) & (xyz <= bounds['hi']), axis=1)
        u, v = uv[good].astype(int).T
        result[v, u] = pred[good]
        filled[v, u] = True
    return {'depth_completed': result, 'filled_mask': filled}
