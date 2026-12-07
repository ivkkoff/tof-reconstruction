"""Формирование SAM box и положительных точек. Без запуска нейросети."""
import cv2
import numpy as np
from data_io import WIDTH, HEIGHT


def make_box(uv, own_mask, margin=20, percentile=0.5):
    """Прямоугольник по репроекции и белым пикселям текущей камеры.

    uv уже отфильтрованы: только точки внутри кадра.
    """
    if margin < 0 or not 0 <= percentile < 50:
        raise ValueError('Некорректный запас или процентиль')
    bounds = []
    if len(uv):
        bounds.append(np.percentile(uv, [percentile, 100-percentile], axis=0))
    v, u = np.where(own_mask)
    if len(u):
        bounds.append(np.array([[u.min(), v.min()], [u.max(), v.max()]]))
    if not bounds:
        raise ValueError('Нет данных для определения прямоугольника')
    lo = np.floor(np.min([b[0] for b in bounds], axis=0) - margin)
    hi = np.ceil(np.max([b[1] for b in bounds], axis=0) + margin)
    lo = np.clip(lo, [0, 0], [WIDTH-1, HEIGHT-1]).astype(int)
    hi = np.clip(hi, [0, 0], [WIDTH-1, HEIGHT-1]).astype(int)
    if np.any(hi <= lo):
        raise ValueError('Вырожденный прямоугольник')
    return np.r_[lo, hi]


def positive_points(mask, count=5):
    """Выбираем разнесённые точки вдали от границы белой области."""
    if count <= 0 or not mask.any():
        return np.empty((0, 2), dtype=int)
    # Нулевая рамка нужна, чтобы край кадра тоже считался границей.
    padded = np.pad(mask.astype(np.uint8), 1)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    v, u = np.where(mask & (dist >= max(2.0, 0.25 * dist.max())))
    if not len(u):
        # Слишком тонкая область: лучше только box, чем ненадёжная точка.
        return np.empty((0, 2), dtype=int)
    candidates = np.column_stack((u, v))
    first = candidates[np.argmax(dist[v, u])]
    selected = [first]
    distances = np.sum((candidates - first)**2, axis=1)
    for _ in range(count-1):
        j = np.argmax(distances)
        if distances[j] < 16:  # минимальное расстояние 4 пикселя
            break
        selected.append(candidates[j])
        distances = np.minimum(distances, np.sum((candidates-candidates[j])**2, axis=1))
    return np.array(selected, dtype=int)


def make_prompt(uv, own_mask, margin=20):
    box = make_box(uv, own_mask, margin)
    points = positive_points(own_mask)
    return {'box': box.tolist(), 'point_coords': points.tolist(),
            'point_labels': [1] * len(points)}
