"""Калибровка и преобразования. u = столбец, v = строка, D в мм."""
import numpy as np
from data_io import WIDTH, HEIGHT


def valid_xyz(depth, xyz):
    return ((depth > 0) & np.isfinite(depth) & np.isfinite(xyz).all(axis=2)
            & np.any(xyz != 0, axis=2))


def fit_calibration(depth, xyz, tolerance_mm=1.0):
    """Находим A, t из P = A @ [u*D, v*D, D] + t.

    Сначала проверяем модель на правой половине точек, не участвовавшей
    в подборе, затем подбираем её по всем точкам.
    """
    v, u = np.where(valid_xyz(depth, xyz))
    if len(u) < 20:
        raise ValueError('Недостаточно соответствий DEPTH и PLY')
    d = depth[v, u].astype(float)
    p = xyz[v, u]
    # Масштабируем столбцы для численной устойчивости.
    X = np.column_stack((u*d/WIDTH/1000, v*d/HEIGHT/1000, d/1000, np.ones(len(d))))
    train = u < np.median(u)
    if train.sum() < 10 or (~train).sum() < 10:
        raise ValueError('Недостаточно точек для пространственной проверки')
    B, _, rank, singular = np.linalg.lstsq(X[train], p[train], rcond=None)
    if rank != 4 or singular[-1] / singular[0] < 1e-8:
        raise ValueError('Вырожденная калибровка: недостаточное разнообразие геометрии')
    error = np.linalg.norm(X[~train] @ B - p[~train], axis=1)
    if error.max() > tolerance_mm:
        raise ValueError(f'Модель не прошла проверку: max = {error.max():.3f} мм')
    B, _, rank, singular = np.linalg.lstsq(X, p, rcond=None)
    if rank != 4:
        raise ValueError('Вырожденная калибровка')
    A = B[:3].T / np.array([WIDTH*1000, HEIGHT*1000, 1000])
    t = B[3]
    if np.linalg.cond(A) > 1e8:
        raise ValueError('Неустойчивая обратная матрица')
    return {'A': A, 't': t, 'median_error_mm': float(np.median(error)),
            'max_error_mm': float(error.max()), 'n_points': len(u)}


def unproject(uv, depth, calibration):
    """Координаты пикселей (N, 2) и глубины (N,) -> мировые XYZ."""
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    d = np.asarray(depth, dtype=float).reshape(-1)
    if len(uv) != len(d):
        raise ValueError('Число пикселей и глубин должно совпадать')
    q = np.column_stack((uv * d[:, None], d))
    return q @ calibration['A'].T + calibration['t']


def project(xyz, calibration):
    """Мировые XYZ -> пиксели (u,v) и глубины в целевой камере."""
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    q = np.linalg.solve(calibration['A'], (xyz - calibration['t']).T).T
    d = q[:, 2]
    uv = np.full((len(q), 2), np.nan)
    valid = np.isfinite(q).all(axis=1) & (d > 0)
    uv[valid] = q[valid, :2] / d[valid, None]
    return uv, d


def in_frame(uv, depth):
    """Точки перед камерой и внутри кадра."""
    u, v = uv.T
    return ((depth > 0) & np.isfinite(uv).all(axis=1)
            & (u >= 0) & (u <= WIDTH-1) & (v >= 0) & (v <= HEIGHT-1))


def object_points(view):
    """Белые пиксели RAW — предварительная гипотеза о точках объекта."""
    good = valid_xyz(view['depth'], view['xyz']) & (view['raw_mask'] == 255)
    return view['xyz'][good]


def _reference_camera(bank, name):
    """Проверяем формат матрицы из JSON."""
    c = {k: np.asarray(bank[name][k], dtype=float) for k in ('A', 't')}
    if (c['A'].shape != (3, 3) or c['t'].shape != (3,) or
            not all(np.isfinite(a).all() for a in c.values()) or
            np.linalg.cond(c['A']) > 1e8):
        raise ValueError(f'{name}: некорректная резервная калибровка')
    return c


def _reference_error(view, calibration):
    v, u = np.where(valid_xyz(view['depth'], view['xyz']))
    xyz = unproject(np.column_stack((u, v)), view['depth'][v, u], calibration)
    return np.linalg.norm(xyz - view['xyz'][v, u], axis=1)


def calibrate_scan(views, references=()):
    """Сначала собственная калибровка. Если она невозможна, подбираем резерв.

    Все наблюдаемые камеры, присутствующие в резервном файле, должны
    совпадать с ним (max <= 1 мм). Пустой PLY требует совпадения хотя бы
    двух других камер с >=20 точками. Его калибровка всё равно условна.
    """
    import json
    from pathlib import Path
    result, failures = {}, {}
    for name, view in views.items():
        try:
            result[name] = fit_calibration(view['depth'], view['xyz']) | {'source': 'fit'}
        except ValueError as exc:
            failures[name] = str(exc)
    if not failures:
        return result
    # Не используем резерв по одному лишь названию камеры.
    for path in references:
        bank = json.loads(Path(path).read_text(encoding='utf-8'))
        if not set(failures) <= set(bank):
            continue
        matches, candidate = [], {}
        compatible = True
        for name, view in views.items():
            if name not in bank:
                continue
            c = _reference_camera(bank, name)
            error = _reference_error(view, c)
            if len(error) and error.max() > 1.0:
                compatible = False
                break
            if len(error) >= 20:
                matches.append(name)
            if name in failures:
                candidate[name] = c | {
                    'source': 'reference' if len(error) else 'reference_unverified',
                    'reference': Path(path).name, 'n_points': len(error),
                    'median_error_mm': float(np.median(error)) if len(error) else None,
                    'max_error_mm': float(error.max()) if len(error) else None}
        if not compatible:
            continue
        if any(c['n_points'] == 0 for c in candidate.values()) and len(matches) < 2:
            continue
        for name, c in candidate.items():
            if c['n_points'] == 0:
                c['reference_matching_views'] = matches.copy()
                print(f'ПРЕДУПРЕЖДЕНИЕ: {name}: резерв без собственной проверки (пустой PLY).')
            else:
                print(f'{name}: резерв {Path(path).name}, {c["n_points"]} контрольных точек.')
        return result | candidate
    details = '; '.join(f'{name}: {reason}' for name, reason in failures.items())
    raise ValueError(f'Нет совместимой резервной калибровки. {details}. '
                     'Укажи --calibration JSON той же установки.')
