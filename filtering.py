"""Этап 3: консервативная подготовка глубины к восстановлению.
Все координаты исходные, глубины и XYZ в мм. Никакой интерполяции здесь нет.
"""
from dataclasses import dataclass
import numpy as np
import cv2
from geometry import valid_xyz, unproject


@dataclass(frozen=True)
class FilterConfig:
    bounds_margin_mm: float = 150.0
    percentile: float = 0.5
    min_depth_mm: float = 300.0
    max_depth_mm: float = 4500.0
    outlier_mm: float = 80.0
    relative_jump: float = 0.02
    edge_guard_px: float = 2.0
    max_support_px: float = 80.0

    def __post_init__(self):
        vals = list(vars(self).values())
        if not np.isfinite(vals).all() or min(vals) < 0:
            raise ValueError('Параметры должны быть конечными и неотрицательными')
        if self.percentile >= 50 or self.min_depth_mm >= self.max_depth_mm or self.outlier_mm <= 0:
            raise ValueError('Некорректные пороги фильтрации')


def estimate_object_bounds(views, config=FilterConfig()):
    """AABB по белым RAW-точкам всех ракурсов; это гипотеза, не эталон."""
    points = []
    for view in views.values():
        depth = view['depth']
        good = (valid_xyz(depth, view['xyz']) & (view['raw_mask'] == 255)
                & (depth >= config.min_depth_mm) & (depth <= config.max_depth_mm))
        p = view['xyz'][good]
        if len(p):
            points.append(p)
    if not points or sum(map(len, points)) < 20:
        raise ValueError('Недостаточно RAW/PLY опоры для оценки границ объекта')
    xyz = np.concatenate(points)
    lo, hi = np.percentile(xyz, [config.percentile, 100-config.percentile], axis=0)
    return {'lo': lo - config.bounds_margin_mm,
            'hi': hi + config.bounds_margin_mm,
            'n_points': len(xyz)}


def detect_background(depth, mask, calibration, bounds, config=FilterConfig()):
    """Ненулевые допустимые измерения за AABB. Не превращать их в дыры!"""
    valid = (np.isfinite(depth) & (depth >= config.min_depth_mm)
             & (depth <= config.max_depth_mm) & (depth > 0) & mask)
    v, u = np.where(valid)
    xyz = unproject(np.column_stack((u, v)), depth[v, u], calibration)
    outside = np.any((xyz < bounds['lo']) | (xyz > bounds['hi']), axis=1)
    background = np.zeros(mask.shape, bool)
    background[v[outside], u[outside]] = True
    return background


def ray_support(mask, calibration, bounds, config=FilterConfig()):
    """Может ли луч пикселя пересечь AABB на допустимой глубине?
    Метод интервалов: P(D) = t + D*A@[u,v,1]. Не доказывает наличие поверхности.
    """
    v, u = np.where(mask)
    direction = np.column_stack((u, v, np.ones(len(u)))) @ calibration['A'].T
    origin = np.asarray(calibration['t'])
    near = np.full(len(u), max(config.min_depth_mm, 1e-6))
    far = np.full(len(u), config.max_depth_mm)
    possible = np.ones(len(u), bool)
    for axis in range(3):
        d = direction[:, axis]
        parallel = np.abs(d) < 1e-12
        possible &= ~(parallel & ((origin[axis] < bounds['lo'][axis]) |
                                   (origin[axis] > bounds['hi'][axis])))
        active = ~parallel
        a = (bounds['lo'][axis] - origin[axis]) / d[active]
        b = (bounds['hi'][axis] - origin[axis]) / d[active]
        near[active] = np.maximum(near[active], np.minimum(a, b))
        far[active] = np.minimum(far[active], np.maximum(a, b))
    result = np.zeros(mask.shape, bool)
    result[v, u] = possible & (near <= far)
    return result


def detect_missing(depth, mask):
    return mask & (~np.isfinite(depth) | (depth <= 0))


def detect_outliers(depth, eligible, config=FilterConfig()):
    """Изолированный выброс в окне 5x5, а не произвольный перепад глубины.
    Нужны >=12 соседей, >=80% согласных, опора с четырёх сторон,
    и не более двух соседей, похожих на центральную глубину.
    """
    v, u = np.where(eligible)
    result = np.zeros(depth.shape, bool)
    if not len(u):
        return result
    padded = np.pad(np.where(eligible, depth, np.nan).astype(float), 2,
                    constant_values=np.nan)
    offsets = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)
               if (dy, dx) != (0, 0)]
    offsets = np.array(offsets)
    # Пакеты ограничивают расход памяти даже на больших масках.
    for start in range(0, len(u), 20000):
        ys, xs = v[start:start+20000], u[start:start+20000]
        values = padded[ys[:, None]+2+offsets[:, 0], xs[:, None]+2+offsets[:, 1]]
        count = np.isfinite(values).sum(axis=1)
        enough = count >= 12
        if not enough.any():
            continue
        values, ys, xs, count = values[enough], ys[enough], xs[enough], count[enough]
        median = np.nanmedian(values, axis=1)
        mad = np.nanmedian(np.abs(values-median[:, None]), axis=1)
        # Согласие соседей в более узком диапазоне, чем порог выброса.
        band = np.maximum(config.outlier_mm/3, config.relative_jump*median/2)
        agree = np.abs(values-median[:, None]) <= band[:, None]
        four_sides = np.ones(len(ys), bool)
        for side in (offsets[:,0]<0, offsets[:,0]>0, offsets[:,1]<0, offsets[:,1]>0):
            four_sides &= agree[:,side].sum(axis=1) >= 2
        center = depth[ys, xs]
        similar = np.abs(values-center[:,None]) <= band[:,None]
        jump = np.maximum.reduce([np.full(len(ys), config.outlier_mm),
                                  config.relative_jump*median, 4*1.4826*mad])
        bad = ((np.abs(center-median)>jump) & (agree.sum(axis=1)>=0.8*count)
               & four_sides & (similar.sum(axis=1)<=2))
        result[ys[bad], xs[bad]] = True
    return result


def make_repair_mask(mask, missing, outliers, donors, possible, config=FilterConfig()):
    """Только кандидаты на восстановление: не фон и не всё подряд внутри SAM."""
    # Рамка из нулей также учитывает край изображения.
    edge_dist = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1,1:-1]
    if not donors.any():
        return np.zeros(mask.shape, bool)
    support_dist = cv2.distanceTransform((~donors).astype(np.uint8), cv2.DIST_L2, 5)
    return ((missing | outliers) & possible & (edge_dist > config.edge_guard_px)
            & (support_dist <= config.max_support_px))


def prepare_depth(view, mask, calibration, bounds, config=FilterConfig()):
    """Возвращает копии и непересекающиеся категории. Исходник не меняется.
    depth_clean: только доноры; нули не означают, что их все надо заполнить.
    repair_mask: единственные разрешённые кандидаты для следующего этапа.
    """
    depth = np.asarray(view['depth'], dtype=np.float32)
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != depth.shape or depth.ndim != 2:
        raise ValueError('Маска SAM должна быть bool и совпадать с DEPTH')
    missing = detect_missing(depth, mask)
    in_range = mask & np.isfinite(depth) & (depth > 0) & (depth >= config.min_depth_mm) & (depth <= config.max_depth_mm)
    background = detect_background(depth, mask, calibration, bounds, config)
    possible = ray_support(mask, calibration, bounds, config)
    eligible = in_range & ~background & possible
    outliers = detect_outliers(depth, eligible, config)
    donors = eligible & ~outliers
    repair = make_repair_mask(mask, missing, outliers, donors, possible, config)
    clean = np.zeros_like(depth)
    clean[donors] = depth[donors]
    return {'depth_original': depth.copy(), 'depth_clean': clean,
            'sam_mask': mask.copy(), 'donor_mask': donors,
            'missing_mask': missing, 'outlier_mask': outliers,
            'background_mask': background, 'repair_mask': repair}
