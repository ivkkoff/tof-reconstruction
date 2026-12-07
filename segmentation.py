"""SAM 1 и выбор маски по RGB и геометрическим данным."""
from pathlib import Path
import numpy as np


def load_sam(checkpoint):
    """Загружаем SAM ViT-B один раз. CUDA при наличии, иначе CPU."""
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f'Не найден checkpoint SAM: {checkpoint}')
    import torch
    from segment_anything import SamPredictor, sam_model_registry
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = sam_model_registry['vit_b'](checkpoint=str(checkpoint))
    model.to(device=device).eval()
    print(f'SAM: vit_b, {device}')
    return SamPredictor(model)


def rotate_prompt_cw(prompt, height):
    """Поворот (u,v) -> (H-1-v,u), включая прямоугольник XYXY."""
    x0, y0, x1, y1 = prompt['box']
    return {**prompt, 'box': [height-1-y1, x0, height-1-y0, x1],
            'point_coords': [[height-1-v, u] for u, v in prompt['point_coords']]}


def generate_candidates(predictor, rgb, prompt, rotate=False):
    """До 6 масок. Все возвращаются в исходных координатах DEPTH."""
    if rotate:
        image = np.ascontiguousarray(np.rot90(rgb, -1))
        sam_prompt = rotate_prompt_cw(prompt, rgb.shape[0])
    else:
        image, sam_prompt = rgb, prompt
    predictor.set_image(image)  # вычисление признаков только один раз
    box = np.asarray(sam_prompt['box'], dtype=np.float32)
    coords = np.asarray(sam_prompt['point_coords'], dtype=np.float32).reshape(-1, 2)
    labels = np.asarray(sam_prompt['point_labels'], dtype=np.int32)
    modes = [(None, None)]
    if len(coords):
        modes.append((coords, labels))
    candidates = []
    for points, point_labels in modes:
        masks, scores, _ = predictor.predict(box=box, point_coords=points,
                                             point_labels=point_labels,
                                             multimask_output=True)
        for mask, score in zip(masks, scores):
            if rotate:
                mask = np.rot90(mask, 1)
            mask = np.ascontiguousarray(mask, dtype=bool)
            if mask.shape != rgb.shape[:2]:
                raise ValueError('Размер маски SAM не соответствует исходному кадру')
            candidates.append({'mask': mask, 'sam_score': float(score) if np.isfinite(score) else None})
    return candidates


def projection_support(uv, shape):
    """Двоичная карта уникальных пикселей репроекций (без учёта видимости)."""
    support = np.zeros(shape, dtype=bool)
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    uv = uv[np.isfinite(uv).all(axis=1)]
    h, w = shape
    uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] <= w-1) &
            (uv[:, 1] >= 0) & (uv[:, 1] <= h-1)]
    u, v = np.rint(uv).astype(int).T
    support[v, u] = True
    return support


def coverage(mask, support):
    """Доля опорных пикселей внутри маски; None, если опоры нет."""
    count = int(support.sum())
    return float((mask & support).sum() / count) if count else None


def score_mask(mask, sam_score, own_mask, projected_mask, box):
    """Эвристика, НЕ метрика точности. Не штрафуем неизвестные пиксели RAW=0."""
    if mask.shape != own_mask.shape or mask.shape != projected_mask.shape:
        raise ValueError('Маски должны иметь одинаковый размер')
    own = coverage(mask, own_mask)
    other = coverage(mask, projected_mask)
    area = int(mask.sum())
    x0, y0, x1, y1 = box
    inside = int(mask[y0:y1+1, x0:x1+1].sum())
    outside = (area-inside)/area if area else 0.0
    # Если опоры нет, исключаем её из среднего, а не считаем нулём.
    finite_score = sam_score is not None and np.isfinite(sam_score)
    terms = [(0.5, float(np.clip(sam_score, 0, 1)) if finite_score else 0.0)]
    if own is not None:
        terms.append((0.3, own))
    if other is not None:
        terms.append((0.2, other))
    score = sum(w*s for w, s in terms) / sum(w for w, s in terms) - 0.25*outside
    return {'own_coverage': own, 'other_coverage': other, 'outside_fraction': outside,
            'area': area, 'score': float(score) if area and finite_score else None}


def segment_view(predictor, view, prompt, own_mask, uv_other, rotate=False):
    """Выбираем непустую маску, сохраняем оценки всех кандидатов."""
    candidates = generate_candidates(predictor, view['rgb'], prompt, rotate)
    support = projection_support(uv_other, own_mask.shape)
    for c in candidates:
        c.update(score_mask(c['mask'], c['sam_score'], own_mask, support, prompt['box']))
    valid = [i for i, c in enumerate(candidates) if c['score'] is not None]
    if not valid:
        raise ValueError('SAM не вернула ни одной непустой маски с конечной оценкой')
    best = max(valid, key=lambda i: candidates[i]['score'])
    chosen = candidates[best]
    flags = []
    # Это диагностические пороги, не критерии истинности маски.
    if chosen['own_coverage'] is None or chosen['own_coverage'] < 0.7:
        flags.append('low_or_missing_own_support')
    if chosen['other_coverage'] is not None and chosen['other_coverage'] < 0.7:
        flags.append('low_projected_support')
    if chosen['outside_fraction'] > 0.1:
        flags.append('outside_box')
    return {'mask': chosen['mask'], 'score': chosen['score'], 'flags': flags}
