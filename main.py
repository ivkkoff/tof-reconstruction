"""Восстановление глубины одного сканирования: ZIP/папка -> карты .depth."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np

from data_io import load_scan
from geometry import calibrate_scan, valid_xyz, object_points, project, in_frame, unproject
from prompts import make_prompt
from segmentation import load_sam, segment_view
from filtering import estimate_object_bounds, prepare_depth
from completion import complete_depth, NEIGHBORS, SMOOTHING
from fusion import validate_view, CONFIRMED, UNVERIFIED, REJECTED

ROOT = Path(__file__).resolve().parent
REFERENCES = (ROOT / 'calibration_example2.json', ROOT / 'calibration_9491.json')
DEFAULT_WEIGHTS = 'sam_vit_b_01ec64.pth'


def segment_scan(views, calibration, predictor):
    """Подсказки SAM по своей RAW-маске и точкам других ракурсов."""
    points = {name: object_points(view) for name, view in views.items()}
    masks, info = {}, {}
    for name, view in views.items():
        others = [p for key, p in points.items() if key != name]
        xyz = np.concatenate(others) if others else np.empty((0, 3))
        uv, d = project(xyz, calibration[name])
        uv = uv[in_frame(uv, d)]
        own = (view['raw_mask'] == 255) & valid_xyz(view['depth'], view['xyz'])
        try:
            prompt = make_prompt(uv, own, margin=20)
        except ValueError as exc:
            # Не выдумываем объект в ракурсе, для которого нет подсказок.
            masks[name] = np.zeros_like(own)
            info[name] = {'warning': str(exc)}
            print(f'ПРЕДУПРЕЖДЕНИЕ: {name}: {exc}; пустая карта объекта.')
            continue
        result = segment_view(predictor, view, prompt, own, uv, rotate=(name != 'top'))
        masks[name] = result['mask']
        info[name] = {'box': prompt['box'], 'score': result['score'], 'flags': result['flags']}
    if not any(mask.any() for mask in masks.values()):
        raise ValueError('Не удалось получить ни одной маски объекта')
    return masks, info


def reconstruct(views, masks, calibration, reject_conflicts=False):
    """Основной алгоритм в памяти: фильтрация, RBF, проверка и итоговая глубина.

    Отдельный вход masks позволяет вызывать модуль из другого Python-кода.
    Все карты хранятся в исходной ориентации, float32, миллиметры.
    """
    if set(masks) != set(views) or set(calibration) != set(views):
        raise ValueError('Ракурсы масок, данных и калибровки должны совпадать')
    bounds = estimate_object_bounds(views)
    data = {}
    for name, view in views.items():
        filtered = prepare_depth(view, masks[name], calibration[name], bounds)
        data[name] = filtered | complete_depth(filtered, calibration[name], bounds)
    # Все проверки выполняются по исходным донорам, а не новым точкам.
    for name, src in data.items():
        status = validate_view(name, data, calibration)
        accepted = src['filled_mask'] & ((status != REJECTED) if reject_conflicts else True)
        src['status'] = status
        src['depth_restored'] = np.where(src['donor_mask'] | accepted, src['depth_completed'], 0).astype(np.float32)
    return data


def save_depth(path, depth):
    """Исходный бинарный формат: little-endian uint16, 480 строк x 640 столбцов."""
    if depth.shape != (480, 640) or not np.isfinite(depth).all() or np.any((depth < 0) | (depth > 65535)):
        raise ValueError('Некорректная карта глубины')
    # Измерения исходного uint16 сохраняются точно, дробная RBF-глубина округляется.
    np.rint(depth).astype('<u2').tofile(path)


def save_cloud(path, data, calibration):
    """Единое ASCII PLY: координаты из итоговых (округлённых) карт, в мм."""
    chunks = []
    for name, src in data.items():
        depth = np.rint(src['depth_restored'])
        v, u = np.where(depth > 0)
        chunks.append(unproject(np.column_stack((u, v)), depth[v, u], calibration[name]))
    with path.open('w', encoding='ascii') as f:
        f.write('ply\nformat ascii 1.0\n'+f'element vertex {sum(map(len, chunks))}\n'
                +'property float x\nproperty float y\nproperty float z\nend_header\n')
        for xyz in chunks:
            np.savetxt(f, xyz, fmt='%.6f')


def save_preview(path, view, src, rotate):
    """RGB, исходная глубина, восстановленная глубина, статусы новых точек."""
    good = src['depth_restored'][src['depth_restored'] > 0]
    lo, hi = np.percentile(good, [1, 99]) if len(good) else (0, 1)
    hi = max(hi, lo + 1)
    def gray(d):
        a = np.zeros(d.shape, np.uint8)
        valid = d > 0
        a[valid] = (1 + 254*np.clip((hi-d[valid])/(hi-lo), 0, 1)).astype(np.uint8)
        return np.repeat(a[..., None], 3, axis=2)
    colors = np.array([[0,0,0],[160,160,160],[50,185,115],[230,175,55],[220,75,65]], np.uint8)
    panels = [view['rgb'], gray(view['depth']), gray(src['depth_restored']), colors[src['status']]]
    if rotate:
        panels = [np.rot90(p, -1).copy() for p in panels]
    for i, (p, label) in enumerate(zip(panels, ['RGB','Original depth','Restored depth','Status'])):
        p = cv2.copyMakeBorder(p, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25,25,25))
        cv2.putText(p, label, (8,21), cv2.FONT_HERSHEY_SIMPLEX, .55, (240,240,240), 1, cv2.LINE_AA)
        panels[i] = p
    ok, encoded = cv2.imencode('.png', cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2BGR))
    if not ok:
        raise IOError(f'Не удалось сохранить {path}')
    path.write_bytes(encoded.tobytes())


def save_results(out, views, data, calibration, segmentation_info, logs=False, ply=False,
                 reject_conflicts=False, elapsed=None):
    out.mkdir(parents=True, exist_ok=True)
    report = {'units': 'mm', 'shape': [480,640], 'neighbors': NEIGHBORS, 'smoothing': SMOOTHING,
              'reject_conflicts': reject_conflicts, 'processing_seconds': elapsed, 'views': {}}
    for name, src in data.items():
        save_depth(out / f'{name}_depth.depth', src['depth_restored'])
        status = src['status']
        stats = {'donors': int(src['donor_mask'].sum()), 'repair_candidates': int(src['repair_mask'].sum()),
                 'filled': int(src['filled_mask'].sum()), 'confirmed': int((status==CONFIRMED).sum()),
                 'unverified': int((status==UNVERIFIED).sum()), 'conflicts': int((status==REJECTED).sum()),
                 'accepted_new': int(((src['depth_restored']>0)&~src['donor_mask']).sum()),
                 'calibration': calibration[name].get('source', 'fit')}
        report['views'][name] = stats | {'segmentation': segmentation_info.get(name, {})}
        print(f'{name}: измерений {stats["donors"]}, добавлено {stats["accepted_new"]}, '
              f'конфликтов {stats["conflicts"]}')
        if logs:
            save_preview(out / f'{name}_preview.png', views[name], src, name != 'top')
    if ply:
        save_cloud(out / 'restored.ply', data, calibration)
    if logs:
        (out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        serial = {k: v | {'A': v['A'].tolist(), 't': v['t'].tolist()} for k,v in calibration.items()}
        (out/'calibration.json').write_text(json.dumps(serial, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', help='ZIP или папка одного сканирования')
    p.add_argument('--out', help='Папка результатов; по умолчанию рядом со входом, *_restored')
    p.add_argument('--checkpoint', help='Путь к весам SAM ViT-B (по умолчанию рядом с main.py)')
    p.add_argument('--calibration', help='Дополнительная резервная калибровка той же установки (JSON)')
    p.add_argument('--logs', action='store_true', help='Сохранить отчёт, калибровку и диагностические PNG')
    p.add_argument('--ply', action='store_true', help='Сохранить объединённое облако restored.ply')
    p.add_argument('--reject-conflicts', action='store_true', help='Удалить конфликтующие новые точки (не по умолчанию)')
    args = p.parse_args()
    source = Path(args.input).resolve()
    out = Path(args.out).resolve() if args.out else source.with_name(source.stem + '_restored')
    if out == source or (source.is_dir() and source in out.parents) or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        p.error('Выбери новую пустую папку результатов (--out). Исходники не перезаписываются.')
    weights = Path(args.checkpoint) if args.checkpoint else ROOT / DEFAULT_WEIGHTS
    if not weights.is_file():
        p.error(f'Не найдены веса SAM ViT-B: {weights}. Укажи --checkpoint или положи веса рядом с main.py.')
    start = perf_counter()
    try:
        views = load_scan(source)
        references = (Path(args.calibration),) + REFERENCES if args.calibration else REFERENCES
        calibration = calibrate_scan(views, references)
        predictor = load_sam(weights)
        masks, info = segment_scan(views, calibration, predictor)
        data = reconstruct(views, masks, calibration, args.reject_conflicts)
        save_results(out, views, data, calibration, info, args.logs, args.ply, args.reject_conflicts, perf_counter()-start)
    except (ValueError, OSError, RuntimeError) as exc:
        p.exit(1, f'Ошибка: {exc}\n')
    print(f'Результат: {out}')


if __name__ == '__main__':
    main()
