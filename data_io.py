"""Чтение одного сканирования из папки или ZIP-архива."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import cv2
import numpy as np

WIDTH, HEIGHT = 640, 480


def read_depth(data):
    """DEPTH: байты -> карта глубины (480, 640), в мм."""
    if len(data) != WIDTH * HEIGHT * 2:
        raise ValueError(f'Некорректный размер DEPTH: {len(data)} байт')
    return np.frombuffer(data, dtype='<u2').reshape(HEIGHT, WIDTH).astype(np.float32)


def read_mask(data):
    """RAW: байты -> предварительная маска (480, 640)."""
    if len(data) != WIDTH * HEIGHT:
        raise ValueError(f'Некорректный размер RAW: {len(data)} байт')
    return np.frombuffer(data, dtype=np.uint8).reshape(HEIGHT, WIDTH).copy()


def read_ply(data):
    """ASCII PLY данного набора -> массив мировых XYZ (480, 640, 3)."""
    stream = BytesIO(data)
    header = []
    for line in stream:
        header.append(line.strip())
        if line.strip() == b'end_header':
            break
    else:
        raise ValueError('Не найден конец заголовка PLY')
    if (b'format ascii 1.0' not in header or
            f'element vertex {WIDTH * HEIGHT}'.encode() not in header):
        raise ValueError('Ожидался организованный ASCII PLY')
    xyz = np.loadtxt(stream, dtype=np.float64)
    if xyz.shape != (WIDTH * HEIGHT, 3):
        raise ValueError(f'Неожиданная форма PLY: {xyz.shape}')
    return xyz.reshape(HEIGHT, WIDTH, 3)


def read_rgb(data):
    """OpenCV декодирует BGR; сразу переводим в RGB для SAM."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.shape != (HEIGHT, WIDTH, 3):
        raise ValueError('Ожидалась фотография 640 x 480')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _load_views(names, read_bytes):
    views = {}
    for name in sorted(names):
        if not name.endswith('_depth.depth'):
            continue
        prefix = name[:-len('_depth.depth')]
        view = prefix.rsplit('/', 1)[-1]
        if view in views:
            raise ValueError(f'Ракурс {view} повторяется. Передай только одно сканирование.')
        views[view] = {
            'depth': read_depth(read_bytes(name)),
            'raw_mask': read_mask(read_bytes(prefix + '_mask.raw')),
            'rgb': read_rgb(read_bytes(prefix + '_photo.jpg')),
            'xyz': read_ply(read_bytes(prefix + '_raw_pc.ply')),
        }
    if not views:
        raise ValueError('Не найдено ни одного файла *_depth.depth')
    return views


def load_scan(path):
    """Словарь: название ракурса -> его четыре массива. Без списка камер."""
    path = Path(path)
    if path.is_dir():
        names = [p.relative_to(path).as_posix() for p in path.rglob('*_depth.depth')]
        return _load_views(names, lambda name: (path / name).read_bytes())
    if path.suffix.lower() == '.zip':
        with ZipFile(path) as archive:
            return _load_views(archive.namelist(), archive.read)
    raise ValueError('Передай папку одного сканирования или ZIP-архив')
