"""CPU inference for the PC12 mode-b prototype."""
import json
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

from .preprocess import classify_maps, output, project, segment_current, square

register_heif_opener()
ROOT = Path(__file__).resolve().parent


class InvalidImage(ValueError):
    """The API adapter should return HTTP 422 for this input."""


class CaptureNeedsReview(ValueError):
    """The API adapter should ask for a new capture with HTTP 422."""


@lru_cache(maxsize=1)
def _load():
    config = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    torch.set_num_threads(config['cpu_threads'])
    cv2.setNumThreads(2)
    encoder = torch.jit.load(str(ROOT / 'encoder.pt'), map_location='cpu').eval()
    with np.load(ROOT / 'head.npz', allow_pickle=False) as weights:
        return config, encoder, weights['coef'], weights['offset']


def _decode(content):
    try:
        with Image.open(BytesIO(content)) as photo:
            if photo.width * photo.height > 16_000_000 or min(photo.size) < 128:
                raise InvalidImage('Se requieren 128 px por lado como mínimo y hasta 16 MP.')
            return np.asarray(ImageOps.exif_transpose(photo).convert('RGB'))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise InvalidImage('No se pudo decodificar la imagen.') from exc


def _predict(content):
    config, encoder, coef, bias = _load()
    start = perf_counter()
    original = _decode(content)
    cv2.setRNGSeed(config['segmentation_seed'])
    seg, _ = segment_current(original)
    if seg is None:
        raise CaptureNeedsReview('No se pudo segmentar y orientar la cacha. Repite la captura.')
    image, (y, x, h, w) = square(seg.model_image, config['input_side'])
    with torch.inference_mode():
        features = encoder(torch.from_numpy(image).unsqueeze(0))[0].numpy()
    p, _, grad = classify_maps(features, coef, bias)
    side = config['input_side']
    heat = project(cv2.resize(grad, (side, side))[y:y+h, x:x+w], seg)
    defective = p >= config['threshold']
    _, overlay, boxes = output(seg.image, seg, heat, None if defective else float('inf'))
    oh, ow = original.shape[:2]
    ph, pw = seg.image.shape[:2]
    peak = float(heat.max())
    detections = []
    for x, y, w, h in boxes:
        left, top = int(x*ow/pw), int(y*oh/ph)
        right = min(ow, int(np.ceil((x+w)*ow/pw)))
        bottom = min(oh, int(np.ceil((y+h)*oh/ph)))
        detections.append(dict(bbox=[left, top, right-left, bottom-top],
                               score=float(heat[y:y+h, x:x+w].max())/peak))
    return dict(verdict='DEFECTO' if defective else 'OK', confidence=p if defective else 1-p,
                mode='b', detections=detections, image_size=[ow,oh],
                inference_ms=round(1000*(perf_counter()-start),2)), overlay


def predict(image_bytes: bytes) -> dict:
    """Return only the PC12 /predict JSON response."""
    return _predict(image_bytes)[0]


def predict_with_overlay(image_bytes: bytes) -> tuple[dict, bytes]:
    """Return the same response and an annotated JPEG for local display."""
    result, overlay = _predict(image_bytes)
    w,h=result['image_size']
    if overlay.shape[:2] != (h,w):
        overlay=cv2.resize(overlay,(w,h))
    stream=BytesIO()
    Image.fromarray(overlay).save(stream,format='JPEG',quality=88)
    return result, stream.getvalue()
