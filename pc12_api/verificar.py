"""Run the packaged model on real examples and check the mode-b contract."""
import json
from io import BytesIO
from pathlib import Path

from PIL import Image

from . import CaptureNeedsReview, InvalidImage, predict, predict_with_overlay


def main():
    folder = Path(__file__).resolve().parent/'casos'
    cases=json.loads((folder/'casos.json').read_text(encoding='utf-8'))
    for case in cases:
        result, overlay = predict_with_overlay((folder/case['foto']).read_bytes())
        assert set(result)=={'verdict','confidence','mode','detections','image_size','inference_ms'}
        assert result['mode']=='b' and result['verdict']==case['verdict']
        p=result['confidence'] if result['verdict']=='DEFECTO' else 1-result['confidence']
        assert abs(p-case['score']) < 1e-4
        assert result['inference_ms']>0
        w,h=result['image_size']
        with Image.open(BytesIO(overlay)) as image:
            assert image.size==(w,h)
        if case['cajas_requeridas']:
            assert result['detections']
        if result['verdict']=='OK':
            assert not result['detections']
        for detection in result['detections']:
            x,y,bw,bh=detection['bbox']
            assert 0<=x<x+bw<=w and 0<=y<y+bh<=h and 0<=detection['score']<=1
        print(json.dumps(dict(foto=case['foto'],etiqueta_equipo=case['etiqueta_equipo'],**result),ensure_ascii=False))
    try:
        predict(b'imagen no valida')
    except InvalidImage:
        pass
    else:
        raise AssertionError('La entrada inválida debería rechazarse.')
    blank=BytesIO()
    Image.new('RGB',(320,240),'white').save(blank,format='PNG')
    try:
        predict(blank.getvalue())
    except CaptureNeedsReview:
        pass
    else:
        raise AssertionError('La captura sin producto debería solicitar revisión.')


if __name__=='__main__':
    main()
