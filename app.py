import hashlib
import hmac
import io
import json
import os
import sqlite3
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel
from typing import Literal

from vision import Inspector
from mode_c import predict as predict_c
from pc12_api import CaptureNeedsReview, predict as predict_b

Mode = Literal['b','c']
Scope = Literal['operacion','demostracion']
DATABASES = {'operacion': 'inspections.db', 'demostracion': 'demostracion.db'}
DEFAULT_MODE=os.getenv('SOPA_MODE','b')
if DEFAULT_MODE not in ('b','c'):
    raise ValueError('SOPA_MODE debe ser b o c')

app = FastAPI(title='SOPA · Inspección visual PC12')
basic = HTTPBasic()
directory = Path(os.getenv('SOPA_STATE','state'))
directory.mkdir(exist_ok=True, parents=True)
root = Path(os.getenv('SOPA_MODEL','models/active'))
model = Inspector.load(root) if (root/'model.json').is_file() else None


def connect(scope: Scope = 'operacion'):
    return sqlite3.connect(directory/DATABASES[scope], timeout=20)


for scope in DATABASES:
    with closing(connect(scope)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS inspections (id TEXT PRIMARY KEY, payload TEXT NOT NULL, qa TEXT)')
        db.commit()


def auth(c: HTTPBasicCredentials = Depends(basic)):
    user = os.getenv('SOPA_USER','')
    password = os.getenv('SOPA_PASSWORD','')
    if not password or not user or not (hmac.compare_digest(c.username.encode(),user.encode()) &
                                        hmac.compare_digest(c.password.encode(),password.encode())):
        raise HTTPException(401, 'Credenciales inválidas',headers={'WWW-Authenticate':'Basic'})


def now():
    return datetime.now(timezone.utc).isoformat()


@app.get('/')
def home():
    return FileResponse(Path(__file__).with_name('index.html'))


@app.get('/operador.js', include_in_schema=False)
def operador_script():
    return FileResponse(Path(__file__).with_name('operador.js'), media_type='text/javascript')


@app.get('/examples/{sample}')
def example(sample: Literal['buenos','abolladura','desfase','desbarbado']):
    return FileResponse(Path(__file__).with_name('examples')/(sample+'.jpg'), media_type='image/jpeg')


@app.get('/health')
def health():
    return {'status':'ok'}


@app.get('/info', dependencies=[Depends(auth)])
def info(mode: Mode = DEFAULT_MODE):
    cfg = model.config if model else {}
    if mode=='b':
        config=Path(__file__).with_name('pc12_api')/'config.json'
        cfg=json.loads(config.read_text(encoding='utf-8'))
        ready=all(config.with_name(name).is_file() for name in ('encoder.pt','head.npz'))
    else:
        ready=model is not None
    return dict(equipo='SOPA',estacion='PC12',version=cfg.get('version'),mode=mode,
                modelo=cfg.get('model',cfg.get('method')),timestamp=now(),ready=ready,
                modos=['b','c'],experimental=True)


def read_image(file):
    data=file.file.read(16*1024*1024+1)
    if len(data)>16*1024*1024:
        raise HTTPException(413,'Máximo 16 MB')
    try:
        raw=Image.open(io.BytesIO(data))
        if raw.width*raw.height>24_000_000:
            raise HTTPException(413,'Máximo 24 megapíxeles')
        image=ImageOps.exif_transpose(raw).convert('RGB')
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError):
        raise HTTPException(422,'Imagen ilegible')
    return data,image


def infer(data, image, mode):
    if mode=='c' and model is None:
        raise HTTPException(503,'Falta activar un modelo entrenado con piezas confirmadas')
    if mode=='b':
        mode_config=info('b')
        if not mode_config['ready']:
            raise HTTPException(503,'Falta el modelo del modo B')
        return predict_b(data), None, mode_config['version'], None, None
    result,category=predict_c(model,image)
    return result, category, model.config['version'], model.config['dataset'], model.config['code']


def register_prediction(inference, data, started, scope, *, method=None, reason=None):
    result, category, version, dataset, code = inference
    result['inference_ms']=round((time.perf_counter()-started)*1000,3)
    key=uuid.uuid4().hex
    record=dict(id=key,timestamp=now(),estacion='PC12',sha256=hashlib.sha256(data).hexdigest(),
                version=version,dataset=dataset,code=code,category=category,roi=None,**result)
    if method:
        record['metodo']=method
    if reason:
        record['motivo_respaldo']=reason
    with closing(connect(scope)) as db:
        db.execute('INSERT INTO inspections VALUES (?,?,NULL)',(key,json.dumps(record)))
        db.commit()
    from fastapi.responses import JSONResponse
    headers={'X-Inspection-ID':key}
    if category:
        headers['X-Predicted-Category']=category
    if method:
        headers['X-Inspection-Method']=method
    return JSONResponse(result,headers=headers)


@app.post('/predict', dependencies=[Depends(auth)])
def predict(file: UploadFile = File(...), mode: Mode = DEFAULT_MODE, scope: Scope = 'operacion'):
    started=time.perf_counter()
    data,image=read_image(file)
    try:
        inference = infer(data, image, mode)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc
    return register_prediction(inference, data, started, scope)


@app.post('/predict/auto', dependencies=[Depends(auth)])
def predict_auto(file: UploadFile = File(...)):
    started=time.perf_counter()
    data,image=read_image(file)
    try:
        inference = infer(data, image, 'b')
    except CaptureNeedsReview:
        try:
            fallback = infer(data, image, 'c')
        except ValueError as exc:
            raise HTTPException(422, 'Ningún método pudo analizar la pieza. Repita la captura o solicite una revisión manual. ' + str(exc)) from exc
        except HTTPException as exc:
            if exc.status_code != 503:
                raise
            raise HTTPException(503, 'El análisis de respaldo no está disponible. Repita la captura o solicite una revisión manual.') from exc
        return register_prediction(fallback, data, started, 'operacion',
                                   method='c_respaldo', reason='segmentacion_orientacion_b')
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc
    return register_prediction(inference, data, started, 'operacion', method='b')


class Review(BaseModel):
    verdict: Literal['OK','DEFECTO']


@app.get('/history', dependencies=[Depends(auth)])
def history(scope: Scope = 'operacion', include_method: bool = False):
    with closing(connect(scope)) as db:
        rows = [dict(**json.loads(payload), qa=qa) for payload, qa in db.execute(
            'SELECT payload,qa FROM inspections ORDER BY rowid DESC LIMIT 100')]
    if not include_method:
        for row in rows:
            row.pop('metodo', None)
            row.pop('motivo_respaldo', None)
    return rows


@app.put('/review/{key}', dependencies=[Depends(auth)])
def review(key: str, action: Review, scope: Scope = 'operacion'):
    with closing(connect(scope)) as db:
        updated=db.execute('UPDATE inspections SET qa=? WHERE id=?',(action.verdict,key))
        if updated.rowcount!=1:
            raise HTTPException(404,'Inspección desconocida')
        db.commit()
    return {'id':key,'qa':action.verdict}
