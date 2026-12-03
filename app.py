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

app = FastAPI(title='SOPA · Inspección visual PC12')
basic = HTTPBasic()
directory = Path(os.getenv('SOPA_STATE','state'))
directory.mkdir(exist_ok=True, parents=True)
root = Path(os.getenv('SOPA_MODEL','models/active'))
model = Inspector.load(root) if (root/'model.json').is_file() else None


def connect():
    return sqlite3.connect(directory/'inspections.db', timeout=20)


with closing(connect()) as db:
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


@app.get('/examples/{sample}')
def example(sample: Literal['buenos','abolladura','desfase','desbarbado']):
    return FileResponse(Path(__file__).with_name('examples')/(sample+'.jpg'), media_type='image/jpeg')


@app.get('/health')
def health():
    return {'status':'ok'}


@app.get('/info', dependencies=[Depends(auth)])
def info():
    cfg = model.config if model else {}
    return dict(equipo='SOPA',estacion='PC12',version=cfg.get('version'),mode=cfg.get('mode'),
                modelo=cfg.get('method'),timestamp=now(),ready=model is not None)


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


@app.post('/predict', dependencies=[Depends(auth)])
def predict(file: UploadFile = File(...)):
    data,image=read_image(file)
    if model is None:
        raise HTTPException(503,'Falta activar un modelo entrenado con piezas confirmadas')
    started=time.perf_counter()
    try:
        result=model.predict(image)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc
    result['inference_ms']=round((time.perf_counter()-started)*1000,3)
    key=uuid.uuid4().hex
    record=dict(id=key,timestamp=now(),estacion='PC12',sha256=hashlib.sha256(data).hexdigest(),
                version=model.config['version'],dataset=model.config['dataset'],code=model.config['code'],
                roi=None,**result)
    with closing(connect()) as db:
        db.execute('INSERT INTO inspections VALUES (?,?,NULL)',(key,json.dumps(record)))
        db.commit()
    from fastapi.responses import JSONResponse
    return JSONResponse(result,headers={'X-Inspection-ID':key})


class Review(BaseModel):
    verdict: Literal['OK','DEFECTO']


@app.get('/history', dependencies=[Depends(auth)])
def history():
    with closing(connect()) as db:
        return [dict(**json.loads(payload),qa=qa) for payload,qa in db.execute(
            'SELECT payload,qa FROM inspections ORDER BY rowid DESC LIMIT 100')]


@app.put('/review/{key}', dependencies=[Depends(auth)])
def review(key: str, action: Review):
    with closing(connect()) as db:
        updated=db.execute('UPDATE inspections SET qa=? WHERE id=?',(action.verdict,key))
        if updated.rowcount!=1:
            raise HTTPException(404,'Inspección desconocida')
        db.commit()
    return {'id':key,'qa':action.verdict}
