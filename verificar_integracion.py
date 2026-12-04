"""Bounded HTTP smoke test and visual evidence for both modes."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT=Path(__file__).resolve().parent
SAMPLES=('buenos','abolladura','desfase','desbarbado')


def test(url, user, password, evidence, retries=45):
    if evidence is not None:
        evidence.mkdir(parents=True, exist_ok=False)
    results=[]
    auth=(user,password)
    with httpx.Client(base_url=url, timeout=httpx.Timeout(15,connect=2),trust_env=False) as api:
        for _ in range(retries):
            try:
                if api.get('/health',timeout=2).json()=={'status':'ok'}:
                    break
            except (httpx.HTTPError,ValueError):
                pass
            time.sleep(1)
        else:
            raise RuntimeError('El servicio local no respondió a /health.')
        assert api.get('/').status_code==200
        assert api.get('/info').status_code==401
        assert api.post('/predict',files={'file':b'invalido'}).status_code==401
        assert api.get('/history').status_code==401
        assert api.get('/info',auth=auth).json()['mode']=='b'
        assert api.post('/predict',files={'file':b'invalido'},auth=auth).status_code==422
        assert api.post('/predict?mode=a',files={'file':b'invalido'},auth=auth).status_code==422
        default=api.post('/predict',files={'file':('buenos.jpg',(ROOT/'examples'/'buenos.jpg').read_bytes(),'image/jpeg')},auth=auth)
        assert default.status_code==200 and default.json()['mode']=='b',default.text
        for mode in ('b','c'):
            info=api.get('/info',params={'mode':mode},auth=auth).json()
            assert info['mode']==mode and info['ready'] and info['estacion']=='PC12'
            for name in SAMPLES:
                path=ROOT/'examples'/f'{name}.jpg'
                example=api.get(f'/examples/{name}')
                assert example.status_code==200 and example.content==path.read_bytes()
                response=api.post('/predict',params={'mode':mode},files={'file':(path.name,path.read_bytes(),'image/jpeg')},auth=auth)
                if response.status_code==422 and mode=='b' and 'cacha' in response.text:
                    results.append(dict(modo=mode,foto=path.name,status=422,respuesta=response.json()))
                    continue
                assert response.status_code==200,response.text
                result=response.json()
                assert set(result)=={'verdict','confidence','mode','detections','image_size','inference_ms'}
                assert result['mode']==mode and result['verdict'] in ('OK','DEFECTO')
                assert 0<=result['confidence']<=1 and result['inference_ms']>0
                key=response.headers['X-Inspection-ID']
                update=api.put('/review/'+key,json={'verdict':'OK'},auth=auth)
                assert update.json()=={'id':key,'qa':'OK'}
                record=next(r for r in api.get('/history',auth=auth).json() if r['id']==key)
                assert record['mode']==mode and record['qa']=='OK'
                category=response.headers.get('X-Predicted-Category')
                results.append(dict(modo=mode,foto=path.name,status=200,clase_predicha=category,respuesta=result))
                with Image.open(path) as src:
                    image=ImageOps.exif_transpose(src).convert('RGB')
                assert list(image.size)==result['image_size']
                draw=ImageDraw.Draw(image)
                w,h=image.size
                for det in result['detections']:
                    fields={'bbox','score'}|({'label'} if mode=='c' else set())
                    assert set(det)==fields
                    if mode=='c':
                        assert det['label']=={'Abolladura':'abolladura','Desfase':'desfase','Mal desbarbado':'mal_desbarbado'}[category]
                    x,y,bw,bh=det['bbox']
                    assert 0<=x<x+bw<=w and 0<=y<y+bh<=h and 0<=det['score']<=1
                    width=max(3,round(w*.006))
                    draw.rectangle((x,y,x+bw-1,y+bh-1),outline='#ffbd35',width=width)
                    draw.text((x,max(0,y-17)),det.get('label','región sospechosa'),fill='#ffbd35',
                              stroke_width=2,stroke_fill='black',font=ImageFont.load_default(size=16))
                if evidence:
                    image.save(evidence/f'{mode}_{name}.jpg',quality=94)
        # La opción de demostración usa los mismos modelos sin tocar el historial operativo.
        params = {'scope': 'demostracion'}
        sample = ROOT/'examples'/'buenos.jpg'
        demo = api.post('/predict', params=params, auth=auth,
                        files={'file': (sample.name, sample.read_bytes(), 'image/jpeg')})
        assert demo.status_code == 200 and demo.json()['mode'] == 'b', demo.text
        demo_id = demo.headers['X-Inspection-ID']
        default_id = default.headers['X-Inspection-ID']
        assert demo.json().keys() == default.json().keys()
        assert demo.json()['verdict'] == default.json()['verdict']
        operaciones = api.get('/history', auth=auth).json()
        demostraciones = api.get('/history', params=params, auth=auth).json()
        assert default_id in {row['id'] for row in operaciones}
        assert demo_id not in {row['id'] for row in operaciones}
        assert demo_id in {row['id'] for row in demostraciones}
        assert default_id not in {row['id'] for row in demostraciones}
        assert api.put('/review/'+demo_id, json={'verdict': 'OK'}, auth=auth).status_code == 404
        assert api.put('/review/'+default_id, params=params, json={'verdict': 'OK'}, auth=auth).status_code == 404
        review = api.put('/review/'+demo_id, params=params, json={'verdict': 'OK'}, auth=auth)
        assert review.status_code == 200 and review.json() == {'id': demo_id, 'qa': 'OK'}
        assert any(row['id'] == demo_id and row['qa'] == 'OK'
                   for row in api.get('/history', params=params, auth=auth).json())
        print('Historial y revisión de demostración aislados de operación', flush=True)
    if evidence:
        (evidence/'respuestas.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    for r in results:
        print(r['modo'],r['foto'],r['status'],r['respuesta'].get('verdict'),r.get('clase_predicha'),
              [box['bbox'] for box in r['respuesta'].get('detections',[])],flush=True)
    assert any(r['modo']=='b' and r['respuesta'].get('detections') for r in results)
    assert any(r['modo']=='c' and r['respuesta'].get('detections') for r in results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url')
    parser.add_argument('--port',type=int,default=18762)
    parser.add_argument('--evidencia',type=Path,help='Carpeta nueva para guardar los resultados de esta ejecución.')
    args=parser.parse_args()
    if args.url:
        test(args.url,os.environ['SOPA_USER'],os.environ['SOPA_PASSWORD'],args.evidencia)
        return
    with TemporaryDirectory() as state:
        env=dict(os.environ,SOPA_STATE=state,SOPA_USER='prueba-local',SOPA_PASSWORD='solo-prueba-local',
                 SOPA_MODE='b',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        proc=subprocess.Popen([sys.executable,'-m','uvicorn','app:app','--host','127.0.0.1',
                               '--port',str(args.port),'--log-level','warning'],cwd=ROOT,env=env)
        try:
            test(f'http://127.0.0.1:{args.port}',env['SOPA_USER'],env['SOPA_PASSWORD'],args.evidencia)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


if __name__=='__main__':
    main()
