from pathlib import Path
import os
import tempfile
import unittest

from fastapi.testclient import TestClient

state=tempfile.TemporaryDirectory()
os.environ.update(SOPA_STATE=state.name,SOPA_USER='qa',SOPA_PASSWORD='local-fixture')
import app

class TestServicio(unittest.TestCase):
    def setUp(self):
        self.api=TestClient(app.app)
        self.auth=('qa','local-fixture')

    def test_estado(self):
        self.assertEqual(self.api.get('/health').json(),{'status':'ok'})
        self.assertEqual(self.api.get('/info').status_code,401)
        self.assertTrue(self.api.get('/info',auth=self.auth).json()['ready'])

    def test_predicciones_y_revision(self):
        for p in sorted(Path('examples').glob('*.jpg')):
            data=p.read_bytes()
            self.assertEqual(self.api.post('/predict',files={'file':data}).status_code,401)
            resp=self.api.post('/predict',files={'file':data},auth=self.auth)
            self.assertEqual(resp.status_code,200)
            v=resp.json()
            self.assertIn(v['category'],app.model.config['classes'])
            self.assertEqual(v['verdict'],'OK' if v['category']=='Buenos' else 'DEFECTO')
            self.assertNotIn('detections',v)
            self.assertTrue(0<=v['confidence']<=1)
            key=resp.headers['X-Inspection-ID']
            self.api.put('/review/'+key,auth=self.auth,json={'verdict':'OK'})
            row=next(r for r in self.api.get('/history',auth=self.auth).json() if r['id']==key)
            self.assertEqual((row['verdict'],row['category'],row['qa']),(v['verdict'],v['category'],'OK'))

    def test_imagen_invalida(self):
        self.assertEqual(self.api.post('/predict',files={'file':b'bad'},auth=self.auth).status_code,422)
