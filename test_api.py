import io, unittest
from fastapi.testclient import TestClient
from PIL import Image
from api import app

class TestCover(unittest.TestCase):
    def test_images(self):
        c=TestClient(app)
        def send(raw):
            return c.post('/predict',content=raw,headers={'Content-Type':'application/octet-stream'})
        sample=io.BytesIO()
        Image.new('RGB',(64,64),'green').save(sample,format='PNG')
        data=send(sample.getvalue()).json()['results']
        self.assertEqual(len(data),3)
        self.assertTrue(1>=data[0]['score']>=data[1]['score']>=data[2]['score']>=0)
        self.assertEqual(send(b'not an image').status_code,422)
        self.assertEqual(send(b'0'*4000001).status_code,413)

