"""Local inference from a cropped aerial tile. No image is persisted."""
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Body
from fastapi.responses import FileResponse
from PIL import Image
from features import encoder, encode, DATA, rgb

app=FastAPI(title='OrbitCover',version='1.0')
net=encoder()
model=joblib.load(DATA/'head.joblib')

@app.get('/',include_in_schema=False)
def index():
    return FileResponse(DATA.parent/'demo.html')

@app.post('/predict')
def predict(content:bytes=Body(media_type='application/octet-stream')):
    if len(content)>4_000_000:
        raise HTTPException(413,'Maximum file size is 4 MB.')
    try:
        x=rgb(content)
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(422,'Supply a valid, small RGB image.')
    scores=model.predict_proba(encode(net,[x]))[0]
    return dict(results=[dict(label=model.classes_[i],score=float(scores[i])) for i in np.argsort(-scores)[:3]])

