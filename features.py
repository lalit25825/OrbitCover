"""Extract RGB histograms and frozen ResNet-18 pooled features on CPU."""
from pathlib import Path
import io
import numpy as np
from PIL import Image
import onnxruntime as ort
import onnx

DATA = Path(__file__).resolve().parent / "data"
SIDE = 128

def rgb(raw):
    with Image.open(io.BytesIO(raw)) as im:
        if im.width*im.height > 16_000_000:
            raise ValueError("Image too large")
        return np.asarray(im.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BILINEAR))

def encoder():
    model = onnx.load(DATA / "resnet.onnx")
    # A fully convolutional backbone with global pooling supports smaller inputs.
    # Remove the ImageNet classification head and expose its 512-D input.
    assert model.graph.node[-1].op_type == "Gemm"
    head = model.graph.node.pop()
    del model.graph.output[:]
    model.graph.output.append(onnx.helper.make_tensor_value_info(
        head.input[0], onnx.TensorProto.FLOAT, ["N", 512]))
    for dim in model.graph.input[0].type.tensor_type.shape.dim[2:]:
        dim.dim_value = SIDE
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 5
    cfg.log_severity_level = 3
    return ort.InferenceSession(model.SerializeToString(), cfg, providers=["CPUExecutionProvider"])

def encode(net, images):
    x = np.asarray(images, dtype=np.float32) / 255
    x -= np.array([.485, .456, .406], dtype=np.float32)
    x /= np.array([.229, .224, .225], dtype=np.float32)
    return net.run(None, {"data":x.transpose(0,3,1,2).copy()})[0]

def hist(im):
    return np.concatenate([np.bincount(channel.ravel()//8, minlength=32)
                           for channel in im.transpose(2,0,1)]) / (SIDE*SIDE)

