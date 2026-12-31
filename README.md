# OrbitCover

Classify a small RGB satellite image into one of ten EuroSAT land-cover classes. The FastAPI demo returns the three highest-scoring classes and runs on a CPU.

![Local classification interface](preview.png)

## How much does a frozen CNN add?

| Approach | Held-out macro F1 |
| --- | ---: |
| Extra Trees on per-channel RGB histograms | 77.56% |
| Frozen ResNet-18 with standardized features and L2 logistic regression | **92.81%** |

The second model scored **93.04% accuracy**, 92.77% macro precision and 92.88% macro recall on 4,050 test images. The two approaches differ in both feature extractor and classifier. This comparison measures the entire pipeline.

## Evaluation design

- Read 27,000 EuroSAT RGB tiles, check for identical resized pixels and stratify into 18,899 training, 4,051 validation and 4,050 test images using seed 42. [Inspect split membership](splits.csv).
- Resize the RGB tiles to 128 × 128, normalize by ImageNet channel statistics, remove the pretrained classification head and use the resulting 512 pooled features. The encoder remains frozen.
- Fit standardization on the training split. Choose regularization with validation macro F1 across four candidate C values. C = 0.01 scored 92.71% on validation. Only the final model and fixed baseline are evaluated on test data.
- Inspect [metrics](metrics.json), [per-class precision and recall](per_class.csv) and the [confusion matrix](confusion.csv). Rows are true classes. The model labelled 19 river tiles as highway. Both classes can contain narrow linear features. Test that explanation by inspecting errors before changing the model.

The split is image-level. Locations may be related, and the result does not establish generalization to an unseen region. Scores are uncalibrated. This is a local research demo, not a geographic mapping service.

## Run from source

Use Python 3.13 in an isolated environment. Fetch weights and data from the original providers. The first two scripts may take several minutes.

```sh
python -m pip install -r requirements.txt
python download.py
python extract.py
python train.py
python -m unittest -v
python -m uvicorn api:app --host 127.0.0.1 --port 8011
```

Open http://127.0.0.1:8011 for the demo or /docs for the API. Select a small JPG or PNG tile from the downloaded archive. The example in the screenshot is Residential_100.jpg from EuroSAT. For the API, POST raw image bytes to /predict with Content-Type application/octet-stream. The handler accepts up to 4 MB. Only load model files you trained or trust.

## Sources

[EuroSAT RGB, Helber et al.](https://zenodo.org/records/7711810) uses Sentinel-2 imagery. See the [dataset paper](https://arxiv.org/abs/1709.00029) for collection details. The encoder comes from the [ONNX Model Zoo ResNet collection](https://github.com/onnx/models/tree/main/validated/vision/classification/resnet). Source URLs and file checksums are recorded in sources.json. Raw imagery and pretrained weights remain with their publishers.
