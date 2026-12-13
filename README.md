# AI Prediction Tool

Estimate the age of each face in an image.

```sh
uv run ai-prediction-tool age --file path/to/image.png --detector yunet --age-model mivolo-v2
```

## Available Models

### Face Detection Models
- `yunet`
- `haar`

### Age Prediction Models
- `dex`
- `mivolo-v2` estimates age from the detected face. On first use it downloads the 118 MB model to `models/`. [MiVOLO v2](https://huggingface.co/iitolstykh/mivolo_v2) · [Age-only ONNX export](https://huggingface.co/Sam-Apostel/mivolo-v2-age-onnx)
