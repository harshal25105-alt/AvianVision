# EfficientNet-B7 + CBAM for Bird Fine-Grained Classification

## Dataset layout
After preparing CUB-200-2011, arrange images like this:

data/
  train/
    001.Black_footed_Albatross/
      image1.jpg
  val/
    001.Black_footed_Albatross/
  test/
    001.Black_footed_Albatross/

Each split must contain one folder per species. The folder names must match across splits.

## Setup
```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# Install PyTorch suitable for your CUDA setup from https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

## Train
Start with a small batch size because B7 at 600x600 is memory intensive:
```bash
python train.py --data_dir data --epochs 20 --batch_size 2 --grad_accum 4 --img_size 600
```
If CUDA runs out of memory, lower `--batch_size` to 1. Keep `--grad_accum` higher to maintain an effective batch size.

## Evaluate
```bash
python evaluate.py --data_dir data --checkpoint outputs/best_model.pth --split test
```

## Predict one image
```bash
python predict.py --checkpoint outputs/best_model.pth --image path/to/bird.jpg
```

The first training run downloads official ImageNet pretrained EfficientNet-B7 weights (~255 MB). Do not claim any accuracy until you have run the experiment and evaluated on the held-out test split.
