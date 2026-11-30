# MAPLE

Learning Audio Representations through Shared Region Alignment and Masked Latent Prediction.

```bash
python -m pip install -r requirements.txt
python -m maple assets --models audiomosaic
python -m maple prepare audioset segments.csv class_labels_indices.csv clips.csv data/as2m/train.jsonl --split pretrain
torchrun --standalone --nproc-per-node=4 -m maple pretrain --init assets/audiomosaic/model.safetensors --train data/as2m/train.jsonl --out runs/maple
python -m maple prepare esc50 data/ESC-50 data/esc50
torchrun --standalone --nproc-per-node=4 -m maple finetune --config configs/esc50.json --encoder runs/maple/final.pt --train data/esc50/fold1/train.jsonl --out runs/fold1
python -m maple evaluate --checkpoint runs/fold1/final.pt --test data/esc50/fold1/test.jsonl --output runs/fold1/score.json
```

Use Python 3.11+ with matching PyTorch and torchaudio builds. Supply local recordings. In `clips.csv`, use columns `id,wav` and IDs of the form `VIDEO_STARTMS`. Repeat ESC-50 for folds 1–5, then run `python -m maple aggregate runs/fold*/score.json`.

Fine-tuning exports the final scheduled update. Frozen linear heads can use a separate validation split. Run `python -m maple --help` for probes, ablations and representation analyses.
