# PhysQuery

Main-experiment implementation for traffic forecasting with Koopman-guided temporal and spatial querying.

## Release scope

This repository provides the full model, six dataset configurations, training and checkpoint evaluation. Other experiments are described in [the protocol guide](docs/additional_experiments.md). Plotting code and figure assets are not distributed. Ablation and hyperparameter-search experiment scripts are not included.

## Main configuration

The released configuration is **random_gpt2**, with six GPT-2 blocks per branch and ST-MoE Top-K = 2. The last two blocks are fully trainable. In the first four blocks, attention/MLP weights are frozen while layer normalization remains trainable. Positional embeddings and physics gates remain trainable. RevIN is not used.

The backbone is first loaded from the distilgpt2 resource to preserve architecture and initialization order. Its retained Transformer weights are then randomly reinitialized. This is not the pretrained-weight experiment. Dataset-specific settings, including PeMS08 EMA and periodic anchors, are preserved in `configs/`.

## Setup

The experiment environment used Python 3.10, PyTorch 2.5.1, NumPy 1.26.4 and Transformers 4.49.0. Install a CUDA-compatible PyTorch build for your machine.

```bash
python -m pip install -r requirements.txt
python scripts/prepare_backbone.py
```

Prepare the data as explained in [datasets.md](docs/datasets.md). Run commands from the repository root.

## Train and test

```bash
python tools/main.py --config configs/PEMS08.json --tag PEMS08_main
```

Replace `PEMS08` with `PEMS03`, `PEMS04`, `PEMS07`, `METR-LA` or `PEMS-BAY`. Alternatively run `bash scripts/train_main.sh PEMS08`.

Training selects a checkpoint by validation MAE and automatically evaluates it on the test split. Outputs appear under `experiments/<tag>_<timestamp>/`: `best_model.pt`, `config_used.json`, `test_metrics.json` and the training log. Training runs up to 50 epochs with validation early stopping. The released main configurations use seed 42.

Evaluate an existing checkpoint without retraining:

```bash
python evaluate.py --config configs/PEMS08.json --checkpoint experiments/YOUR_RUN/best_model.pt --output results/PEMS08_test.json
```

Both entry points report overall metrics and prediction steps 3, 6 and 12. `mape_pct` is expressed as a percentage. Overall metrics are computed over all 12 prediction steps, not by averaging only the three reported horizons. Metrics use the original scale of channel 0 and exclude non-positive targets. Normalization statistics use training-window inputs only.

For a different data or backbone location:

```bash
python tools/main.py --config configs/PEMS08.json --tag PEMS08_main --opts data.data_dir=/your/data model.gpt2_path=/your/distilgpt2
```

Dataset contents, ordering and split definitions must match for numerical comparison. Hardware and floating-point behavior can also affect retraining. No trained checkpoints or raw traffic datasets are distributed in this release.

## Implementation dependencies

The Transformer architecture uses Hugging Face Transformers and the distilgpt2 model resource. Their upstream licenses apply to those dependencies. This repository does not redistribute their pretrained weights.
