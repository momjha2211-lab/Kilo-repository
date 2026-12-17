# Generative AI Model (PyTorch)

A character-level recurrent neural network that learns to generate text from synthetic data.

## Project structure

- `data_utils.py` — synthetic sentence generator
- `vocab.py` — character vocabulary and dataset
- `model.py` — CharRNN (embedding + LSTM + linear head)
- `train.py` — training loop and checkpoint save
- `generate.py` — text generation / inference
- `requirements.txt` — Python dependencies

## Setup

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py
```

This generates synthetic training data, trains the model, and saves `model.pt`.

## Generate text

```bash
python generate.py
```

## Customize

Edit hyperparameters in `train.py` (`epochs`, `batch_size`, `lr`, `max_len`) or in `model.py` (`embed_dim`, `hidden_dim`, `num_layers`).
