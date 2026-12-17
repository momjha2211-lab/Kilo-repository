import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from vocab import CharVocab, CharDataset
from model import CharRNN
from data_utils import generate_sentences, save_sentences, load_sentences


def train(
    data_path="data/sentences.txt",
    model_path="model.pt",
    epochs=10,
    batch_size=32,
    lr=1e-3,
    max_len=40,
    seed=42,
):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(os.path.dirname(data_path) or ".", exist_ok=True)
    if not os.path.exists(data_path):
        sentences = generate_sentences(n=3000, seed=seed)
        save_sentences(sentences, data_path)
    else:
        sentences = load_sentences(data_path)

    vocab = CharVocab(sentences)
    dataset = CharDataset(sentences, vocab, max_len=max_len)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, collate_fn=dataset.collate
    )

    model = CharRNN(len(vocab)).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        start = time.time()
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            hidden = model.init_hidden(inputs.size(0), device)
            hidden = tuple(h.detach() for h in hidden)

            optimizer.zero_grad()
            logits, _ = model(inputs, hidden)
            loss = criterion(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(
            f"Epoch {epoch}/{epochs} - loss: {avg_loss:.4f} - "
            f"time: {time.time() - start:.2f}s"
        )

    torch.save(
        {
            "model_state": model.state_dict(),
            "vocab": {
                "idx2char": vocab.idx2char,
                "char2idx": vocab.char2idx,
                "special_tokens": vocab.special_tokens,
            },
            "max_len": max_len,
        },
        model_path,
    )
    print(f"Saved model to {model_path}")
    return model, vocab


if __name__ == "__main__":
    train()
