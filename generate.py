import torch
import torch.nn.functional as F

from vocab import CharVocab
from model import CharRNN


def load_model(model_path="model.pt", device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    vocab = CharVocab.__new__(CharVocab)
    vocab.idx2char = checkpoint["vocab"]["idx2char"]
    vocab.char2idx = checkpoint["vocab"]["char2idx"]
    vocab.special_tokens = checkpoint["vocab"]["special_tokens"]
    vocab.pad_idx = vocab.char2idx["<pad>"]
    vocab.sos_idx = vocab.char2idx["<sos>"]
    vocab.eos_idx = vocab.char2idx["<eos>"]
    vocab.unk_idx = vocab.char2idx["<unk>"]

    model = CharRNN(len(vocab)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, vocab, device


def generate(
    model,
    vocab,
    device,
    prompt="",
    max_new_chars=80,
    temperature=1.0,
    top_k=None,
):
    model.eval()
    input_ids = [vocab.sos_idx] + [
        vocab.char2idx.get(c, vocab.unk_idx) for c in prompt
    ]
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    hidden = model.init_hidden(1, device)
    generated = list(input_ids)

    with torch.no_grad():
        logits, hidden = model(input_tensor, hidden)
        next_logits = logits[0, -1] / temperature
        if top_k is not None:
            v, idx = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            mask = torch.full_like(next_logits, float("-inf"))
            next_logits = mask.scatter(0, idx, v)
        probs = F.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1).item()
        generated.append(next_id)

        input_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
        for _ in range(max_new_chars):
            logits, hidden = model(input_tensor, hidden)
            next_logits = logits[0, -1] / temperature
            if top_k is not None:
                v, idx = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                mask = torch.full_like(next_logits, float("-inf"))
                next_logits = mask.scatter(0, idx, v)
            probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1).item()
            if next_id == vocab.eos_idx:
                break
            generated.append(next_id)
            input_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)

    return vocab.decode(generated, stop_at_eos=True)


if __name__ == "__main__":
    model, vocab, device = load_model()
    for prompt in ["", "the ", "hello ", "python "]:
        print(f"Prompt: {prompt!r} -> {generate(model, vocab, device, prompt=prompt)!r}")
