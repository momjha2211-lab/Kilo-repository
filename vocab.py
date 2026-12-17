import os


class CharVocab:
    def __init__(self, sentences, special_tokens=("<pad>", "<sos>", "<eos>", "<unk>")):
        chars = set()
        for s in sentences:
            chars.update(s)
        self.special_tokens = list(special_tokens)
        self.idx2char = self.special_tokens + sorted(chars)
        self.char2idx = {c: i for i, c in enumerate(self.idx2char)}
        self.pad_idx = self.char2idx["<pad>"]
        self.sos_idx = self.char2idx["<sos>"]
        self.eos_idx = self.char2idx["<eos>"]
        self.unk_idx = self.char2idx["<unk>"]

    def __len__(self):
        return len(self.idx2char)

    def encode(self, s, add_sos_eos=True, max_len=None):
        ids = []
        if add_sos_eos:
            ids.append(self.sos_idx)
        for c in s:
            ids.append(self.char2idx.get(c, self.unk_idx))
        if add_sos_eos:
            ids.append(self.eos_idx)
        if max_len is not None:
            if len(ids) > max_len:
                ids = ids[:max_len]
                ids[-1] = self.eos_idx
            else:
                ids = ids + [self.pad_idx] * (max_len - len(ids))
        return ids

    def decode(self, ids, stop_at_eos=True):
        chars = []
        for i in ids:
            if i == self.pad_idx:
                continue
            if i == self.eos_idx:
                if stop_at_eos:
                    break
                continue
            if i == self.sos_idx:
                continue
            chars.append(self.idx2char[i])
        return "".join(chars)


class CharDataset:
    def __init__(self, sentences, vocab, max_len=None):
        self.vocab = vocab
        self.max_len = max_len
        self.samples = []
        for s in sentences:
            ids = vocab.encode(s, add_sos_eos=True, max_len=max_len)
            self.samples.append(ids)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ids = self.samples[idx]
        input_ids = ids[:-1]
        target_ids = ids[1:]
        return input_ids, target_ids

    def collate(self, batch):
        inputs = [b[0] for b in batch]
        targets = [b[1] for b in batch]
        max_len = max(len(x) for x in inputs)
        pad = self.vocab.pad_idx
        inputs_padded = [x + [pad] * (max_len - len(x)) for x in inputs]
        targets_padded = [x + [pad] * (max_len - len(x)) for x in targets]
        import torch
        return (
            torch.tensor(inputs_padded, dtype=torch.long),
            torch.tensor(targets_padded, dtype=torch.long),
        )
