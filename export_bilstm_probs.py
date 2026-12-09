"""Re-run BiLSTM inference from the saved checkpoint and write val/test probability files
in the same format as DeepSeek's (prob_* + true_*), row-aligned with data/processed/{val,test}.csv"""
import re, html, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
ROOT = Path(sys.argv[1]); CK = ROOT / "checkpoints_BiLSTM"
LABELS = ["anger", "fear", "joy", "sadness", "surprise"]
inf = json.load(open(CK / "inference_config.json")); mcfg = json.load(open(CK / "model_config.json"))
token2idx = json.load(open(CK / "vocab.json")); PREP = inf["preprocessing"]; MAX_LEN = inf["max_len"]

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I); MENTION_RE = re.compile(r"@\w+"); HASHTAG_RE = re.compile(r"#(\w+)")
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])"); REPEAT_RE = re.compile(r"(.)\1{2,}")
NOISE_RE = re.compile(r"[\"“”‘()\[\]{}*_=+|\\/~^`<>#@$%&:;.,\-]"); LONE_APOS = re.compile(r"(?<!\w)'|'(?!\w)")
WS_RE = re.compile(r"\s+"); TOKEN_RE = re.compile(r"\w+(?:'\w+)*|[!?]|[^\w\s]")
def preprocess_text(text, cfg=PREP):
    t = html.unescape(str(text)); t = t.replace("’", "'").replace("`", "'")
    if cfg["remove_urls"]: t = URL_RE.sub(" ", t)
    t = MENTION_RE.sub(f" {cfg['mention_token']} ", t)
    if cfg["split_camel_hashtags"]: t = HASHTAG_RE.sub(lambda m: " " + CAMEL_RE.sub(" ", m.group(1)) + " ", t)
    else: t = HASHTAG_RE.sub(r" \1 ", t)
    if cfg["lowercase"]: t = t.lower()
    t = REPEAT_RE.sub(lambda m: m.group(1) * cfg["max_char_repeat"], t)
    t = NOISE_RE.sub(" ", t); t = LONE_APOS.sub(" ", t)
    return WS_RE.sub(" ", t).strip()
def tokenize(s): return TOKEN_RE.findall(s)
def encode(raw):
    ids = [token2idx.get(t, 1) for t in tokenize(preprocess_text(raw))]
    ids = ids[:MAX_LEN] if ids else [1]
    return ids + [0] * (MAX_LEN - len(ids)), len(ids)

class BiLSTMClassifier(nn.Module):
    POOL_MULT = {"max_mean": 4, "max": 2, "mean": 2, "last_hidden": 2}
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, n_labels, fc_dim, dropout, embed_dropout, pooling="max_mean", pad_idx=0):
        super().__init__(); self.pooling = pooling
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx); self.embed_drop = nn.Dropout(embed_dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        feat = hidden_dim * self.POOL_MULT[pooling]; self.drop = nn.Dropout(dropout); self.fc = nn.Linear(feat, fc_dim); self.out = nn.Linear(fc_dim, n_labels)
    def forward(self, ids, lengths):
        emb = self.embed_drop(self.embedding(ids))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        po, (h_n, _) = self.lstm(packed)
        out, _ = pad_packed_sequence(po, batch_first=True, total_length=ids.size(1))
        mask = (torch.arange(ids.size(1))[None, :] < lengths[:, None]).unsqueeze(-1)
        parts = []
        if "max" in self.pooling: parts.append(out.masked_fill(~mask, -1e9).max(dim=1).values)
        if "mean" in self.pooling: parts.append((out * mask).sum(1) / mask.sum(1).clamp(min=1))
        return self.out(self.drop(torch.relu(self.fc(self.drop(torch.cat(parts, 1))))))

def load_model(path):
    m = BiLSTMClassifier(**mcfg); sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state" in sd: sd = sd["model_state"]
    elif isinstance(sd, dict) and "model_state_dict" in sd: sd = sd["model_state_dict"]
    m.load_state_dict(sd); return m.eval()

@torch.no_grad()
def probs(model, texts, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        enc = [encode(t) for t in texts[i:i + bs]]
        ids = torch.tensor([e[0] for e in enc]); lens = torch.tensor([e[1] for e in enc])
        out.append(torch.sigmoid(model(ids[:, :int(lens.max())], lens)).numpy())
    return np.vstack(out)

if __name__ == "__main__":
    which = sys.argv[2] if len(sys.argv) > 2 else "bilstm_final_model.pt"
    model = load_model(CK / which)
    for split in ["val", "test"]:
        df = pd.read_csv(ROOT / f"data/processed/{split}.csv"); p = probs(model, df["text"].tolist())
        o = pd.DataFrame(p, columns=[f"prob_{e}" for e in LABELS])
        for e in LABELS: o[f"true_{e}"] = df[e].astype(int).values
        o.round(6).to_csv(sys.argv[3] if len(sys.argv) > 3 and split == "test" else ROOT / f"results/bilstm_{split}_probs.csv", index=False)
        print(split, p.shape)
