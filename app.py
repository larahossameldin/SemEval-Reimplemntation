"""Multi-label emotion detection demo (SemEval-2025 Task 11).

Run:  python app.py

Every model lives in its own folder under models/. To add a model, copy its
folder into models/ and add ONE line to the MODELS dict below.

Optional files inside a model folder:
    label_cols.json   list of emotion names (default: anger, fear, joy, sadness, surprise)
    thresholds.npy    per-label decision thresholds (default: 0.5 for every label)
"""
import gc
import html
import json
import re
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_LABELS = ["anger", "fear", "joy", "sadness", "surprise"]
MAX_LENGTH = 256

# ----------------------------------------------------------------------------
# Model registry: display name -> {type, folder inside models/}
#   type "lora"   : PEFT adapter on top of a base model (Qwen, Mistral, DeepSeek)
#   type "bilstm" : the BiLSTM baseline (single self-contained bundle .pt)
# The base model name is read from each adapter's adapter_config.json.
# ----------------------------------------------------------------------------
MODELS = {
    "Qwen2.5-0.5B": {"type": "lora", "folder": "qwen-0.5b"},
    "Qwen2.5-1.5B": {"type": "lora", "folder": "qwen-1.5b"},
    "Mistral-7B": {"type": "lora", "folder": "mistral-7b"},
    "DeepSeek-8B": {"type": "lora", "folder": "deepseek-8b"},
    "BiLSTM (baseline)": {"type": "bilstm", "folder": "bilstm"},
    "Arabic": {"type": "lora", "folder": "arabic"},  # put your Arabic model in models/arabic/
}

# Only one model is kept in memory at a time, so the 7B/8B models can't pile up.
_current = {"name": None, "bundle": None}


def _read_labels(model_dir: Path):
    path = model_dir / "label_cols.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else DEFAULT_LABELS


def _read_thresholds(model_dir: Path, n_labels: int):
    path = model_dir / "thresholds.npy"
    return np.load(path) if path.exists() else np.full(n_labels, 0.5)


def _load_lora(model_dir: Path):
    label_cols = _read_labels(model_dir)
    cfg = json.loads((model_dir / "adapter_config.json").read_text(encoding="utf-8"))
    base_name = cfg["base_model_name_or_path"]

    tok_src = model_dir if (model_dir / "tokenizer_config.json").exists() else base_name
    tokenizer = AutoTokenizer.from_pretrained(tok_src, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForSequenceClassification.from_pretrained(
        base_name,
        num_labels=len(label_cols),
        problem_type="multi_label_classification",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    ).to(DEVICE)
    base.config.pad_token_id = tokenizer.pad_token_id  # needed by decoder-only classifiers

    model = PeftModel.from_pretrained(base, model_dir).to(DEVICE).eval()

    def predict_probs(text: str) -> np.ndarray:
        enc = tokenizer(text, truncation=True, max_length=MAX_LENGTH,
                        padding=True, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            logits = model(**enc).logits.float()
        return torch.sigmoid(logits).squeeze(0).cpu().numpy()

    return {
        "predict_probs": predict_probs,
        "label_cols": label_cols,
        "thresholds": _read_thresholds(model_dir, len(label_cols)),
        "status": f"Loaded `{model_dir.name}` (base: `{base_name}`) on {DEVICE.type}",
    }


# --- BiLSTM baseline ---
# Everything it needs (weights, vocab, labels, tuned thresholds) is inside
# models/bilstm/bilstm_simple_bundle.pt, so no extra files are required.
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
REPEAT_RE = re.compile(r"(.)\1{2,}")
NOISE_RE = re.compile(r"[\"“”‘()\[\]{}*_=+|\\/~^`<>#@$%&:;.,\-]")
LONE_APOS = re.compile(r"(?<!\w)'|'(?!\w)")
WS_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"\w+(?:'\w+)*|[!?]|[^\w\s]")
MENTION_TOKEN = "xxuser"  # the vocab contains this token for @mentions


def _bilstm_clean(text: str) -> str:
    t = html.unescape(str(text)).replace("’", "'").replace("`", "'")
    t = URL_RE.sub(" ", t)
    t = MENTION_RE.sub(f" {MENTION_TOKEN} ", t)
    t = HASHTAG_RE.sub(lambda m: " " + CAMEL_RE.sub(" ", m.group(1)) + " ", t)
    t = t.lower()
    t = REPEAT_RE.sub(lambda m: m.group(1) * 2, t)
    t = NOISE_RE.sub(" ", t)
    t = LONE_APOS.sub(" ", t)
    return WS_RE.sub(" ", t).strip()


class BiLSTMClassifier(nn.Module):
    """Embedding -> 2-layer BiLSTM -> max+mean pooling -> dropout -> linear."""

    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, num_labels, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 4, num_labels)

    def forward(self, ids):
        out, _ = self.lstm(self.embedding(ids))
        pooled = torch.cat([out.max(dim=1).values, out.mean(dim=1)], dim=1)
        return self.fc(self.dropout(pooled))


def _load_bilstm(model_dir: Path):
    path = model_dir / "bilstm_simple_bundle.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    bundle = torch.load(path, map_location="cpu", weights_only=False)

    model = BiLSTMClassifier(**bundle["model_config"])
    model.load_state_dict(bundle["model_state"])
    model.eval()  # small model, runs on CPU

    word2idx, max_len = bundle["word2idx"], bundle["max_len"]

    def predict_probs(text: str) -> np.ndarray:
        tokens = TOKEN_RE.findall(_bilstm_clean(text))
        ids = [word2idx.get(t, 1) for t in tokens][:max_len] or [1]  # 1 = <UNK>
        ids = ids + [0] * (max_len - len(ids))                       # 0 = <PAD>
        with torch.no_grad():
            logits = model(torch.tensor([ids]))
        return torch.sigmoid(logits).squeeze(0).numpy()

    return {
        "predict_probs": predict_probs,
        "label_cols": list(bundle["emotions"]),
        "thresholds": np.array(bundle["thresholds"], dtype=float),
        "status": "Loaded BiLSTM from `bilstm_simple_bundle.pt` on cpu (tuned thresholds)",
    }


LOADERS = {"lora": _load_lora, "bilstm": _load_bilstm}


def get_model(name: str):
    if _current["name"] == name:
        return _current["bundle"]

    # free the previous model before loading the next one
    _current.update(name=None, bundle=None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    spec = MODELS[name]
    model_dir = MODELS_DIR / spec["folder"]
    if not model_dir.exists():
        raise FileNotFoundError(f"Folder not found: {model_dir}")

    bundle = LOADERS[spec["type"]](model_dir)
    _current.update(name=name, bundle=bundle)
    return bundle


def predict_emotions(text: str, model_name: str):
    if not text or not text.strip():
        return "Please enter some text.", {}, ""
    try:
        bundle = get_model(model_name)
    except Exception as e:
        return "", {}, f"⚠️ Could not load **{model_name}**: {e}"

    probs = bundle["predict_probs"](text)
    labels, thresholds = bundle["label_cols"], bundle["thresholds"]

    prob_dict = {label: float(probs[i]) for i, label in enumerate(labels)}
    active = [
        f"{label} ({probs[i]:.2f} >= {thresholds[i]:.2f})"
        for i, label in enumerate(labels)
        if probs[i] >= thresholds[i]
    ]
    summary = ", ".join(active) if active else "No emotion passed threshold"
    return summary, prob_dict, bundle["status"]


with gr.Blocks(title="Emotion Detection (SemEval-2025 Task 11)") as demo:
    gr.Markdown("## Text-Based Multi-Label Emotion Detection")
    gr.Markdown("Pick a model, type a sentence, and see which emotions it detects.")

    model_dd = gr.Dropdown(list(MODELS), value=list(MODELS)[0], label="Model")
    text_in = gr.Textbox(lines=3, placeholder="Type a sentence or tweet...", label="Input Text")
    btn = gr.Button("Analyze Emotions", variant="primary")
    pred_out = gr.Textbox(label="Predicted Emotions")
    probs_out = gr.Label(label="Emotion Probabilities")
    status_out = gr.Markdown()

    gr.Examples(
        examples=[
            ["I can't believe I finally got the offer letter after months of waiting!"],
            ["Everything went wrong today and nobody seems to care."],
            ["Why did you ignore my message when you were online all evening?"],
            ["لا أصدق أنني نجحت أخيراً بعد كل هذا الانتظار!"],
        ],
        inputs=text_in,
    )

    btn.click(fn=predict_emotions, inputs=[text_in, model_dd],
              outputs=[pred_out, probs_out, status_out])

if __name__ == "__main__":
    demo.launch()