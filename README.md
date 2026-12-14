# SemEval-2025 Task 11 re-implementation: fine-tuning an LLM for multi-label emotion detection

Course: Deep Learning, Faculty of Computers & Artificial Intelligence, Capital University
Team: _team number, members' names and IDs_

## 1. The paper

Marchitan, Creanga & Dinu (2025). *Team Unibuc-NLP at SemEval-2025 Task 11: Few-shot text-based emotion detection.* SemEval-2025, pp. 468-475.

We re-implement only the **LLM fine-tuning part (Section 3.3)** and fine-tune the paper's four backbones: Qwen2.5-0.5B, Qwen2.5-1.5B, Mistral-7B and DeepSeek-R1-Distill-Llama-8B. The table shows the Qwen2.5-1.5B settings; the other models use their own settings from the paper (learning rate, batch size, LoRA values).

| | Paper |
|---|---|
| Task | Multi-label emotion detection: anger, fear, joy, sadness, surprise |
| Dataset | BRIGHTER (English): 2,768 train / 116 dev / 2,767 test |
| Model | Quantized LLM (here: Qwen2.5-1.5B) + multi-label classification layer, fine-tuned with LoRA |
| LoRA | r=4, alpha=8, dropout 0.1 (for Qwen2.5-1.5B) |
| Training | AdamW, lr 2e-5, weight decay 0.01, 1% warm-up, batch 32, max 256 tokens, up to 15 epochs, early stopping on validation loss |
| Paper result (test macro-F1 / micro-F1) | 0.6826 / 0.7319 |

## 2. Our datasets

| Dataset | Language | Role | Source |
|---|---|---|---|
| SemEval-2018 Task 1 (E-c) | English tweets | Main new dataset |[ _link_](https://huggingface.co/datasets/SemEvalWorkshop/sem_eval_2018_task_1) |
| SemEval-2018 Task 1 (E-c) | Arabic tweets | Bonus dataset | https://saifmohammad.com/WebDocs/AIT-2018/AIT2018-DATA/SemEval2018-Task1-all-data.zip |

Both originally have 11 emotion labels. We keep the same 5 emotions as the paper.
The processed files are in `data/processed/` (English) and `data/processed_arabic/` (Arabic). Each has `train.csv`, `val.csv`, `test.csv` with the columns `text, anger, fear, joy, sadness, surprise`; the emotion columns are integers 0 or 1.

| | Train | Val | Test |
|---|---|---|---|
| English | 5,405  | 773  | 1,545 |
| Arabic | 2,278 | 585 | 1,518 |

Split method: _describe (English: how you split; Arabic: the official train/dev/test)_. All random seeds are fixed (seed 42).

## 3. Repository structure

```
SemEval-Reimplemntation/
├── README.md
├── requirements.txt
├── export_bilstm_probs.py     exports the BiLSTM probabilities used in the comparison
├── Notebooks/                 all code, one notebook per step (see section 4)
├── data/
│   ├── processed/             English train/val/test csv
│   └── processed_arabic/      Arabic train/val/test csv
├── results/                   metrics (json) and predictions (csv) of every run
├── Comparison/                BiLSTM probabilities and the final comparison files
├── plots/                     training curves, confusion matrices, per-emotion F1
└── models/                    LoRA adapters and checkpoints (not in git, too large: see the link below)
```

Trained LoRA adapters: _Google Drive link_

## 4. Notebooks and how to run them

Run in Google Colab (free T4 GPU) with the project folder in Google Drive at `MyDrive/SemEval-Reimplemntation`. Run the notebooks in this order:

| Order | Notebook | What it does |
|---|---|---|
| 1 | `00_data_english.ipynb` | Builds `data/processed/` (English) |
| 2 | `00c_data_arabic.ipynb` | Downloads the official SemEval-2018 zip and builds `data/processed_arabic/` |
| 3 | `01_qwen_0_5B.ipynb` | Fine-tunes Qwen2.5-0.5B (English) |
| 4 | `02_qwen_1_5B.ipynb` | Fine-tunes Qwen2.5-1.5B (English) |
| 5 | `03_mistral_7B.ipynb` | Fine-tunes Mistral-7B (English) |
| 6 | `04_deepseek_8B.ipynb` | Fine-tunes DeepSeek-R1-Distill-Llama-8B (English) |
| 7 | `05_bilstm_baseline.ipynb` | Trains the BiLSTM baseline on the same splits |
| 8 | `06_results.ipynb` | Collects all metrics into the comparison tables and plots |
| 9 | `07_qwen_1_5B_arabic.ipynb` | Bonus: Qwen2.5-1.5B on the Arabic data |

Each training notebook mounts Drive, installs the libraries, trains, tunes one decision threshold per emotion on the validation set, evaluates on the test set once, and saves its results.
A training run takes about _fill in_ minutes on a T4.

## 5. Results

Test set, macro-F1 (the paper's main metric) and micro-F1. "Threshold 0.5" is the plain rule; "tuned" uses thresholds chosen on the validation set.

| Model | Dataset | Macro-F1 (0.5) | Micro-F1 (0.5) | Macro-F1 (tuned) |
|---|---|---|---|---|
| Paper: Qwen2.5-0.5B | BRIGHTER English | 0.6840 | 0.7224 | not reported |
| Paper: Qwen2.5-1.5B | BRIGHTER English | 0.6826 | 0.7319 | not reported |
| Paper: Mistral-7B | BRIGHTER English | 0.7268 | 0.7699 | not reported |
| Paper: DeepSeek-R1-Distill-Llama-8B | BRIGHTER English | 0.7441 | 0.7744 | not reported |
| Ours: Qwen2.5-0.5B | SemEval-2018 English | 0.6844 | 0.7466 | _ _ |
| Ours: Qwen2.5-1.5B | SemEval-2018 English | 0.6192 | 0.7495 | _ _ |
| Ours: Mistral-7B | SemEval-2018 English | 0.6334  | 0.7596  | _ _ |
| Ours: DeepSeek-R1-Distill-Llama-8B | SemEval-2018 English | 0.6275 | 0.7493 | _ _ |
| Ours: BiLSTM baseline | SemEval-2018 English | 0.5927  | 0.6493 | _ _ |
| Bonus: Qwen2.5-1.5B | SemEval-2018 Arabic | _ _ | _ _ | _ _ |
| Bonus: BiLSTM baseline | SemEval-2018 Arabic | _ _ | _ _ | _ _ |

Per-emotion results, confusion matrices and the training curves are in `plots/`. The raw numbers are in `results/*.json`.

## 6. Differences from the paper

- **Dataset:** SemEval-2018 tweets instead of BRIGHTER, so the numbers are not directly comparable with the paper's.
- **Loss:** the paper says "cross-entropy"; for multi-label classification we use binary cross-entropy with logits (one sigmoid per emotion).
- **Batch size:** 32 directly (the paper's batch size), without gradient accumulation.
- **Decision threshold:** not stated in the paper; we report 0.5 and per-emotion thresholds tuned on the validation set only.
- **LoRA target layers:** not stated in the paper; we use all attention and MLP projections (`q,k,v,o,gate,up,down`).
- **Surprise in Arabic is very rare** (about 2% of the tweets), which lowers the 5-emotion macro-F1. We also report the macro-F1 over the other four emotions as an extra number.

## 7. Work division


## 8. Reference

Marchitan, T.-G., Creanga, C., Dinu, L. P. (2025). Team Unibuc-NLP at SemEval-2025 Task 11: Few-shot text-based emotion detection. SemEval-2025.
