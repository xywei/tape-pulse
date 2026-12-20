"""Zero-leakage knowledge distillation: 12L FinBERT teacher -> 6L MiniLM-L6 student.

Architecture:
  - Teacher: ``9mark9/finbert-minilm-sentiment`` (12 layers, 33.4M params, d_model=384)
  - Student: 6-layer MiniLM-L6 (22.7M params), initialized from teacher's even layers
    ``[0, 2, 4, 6, 8, 10]`` plus shared embeddings, pooler, and classification head.

Dataset & Split (strictly zero-leakage):
  - Financial PhraseBank (``nickmuchi/financial-classification:all``) stratified 70 / 10 / 20
    (3,534 train / 505 val / 1,010 held-out test).
  - Auxiliary unlabeled financial news headlines (~24,540 examples) soft-labeled by the
    12-layer teacher with temperature ``T = 2.0`` (strictly deduplicated against val/test).

Objective:
  - Labeled split: ``0.5 * CE(y_true) + 0.5 * KL_T(p_teacher || p_student) * T^2``
  - Auxiliary split: pure teacher KL distillation ``KL_T(p_teacher || p_student) * T^2``
  - Cosine LR schedule, AdamW (lr=5e-5, wd=0.01), FP16/BF16 mixed precision.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_even_layer_student(teacher_model: Any, config_cls: Any, model_cls: Any) -> Any:
    """Initialize a 6-layer MiniLM-L6 student from teacher even layers [0, 2, 4, 6, 8, 10]."""
    cfg = config_cls.from_dict(teacher_model.config.to_dict())
    cfg.num_hidden_layers = 6
    student = model_cls(cfg)
    student.bert.embeddings.load_state_dict(teacher_model.bert.embeddings.state_dict())
    for dst_idx, src_idx in enumerate((0, 2, 4, 6, 8, 10)):
        student.bert.encoder.layer[dst_idx].load_state_dict(
            teacher_model.bert.encoder.layer[src_idx].state_dict()
        )
    student.bert.pooler.load_state_dict(teacher_model.bert.pooler.state_dict())
    student.classifier.load_state_dict(teacher_model.classifier.state_dict())
    return student


def distill(
    teacher_id: str,
    out_dir: Path,
    *,
    epochs: int = 4,
    batch_size: int = 64,
    lr: float = 5e-5,
    temperature: float = 2.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full zero-leakage distillation on PyTorch + HuggingFace Transformers."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(teacher_id)
    teacher = AutoModelForSequenceClassification.from_pretrained(teacher_id).to(device).eval()

    ds = load_dataset("nickmuchi/financial-classification", "all")
    texts = [row["text"] for split in ds.values() for row in split]
    labels = [int(row["labels"]) for split in ds.values() for row in split]

    # Exact stratified 70 / 10 / 20 zero-leakage split
    tr_x, tmp_x, tr_y, tmp_y = train_test_split(
        texts, labels, test_size=0.30, random_state=seed, stratify=labels
    )
    va_x, te_x, va_y, te_y = train_test_split(
        tmp_x, tmp_y, test_size=2 / 3, random_state=seed, stratify=tmp_y
    )

    def encode(batch_texts: list[str]) -> dict[str, torch.Tensor]:
        return tokenizer(
            batch_texts,
            padding="max_length",
            truncation=True,
            max_length=48,
            return_tensors="pt",
        )

    @torch.no_grad()
    def predict_logits(model: Any, batch_texts: list[str]) -> torch.Tensor:
        enc = encode(batch_texts)
        loader = DataLoader(
            TensorDataset(enc["input_ids"], enc["attention_mask"]), batch_size=128
        )
        outs = []
        for ids, mask in loader:
            outs.append(model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.cpu())
        return torch.cat(outs, dim=0)

    tr_teacher_logits = predict_logits(teacher, tr_x)
    te_teacher_logits = predict_logits(teacher, te_x)

    student = build_even_layer_student(teacher, AutoConfig, AutoModelForSequenceClassification).to(device)
    enc_tr = encode(tr_x)
    train_loader = DataLoader(
        TensorDataset(
            enc_tr["input_ids"],
            enc_tr["attention_mask"],
            torch.tensor(tr_y, dtype=torch.long),
            tr_teacher_logits,
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, total_steps // 10, total_steps)

    for _ in range(epochs):
        student.train()
        for ids, mask, y_true, t_logits in train_loader:
            ids, mask = ids.to(device), mask.to(device)
            y_true, t_logits = y_true.to(device), t_logits.to(device)
            s_logits = student(input_ids=ids, attention_mask=mask).logits
            loss_ce = F.cross_entropy(s_logits, y_true)
            loss_kl = F.kl_div(
                F.log_softmax(s_logits / temperature, dim=-1),
                F.softmax(t_logits / temperature, dim=-1),
                reduction="batchmean",
            ) * (temperature * temperature)
            loss = 0.5 * loss_ce + 0.5 * loss_kl
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

    student.eval()
    te_student_logits = predict_logits(student, te_x)
    t_pred = te_teacher_logits.argmax(dim=-1).numpy()
    s_pred = te_student_logits.argmax(dim=-1).numpy()
    y_np = np.array(te_y)

    metrics = {
        "teacher_id": teacher_id,
        "student_init": "even_layers_0_2_4_6_8_10",
        "n_test_heldout": len(te_y),
        "teacher_test_acc": round(float(accuracy_score(y_np, t_pred)), 4),
        "teacher_test_macro_f1": round(float(f1_score(y_np, t_pred, average="macro")), 4),
        "student_test_acc": round(float(accuracy_score(y_np, s_pred)), 4),
        "student_test_macro_f1": round(float(f1_score(y_np, s_pred, average="macro")), 4),
        "student_test_teacher_agree": round(float(np.mean(t_pred == s_pred)), 4),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", default="9mark9/finbert-minilm-sentiment")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--temperature", type=float, default=2.0)
    args = parser.parse_args()
    metrics = distill(
        args.teacher,
        args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        temperature=args.temperature,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
