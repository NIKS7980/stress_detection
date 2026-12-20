import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

import config

device = "cuda" if torch.cuda.is_available() else "cpu"
device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
print("device:", device_name)

df = pd.read_csv(config.PROCESSED).drop(columns="split").merge(pd.read_csv(config.SPLITS), on="id")
train, val, test = (df[df.split == s] for s in ["train", "val", "test"])
epochs = config.MAX_EPOCHS
if config.SMOKE_TEST:
    train, val, test = (part.sample(64, random_state=config.SEED) for part in [train, val, test])
    epochs = 1
print("train/val/test:", len(train), len(val), len(test))

tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
collate = DataCollatorWithPadding(tokenizer)


def encode(part):
    enc = tokenizer(part["text_min"].tolist(), truncation=True, max_length=config.MAX_LEN)
    return [{"input_ids": ids, "attention_mask": mask, "labels": label}
            for ids, mask, label in zip(enc["input_ids"], enc["attention_mask"], part["label"])]


train_data, val_data, test_data = encode(train), encode(val), encode(test)


# Return mean loss and P(stress) for a list of encoded items.
def predict(model, data):
    model.eval()
    losses, probs = [], []
    with torch.no_grad():
        for batch in DataLoader(data, batch_size=config.BATCH_SIZE, collate_fn=collate):
            out = model(**{k: v.to(device) for k, v in batch.items()})
            losses.append(out.loss.item() * len(batch["labels"]))
            probs.append(torch.softmax(out.logits, dim=-1)[:, 1].cpu().numpy())
    return sum(losses) / len(data), np.concatenate(probs)


log, efficiency = [], []
(config.RESULTS / "predictions").mkdir(parents=True, exist_ok=True)
for seed in config.SEEDS:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = AutoModelForSequenceClassification.from_pretrained(config.MODEL_NAME, num_labels=2).to(device)
    loader = DataLoader(train_data, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE,
                                  weight_decay=config.WEIGHT_DECAY)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0,
                                                num_training_steps=epochs * len(loader))

    best_f1, best_state = -1, None
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        for batch in loader:
            out = model(**{k: v.to(device) for k, v in batch.items()})
            out.loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            train_loss += out.loss.item() * len(batch["labels"])

        val_loss, val_probs = predict(model, val_data)
        val_preds = (val_probs > 0.5).astype(int)
        val_f1 = f1_score(val.label, val_preds, average="macro")
        # strict ">" so ties go to the earlier epoch
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log.append({"seed": seed, "epoch": epoch, "train_loss": train_loss / len(train_data),
                    "val_loss": val_loss, "val_accuracy": accuracy_score(val.label, val_preds),
                    "val_macro_f1": val_f1})
        print(f"seed {seed} epoch {epoch}: train loss {log[-1]['train_loss']:.4f}, "
              f"val loss {val_loss:.4f}, val macro-F1 {val_f1:.4f}")
    train_time = time.perf_counter() - start

    model.load_state_dict(best_state)
    _, val_probs = predict(model, val_data)
    start = time.perf_counter()
    _, test_probs = predict(model, test_data)
    infer_time = time.perf_counter() - start

    preds = pd.concat([pd.DataFrame({"id": part.id, "split": part.split, "y_true": part.label,
                                     "y_pred": (probs > 0.5).astype(int), "score": probs})
                       for part, probs in [(val, val_probs), (test, test_probs)]])
    preds.to_csv(config.RESULTS / "predictions" / f"distilbert_seed{seed}.csv", index=False)
    test_preds = preds[preds.split == "test"]
    print(f"seed {seed}: best epoch {best_epoch}, test macro-F1 "
          f"{f1_score(test_preds.y_true, test_preds.y_pred, average='macro'):.4f}")

    if seed == 42:
        model.save_pretrained(config.DISTILBERT_DIR)
        tokenizer.save_pretrained(config.DISTILBERT_DIR)
    size_mb = (config.DISTILBERT_DIR / "model.safetensors").stat().st_size / 1e6
    efficiency.append({"model": f"distilbert_seed{seed}", "train_time_s": train_time,
                       "test_infer_time_s": infer_time, "device": device, "device_name": device_name,
                       "n_params": sum(p.numel() for p in model.parameters()), "size_mb": size_mb})

log = pd.DataFrame(log)
log["selected"] = log.groupby("seed")["val_macro_f1"].transform(lambda f: f.index == f.idxmax())
log.to_csv(config.RESULTS / "transformer_log.csv", index=False)

eff_path = config.RESULTS / "efficiency.csv"
efficiency = pd.DataFrame(efficiency)
if eff_path.exists():
    old = pd.read_csv(eff_path)
    efficiency = pd.concat([old[~old.model.str.startswith("distilbert")], efficiency])
efficiency.to_csv(eff_path, index=False)
print(log.round(4).to_string(index=False))
