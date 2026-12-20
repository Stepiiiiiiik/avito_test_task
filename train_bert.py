"""Learn a score at each buyer price marker in one pass per dialogue window."""

import argparse
import math
import random
import re
import time
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from prices import DATA, HIDDEN, read, score

REVISIONS = {
    "cointegrated/rubert-tiny2": "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae",
    "ai-forever/ruBert-base": "05f37a2ca9e333fd18f30cd0c96c68d274793c69",
}
TOPIC = {"Goods": "товар", "Transport": "транспорт", "Realty": "недвижимость", "Services": "услуги"}


def render(chat, marker, normalize):
    # Mark candidates only in buyer messages. Preserve both sides for context.
    text = [TOPIC[chat.vertical]]
    groups = {i: list(g) for i, g in groupby(chat.spans, key=lambda s: s.msg)}
    for i, msg in enumerate(chat.messages):
        raw = msg["text"].replace(marker, " " * len(marker))
        parts, pos = [], 0
        for span in groups.get(i, []):
            value = span.text
            if normalize:
                value = re.sub(r"\d", lambda m: "0" if m[0] == "0" else "1", value)
            parts.extend([raw[pos : span.start], f" {marker} {value} "])
            pos = span.end
        parts.append(raw[pos:])
        line = HIDDEN.sub(" ", "".join(parts)).strip()
        if line:
            text.append(("Продавец: " if msg["side"] else "Покупатель: ") + line)
    return " \n ".join(text)


def encode(chats, tok, length, normalize=False):
    """Split long inputs so every supervised position has context on both sides."""
    subset = [c for c in chats if c.spans]
    texts = [render(c, tok.mask_token, normalize) for c in subset]
    ids = tok(
        texts,
        add_special_tokens=False,
        return_attention_mask=False,
        return_token_type_ids=False,
        verbose=False,
    )["input_ids"]
    out, offset = [], 0
    size = length - 2
    for chat, seq in zip(subset, ids):
        marks = [j for j, t in enumerate(seq) if t == tok.mask_token_id]
        if len(marks) != len(chat.spans):
            raise ValueError(f"Marker mismatch for {chat.id}")
        targets = [int(s.text == chat.target) for s in chat.spans]
        first = 0
        while first < len(marks):
            start = max(0, min(len(seq) - size, marks[first] - int(size * 0.48)))
            end = min(len(seq), start + size)
            last = first + 1
            while last < len(marks) and marks[last] < end - (0 if end == len(seq) else size // 5):
                last += 1
            window = [tok.cls_token_id] + seq[start:end] + [tok.sep_token_id]
            positions = [m - start + 1 for m in marks[first:last]]
            out.append((window, positions, targets[first:last], offset + first))
            first = last
        offset += len(marks)
    return out


class Extractor(nn.Module):
    def __init__(self, path, freeze):
        super().__init__()
        self.bert = AutoModel.from_pretrained(
            path, revision=REVISIONS.get(path, "main"), add_pooling_layer=False
        )
        if freeze:
            self.bert.get_input_embeddings().requires_grad_(False)
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(self.bert.config.hidden_size, 1))

    def forward(self, ids, mask, row, col):
        states = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.head(states[row, col]).squeeze(-1).float()


def batches(samples, batch, device, training):
    order = sorted(samples, key=lambda s: len(s[0]) + (random.random() * 12 if training else 0))
    groups = [order[i : i + batch] for i in range(0, len(order), batch)]
    if training:
        random.shuffle(groups)
    for group in groups:
        length = max(len(x[0]) for x in group)
        ids = np.zeros((len(group), length), dtype=np.int64)
        rows, cols, y, indices = [], [], [], []
        for i, (seq, positions, labels, offset) in enumerate(group):
            ids[i, : len(seq)] = seq
            rows.extend([i] * len(positions))
            cols.extend(positions)
            y.extend(labels)
            indices.extend(range(offset, offset + len(positions)))
        ids = torch.as_tensor(ids, device=device)
        yield (
            (ids, ids.ne(0), torch.tensor(rows, device=device), torch.tensor(cols, device=device)),
            torch.tensor(y, dtype=torch.float, device=device),
            indices,
        )


@torch.no_grad()
def predict(model, samples, batch, device, amp):
    model.eval()
    out = np.empty(sum(len(x[1]) for x in samples), dtype=np.float32)
    for x, _, idx in batches(samples, batch, device, False):
        with amp():
            out[idx] = model(*x).cpu().numpy()
    return out


def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    def amp():
        return torch.autocast(
            device, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=device == "cuda"
        )

    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and not bf16)
    tok = AutoTokenizer.from_pretrained(
        args.model, revision=REVISIONS.get(args.model, "main"), do_lower_case=False
    )
    assert tok.pad_token_id == 0
    model = Extractor(args.model, args.freeze).to(device)
    train_chats = read("train", args.data)
    val = read("val", args.data)
    if args.full:
        train_chats += val
    train_set = encode(train_chats, tok, args.length, args.normalize)
    evaluate = {"test": encode(read("test", args.data), tok, args.length, args.normalize)}
    if not args.full:
        evaluate["val"] = encode(val, tok, args.length, args.normalize)
    print(device, len(train_set), "windows", sum(len(x[0]) for x in train_set), "tokens", flush=True)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.bert.parameters(), "lr": args.lr},
            {"params": model.head.parameters(), "lr": args.head_lr},
        ],
        weight_decay=0.01,
        fused=device == "cuda",
    )
    steps = math.ceil(len(train_set) / args.batch)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.08 * args.epochs * steps), args.epochs * steps
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, min(args.stop_after or args.epochs, args.epochs) + 1):
        start = time.monotonic()
        model.train()
        losses = []
        for i, (x, y, _) in enumerate(batches(train_set, args.batch, device, True), 1):
            optimizer.zero_grad(set_to_none=True)
            with amp():
                logits = model(*x)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.detach())
            if i % 100 == 0 or i == 20:
                print(
                    epoch,
                    i,
                    "/",
                    steps,
                    "loss",
                    round(torch.stack(losses).mean().item(), 4),
                    "seconds",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        for split, samples in evaluate.items():
            logits = predict(model, samples, args.batch, device, amp)
            np.save(args.output / f"{split}_{epoch}.npy", logits)
            if split == "val":
                from evaluate import choose

                print(epoch, score(val, choose(val, logits, 0.0)), flush=True)
        print("epoch", epoch, "seconds", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="ai-forever/ruBert-base")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--length", type=int, default=192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--stop-after", type=int, help="Stop early without changing the LR schedule")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=5e-4)
    p.add_argument("--normalize", action="store_true")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--full", action="store_true")
    train(p.parse_args())
