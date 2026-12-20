"""Combine logits, measure exact F1, and validate a submission independently."""

import argparse
import csv
import re
from pathlib import Path

import numpy as np

from prices import DATA, NONE, read, score, write_answer
from service_context import service_context

BUDGET = re.compile(
    r"\b(?:бюджет\w*|рассчитыва\w*|предлагаю|предложу|максимум|не более|не больше|"
    r"хотя бы|на руках|потолок|в пределах|ближе к|лимит|крайняя)\s*(?:на|до|за)?\s*$"
)
LIMIT = re.compile(
    r"^\W*(?:(?:это|мой|уже|вообще|мне|я|для меня|очень|пока)\s+)*(?:максимум|потолок|предел|край\b)"
)
OTHER_DEAL = re.compile(
    r"\b(?:купил[аи]?|продал[аи]?|ушл[аои]|отдам|продаю|куплен[ао]?|продан[ао]?|уехал[аои]?)\s*(?:за)?\s*$"
)
REJECTION = re.compile(
    r"^\W*(?:(?:это|уже|мне|я|для меня|очень|пока)\s+)*"
    r"(?:дорого|много|не готов|не могу|не потяну|не куплю|не буду|не интерес|перебор|дороговато)"
)


def adjustments(chats):
    """Bonuses are in logit units. All output values still come from raw text."""
    result = []
    for c in chats:
        delta = np.zeros(len(c.spans))
        for j, s in enumerate(c.spans):
            raw = c.messages[s.msg]["text"].lower()
            before, after = raw[: s.start], raw[s.end :]
            if BUDGET.search(before) or LIMIT.match(after):
                delta[j] += 2
            if OTHER_DEAL.search(before) or REJECTION.match(after):
                delta[j] -= 2
            if re.match(r"^\s*[-–—]\s*\d", after):
                delta[j] -= 2
                if j + 1 < len(c.spans) and c.spans[j + 1].msg == s.msg:
                    delta[j + 1] += 1
            if re.search(r"\bза\s*[+-]*\s*$", before):
                delta[j] += 0.5
            if re.search(r"руб|₽|тыс|мил|млн|тр|[ркт]$", s.text.lower()):
                delta[j] += 0.5
        result.extend(delta)
    return np.asarray(result)


def choose(chats, logits, threshold):
    """The training label for a span means it is the maximum acceptable price."""
    result, start = [], 0
    for c in chats:
        values = logits[start : start + len(c.spans)]
        start += len(c.spans)
        cutoff = threshold[c.vertical] if isinstance(threshold, dict) else threshold
        if len(values) and max(values) >= cutoff:
            result.append(c.spans[np.argmax(values)].text)
        else:
            result.append(NONE)
    if start != len(logits):
        raise ValueError("Number of scores does not match the candidate list")
    return result


def validate(chats, path):
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError("Incorrect CSV header")
        rows = list(reader)
    if len(rows) != len(chats) or any(len(row) != 2 for row in rows):
        raise ValueError("Incorrect number of rows or columns")
    by_id = dict(rows)
    if len(by_id) != len(rows) or by_id.keys() != {c.id for c in chats}:
        raise ValueError("Incorrect or duplicate chat_id")
    for chat in chats:
        value = by_id[chat.id]
        if not value.strip() or value != value.strip():
            raise ValueError(f"Empty or untrimmed answer for {chat.id}")
        if value != NONE and not any(value in m["text"] for m in chat.messages if not m["side"]):
            raise ValueError(f"Unknown price for {chat.id}")
    print(f"OK: {len(rows)} unique chat_id, {sum(p != NONE for p in by_id.values())} prices")


def mean_scores(directory, split, epochs):
    vectors = [np.load(directory / f"{split}_{e}.npy") for e in epochs]
    avg = np.mean(vectors, axis=0)
    if not np.isfinite(avg).all():
        raise ValueError(f"Non-finite score in {directory}")
    return avg


def components(runs, split, full=False):
    suffix = "_full" if full else ""
    return {
        "LogReg": mean_scores(runs / ("classic" + suffix), split, ["lr"]),
        "CatBoost": mean_scores(runs / ("classic" + suffix), split, ["cb"]),
        "CatBoost extra": mean_scores(runs / ("extra" + suffix), split, ["cb"]),
        "Tiny": mean_scores(runs / "tiny", split, [1, 2]),
        "Tiny normalized": mean_scores(runs / "tiny2", split, [1, 2, 3]),
    }


def ensemble(models):
    return np.mean([models[key] for key in ("CatBoost", "CatBoost extra", "Tiny", "Tiny normalized")], axis=0)


def prediction_scores(chats, runs, split, variant):
    models = components(runs, split)
    compact = ensemble(models)
    delta = adjustments(chats)
    if variant == "v1":
        return models, compact + delta, -0.75

    base = mean_scores(runs / "base", split, [1])
    models["RuBERT-base"] = base
    categories = np.array([c.vertical for c in chats for _ in c.spans])
    goods_or_transport = np.isin(categories, ["Goods", "Transport"])
    service = categories == "Services"
    delta[goods_or_transport] *= 0.25
    if variant in ("v3", "v4", "v5", "v6", "v7"):
        # Refit only the classical part for Services after validation.
        if split == "test":
            compact[service] = ensemble(components(runs, split, full=True))[service]
        extra = [value for c in chats if c.vertical == "Services" for value in service_context(c)]
        delta[service] += np.asarray(extra) + 0.25
    raw = 0.75 * compact + 0.25 * base
    if variant in ("v4", "v5", "v7"):
        # Keep the Services model unchanged. Elsewhere, average two RuBERT epochs.
        pair = mean_scores(runs / "base", split, [1, 2])
        models["RuBERT-base (epochs 1, 2)"] = pair
        use_pair = ~service if variant == "v4" else goods_or_transport
        raw[use_pair] = 0.5 * (compact[use_pair] + pair[use_pair])
    if variant in ("v6", "v7"):
        all_epochs = mean_scores(runs / "base", split, [1, 2, 3])
        models["RuBERT-base (epochs 1–3)"] = all_epochs
        use_all = ~service if variant == "v6" else np.isin(categories, ["Transport", "Realty"])
        raw[use_all] = 0.5 * (compact[use_all] + all_epochs[use_all])
        delta[use_all] += 0.25
    models["Ensemble"] = raw
    return models, raw + delta, 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--answer", type=Path, default=Path("answer.csv"))
    parser.add_argument("--variant", choices=["v1", "v2", "v3", "v4", "v5", "v6", "v7"], default="v6")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    test = read("test", args.data)
    if not args.check_only:
        val = read("val", args.data)
        models, final, threshold = prediction_scores(val, args.runs, "val", args.variant)
        models[args.variant] = final
        for name, logits in models.items():
            f1 = score(val, choose(val, logits, threshold))
            print(name, " ".join(f"{key}={value:.4f}" for key, value in f1.items()))
        _, logits, threshold = prediction_scores(test, args.runs, "test", args.variant)
        args.answer.parent.mkdir(parents=True, exist_ok=True)
        write_answer(test, choose(test, logits, threshold), args.answer)
    validate(test, args.answer)


if __name__ == "__main__":
    main()
