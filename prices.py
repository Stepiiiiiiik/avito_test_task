"""Price spans, CSV input/output and the exact Stepik metric."""

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

DATA = Path("Данные_для_кандидатов(1)")
VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"
# Ignore anonymisation indices and escaped Unicode, preserving all offsets.
HIDDEN = re.compile(r"<[^<>\n]{1,90}>|\\u[0-9a-fA-F]{4}")
NUM = r"\d+(?:[.,'’]\d+|[ \xa0\u202f]\d{3}(?!\d))*"
MILLION = r"(?:миллион(?:а|ов)?|милион|мильон|млн|мил|мл|лям(?:а|ов)?|лимон|лямон)"
THOUSAND = r"(?:тысяч(?:а|и|у)?|тыщ[аиу]?|тыс|[тtкk])"
RUBLE = r"(?:рублей|рубля|рубль|руб|р|[pP]|доллар(?:ов|а)?|евро)(?![а-яёa-z])|[₽$€]"
SPACE = r"[^\S\n\r]*"
UNIT = rf"(?:(?:{MILLION}|{THOUSAND}|м)(?![а-яёa-z])(?:{SPACE}\.?{SPACE}(?:{RUBLE}))?|[тм]\.?р\b|(?:{RUBLE}))"
WORD = (
    r"один|одну|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|"
    r"семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|"
    r"шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|"
    r"пятьсот|шестьсот|семьсот|восемьсот|девятьсот|полтора|полторы|полмиллиона|"
    r"сотку|полтинник|десятку|пят[её]рку|тр[её]хсот|двухсот|тысяч[ауи]|тыщу"
)
WORDS = rf"\b(?:{WORD}|{MILLION})\b(?: +(?:{WORD}|{MILLION}|тысяч|сотен|сотни)\b)*"
PRICE = re.compile(
    rf"(?:{NUM}(?: *(?:{MILLION}|м) *\d{{1,3}}(?!\d))?|"
    rf"\b(?:{MILLION}|тысяч) +{NUM}|{WORDS})"
    rf"(?:{SPACE}(?:т\. *р\.|{UNIT}))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Span:
    msg: int
    start: int
    end: int
    text: str


@dataclass
class Chat:
    id: str
    vertical: str
    messages: list
    target: str | None
    spans: list[Span]


def find_spans(messages):
    for i, msg in enumerate(messages):
        if msg["side"]:
            continue
        text = msg["text"]
        cleaned = HIDDEN.sub(lambda m: "#" * len(m[0]), text)
        for match in PRICE.finditer(cleaned):
            start, end = match.span()
            yield Span(i, start, end, text[start:end])


def read(split, data=DATA):
    chats = []
    with (Path(data) / f"{split}.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            messages = json.loads(row["payload"])
            chats.append(
                Chat(row["chat_id"], row["vertical"], messages, row.get("target"), list(find_spans(messages)))
            )
    return chats


def score(chats, predictions):
    counts = {v: [0, 0, 0] for v in VERTICALS}
    for chat, pred in zip(chats, predictions, strict=True):
        if chat.target is None:
            raise ValueError("Missing labels")
        c = counts[chat.vertical]
        c[0] += pred != NONE and pred == chat.target
        c[1] += pred != NONE
        c[2] += chat.target != NONE
    f1 = {v: 2 * c / (p + t) if p + t else 0 for v, (c, p, t) in counts.items()}
    f1["macro"] = mean(f1.values())
    return f1


def write_answer(chats, predictions, path="answer.csv"):
    if len({c.id for c in chats}) != len(chats):
        raise ValueError("Duplicate chat_id")
    rows = []
    for c, p in zip(chats, predictions, strict=True):
        if not p or (p != NONE and p not in {s.text for s in c.spans}):
            raise ValueError(f"Invalid price for {c.id}")
        rows.append([c.id, p])
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert list(csv.reader(f)) == [["chat_id", "target_price"], *rows]
