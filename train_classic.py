"""Logistic regression on context n-grams, then CatBoost with out-of-fold scores."""

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from context_features import extra_features
from evaluate import choose
from prices import DATA, HIDDEN, VERTICALS, read, score

CUES = [
    r"за\s*$",
    r"(до|бюджет|максимум|предел|потолок|рассчитыва\w*|хотя бы)\s*$",
    r"(на|скидк\w*|скин\w*|доплат\w*)\s*$",
    r"от\s*$",
    r"по\s*$",
    r"предлаг|предлож|готов|могу|купл|купить|забер|забир|возьм|беру|возму|взял",
    r"отда|отдо|прода|уступ|рассмотр|соглас|устро|пойд|пойдёт|можно|получит",
    r"бюджет|максим|предел|есть только|на руках|рассчитыв|располага|готов|больше нет",
    r"торг|цен|стоим|дорог|дешев|дёшев|дороже|край|руб|тыс|₽",
    r"обмен|доплат|достав|скидк|сброс|скин|аванс|рассроч|платеж|взнос|ипотек",
    r"размер|площад|метр|высот|длин|ширин|вес|пробег|объем|мощност|год|срок",
    r"сколько|поч[её]м|стоит|оцените|цен[ау] (?:за|на|актуаль)|будет стоить",
    r"налич|сегодня|сразу|завтра|прие[хд]|забрать|сделк|нал\b|без осмотр",
    r"нет|мало|низк|дешево|отказ|не готов|не интерес|не отдам|не продам|нет смысла",
    r"\?|^\s*$",
    r"\b(час|дн|лет|год|мин|раз|штук|шт|месяц|человек|чел|комн|этаж)",
]
CUES = [re.compile(s) for s in CUES]


def amount(text):
    digits = re.sub(r"\D", "", text)
    if not digits:
        return 0
    n = float(digits[:12])
    decimal = re.match(r"(\d+)[.,](\d{1,2})\b", text)
    if decimal:
        n = float(".".join(decimal.groups()))
    if re.search("мил|мл|лям", text):
        n *= 1e6
    elif re.search("ты|т|к|k", text):
        n *= 1e3
    return n


def features(chats):
    numeric, extended, documents, y, groups = [], [], [], [], []
    for c in chats:
        if not c.spans:
            continue
        msgs = [HIDDEN.sub(" ", m["text"].lower()) for m in c.messages]
        counts = Counter(s.msg for s in c.spans)
        values = [amount(s.text.lower()) for s in c.spans]
        sellers = " ".join(t for t, m in zip(msgs, c.messages) if m["side"])
        for j, s in enumerate(c.spans):
            i, a, b = s.msg, s.start, s.end
            msg = c.messages[i]["text"].lower()
            price, left, right = s.text.lower(), HIDDEN.sub("", msg[:a]), HIDDEN.sub("", msg[b:])
            prev = " ".join(msgs[max(0, i - 2) : i])
            following = " ".join(msgs[i + 1 : i + 3])
            digits = re.sub(r"\D", "", price)
            ctx = left[-90:] + " # " + right[:90]
            row = [int(c.vertical == v) for v in VERTICALS] + [
                len(msgs),
                i,
                len(msgs) - i,
                len(c.spans),
                j,
                len(c.spans) - j,
                counts[i],
                len(left.strip()),
                len(right.strip()),
                len(msg),
                len(price),
                len(digits),
                len(digits) - len(digits.rstrip("0")),
                values[j],
                values[j] == max(values),
                values[j] == min(values),
                values.count(values[j]),
                sum(n > values[j] for n in values),
                sum(n > values[j] for n in values[j + 1 :]),
                price in sellers,
                price in prev,
                price in following,
                bool(re.search(r"[а-яё₽$]", price)),
                bool(re.search("[.,]", price)),
                bool(re.search(r"руб|₽|тыс|млн|мил|тр|т\.р", price)),
                bool(re.search(r"[а-яёa-z]$", left)),
                bool(re.match(r"[а-яёa-z]", right)),
                bool(re.match(r"\s*(см|мм|м2|м²|кг|км|шт|год|лет|гб|час|дн|метр|%)", right)),
                bool(re.match(r"^\s*[?!.]*\s*$", right)),
                bool(re.match(r"^\s*\?", right)),
                bool(re.match(r"^(19|20)\d\d$", digits)),
                bool(re.search(r"[-хx*/:+]\s*$", left)),
                bool(re.match(r"\s*[-хx*/:+]", right)),
                bool(i and c.messages[i - 1]["side"]),
                bool(i + 1 < len(msgs) and c.messages[i + 1]["side"]),
            ]
            for part in (left[-60:], right[:60], prev[-110:], following[:110]):
                row.extend(int(pattern.search(part) is not None) for pattern in CUES)
            numeric.append(row)
            extended.append(extra_features(c, c.spans, values, msgs, j))
            documents.append(re.sub(r"\d+", "0", f"{c.vertical} {prev[-70:]} | {ctx} | {following[:70]}"))
            y.append(s.text == c.target)
            groups.append(c.id)
    matrices = {
        "classic": np.asarray(numeric, dtype=np.float32),
        "extra": np.column_stack([numeric, extended]).astype(np.float32),
    }
    return matrices, documents, np.array(y, dtype=int), groups


def train(data, output, full):
    chats = read("train", data)
    if full:
        chats += read("val", data)
    valid = {s: read(s, data) for s in (["test"] if full else ["val", "test"])}
    rows, docs, y, groups = features(chats)
    other = {s: features(cs) for s, cs in valid.items()}
    oof = np.zeros(len(y))
    preds = {s: [] for s in valid}
    for fit, hold in GroupKFold(5).split(docs, y, groups):
        tfidf = TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), min_df=4, sublinear_tf=True, max_features=110000
        )
        x = tfidf.fit_transform(docs[k] for k in fit)
        lr = LogisticRegression(C=8, max_iter=250, solver="liblinear").fit(x, y[fit])
        oof[hold] = lr.decision_function(tfidf.transform(docs[k] for k in hold))
        for s in valid:
            preds[s].append(lr.decision_function(tfidf.transform(other[s][1])))
        print("fold", len(preds["test"]), flush=True)
    # Both feature sets use the same out-of-fold predictions.
    for name, matrix in rows.items():
        dest = output / (name + ("_full" if full else ""))
        dest.mkdir(parents=True, exist_ok=True)
        cb = CatBoostClassifier(
            iterations=700,
            depth=6,
            learning_rate=0.065,
            l2_leaf_reg=4,
            random_seed=42,
            thread_count=5,
            allow_writing_files=False,
            verbose=150,
        )
        cb.fit(np.column_stack([matrix, oof]), y)
        for split, cs in valid.items():
            linear = np.mean(preds[split], axis=0)
            test_rows = np.column_stack([other[split][0][name], linear])
            tree = cb.predict(test_rows, prediction_type="RawFormulaVal")
            np.save(dest / f"{split}_cb.npy", tree)
            if name == "classic":
                np.save(dest / f"{split}_lr.npy", linear)
            if split == "val":
                print(name, score(cs, choose(cs, tree, 0.0)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, default=Path("runs"))
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    train(args.data, args.output, args.full)
