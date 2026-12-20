import csv
import tempfile
import unittest
from pathlib import Path

from evaluate import adjustments, choose, validate
from prices import NONE, Chat, find_spans, score, write_answer


def chat(cid, target, buyer):
    messages = [{"side": True, "text": "Отдам за 14 тысяч"}, {"side": False, "text": buyer}]
    return Chat(cid, "Goods", messages, target, list(find_spans(messages)))


class PriceTests(unittest.TestCase):
    def test_exact_spans(self):
        for price in [
            "12,5к",
            "13 тысяч",
            "1\xa0200\xa0₽",
            "10 т.р.",
            "1 лям",
            "два миллиона",
            "шесть сотен",
            "2.500.000",
            "12 000 рублей",
            "4К",
        ]:
            c = chat("007", price, f"За {price}?")
            self.assertEqual([s.text for s in c.spans], [price])

    def test_placeholders(self):
        c = chat("008", NONE, r"<PERSON_NAME-#7> дорого \uD83D\uDE00")
        self.assertEqual(c.spans, [])

    def test_choice_and_csv(self):
        cs = [chat("007", "12,5к", "За 11к или 12,5к?"), chat("008", NONE, "12 месяцев")]
        pred = choose(cs, [-1.0, 2.0, -2.0], 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answer.csv"
            write_answer(cs, pred, path)
            validate(cs, path)
            with path.open(encoding="utf-8", newline="") as f:
                self.assertEqual(
                    list(csv.reader(f)), [["chat_id", "target_price"], ["007", "12,5к"], ["008", NONE]]
                )

    def test_range_and_rejection(self):
        cs = [chat("1", "12,5к", "Бюджет 10–12,5к"), chat("2", "3000", "За 4000 не готов. Давайте 3000")]
        # In a tie, the upper bound and the non-rejected offer should win.
        self.assertEqual(choose(cs, adjustments(cs), 0), ["12,5к", "3000"])

    def test_reject_duplicate_and_coerced_ids(self):
        cs = [chat("007", NONE, "Цена?"), chat("008", NONE, "Спасибо")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answer.csv"
            for rows in ("007,NONE\n007,NONE", "7,NONE\n008,NONE", "007,\n008,NONE"):
                path.write_text("chat_id,target_price\n" + rows, encoding="utf-8")
                with self.assertRaises(ValueError):
                    validate(cs, path)

    def test_exact_metric(self):
        targets = ["200", NONE, "8.5к", "шесть сотен", NONE]
        cs = [chat(str(i), t, "") for i, t in enumerate(targets)]
        scores = score(cs, ["200", "1 лям", "8к", NONE, NONE])
        self.assertAlmostEqual(scores["Goods"], 1 / 3)
        self.assertAlmostEqual(scores["macro"], 1 / 12)


if __name__ == "__main__":
    unittest.main()
