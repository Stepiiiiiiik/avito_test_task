"""Extra cues for distinguishing a quote, a budget and an offer."""

import re

from prices import HIDDEN

# Each expression has a separate flag. A strong budget cue may be present
# even when there are other numbers in the message (e.g. areas in an estimate).
BEFORE = [
    r"\b(за|до|по)\b\s*[+-]?\s*$",
    r"\bна\s*$",
    r"\bот\s*$",
    r"\b(предложу|предлагаю|могу предложить|дам|даю|даем|куплю|беру|заберу|возьму)\b",
    r"\b(предлагают|предложили|дают|отдают|предлагали|давали|купил[аи]?|брал[аи]?|брали|продал[аи]?|ушл[аои]|наш[её]л|нашла)\b",
    r"\b(продаю|предлагаем вам|отдам|отдаю|продам|продано?|куплено)\b",
    r"\b(бюджет\w*|лимит|предел|потолок|максим\w*|край\w*|минимум|не больше|не более)\b",
    r"\b(думал[аи]?|хотел\w*|рассчитыв\w*|расчит\w*|рассмотр\w*|могу|готов\w*|планир\w*|устро\w*)\b",
    r"\b(районе|около|примерно|порядка|ближе к|хотя бы|в пределах|на руках|есть|всего|только)\b",
    r"\b(пишете|указано|написано|на сайте|в объявлении|в описании|у вас цена|за что|почему)\b",
    r"\b(скин\w*|скидк\w*|доплат\w*|платеж\w*|рассроч\w*|взнос\w*|в месяц|обмен\w*|задат\w*)\b",
    r"\b(цена|сумма|оплата|стоимость|стоит|цену|просите|ценник|заплачу)\b",
]
AFTER = [
    r"^\W*(?:я |вы |сразу |сегодня |завтра |бы |готов )*(?:отда|отдо|уступ|прода|продо|сдад|заб|бер|воз|куп|да[мю]|предл|готов|могу|рассмотр|устро|соглас|поед|приед|забир)",
    r"^\W*(?:это |у меня |могу |мой |на |мне |только |будет )*(?:макс|край|предел|потолок|есть|на руках|больше не|по рукам|налич|договор|деньг|пойд|реаль|можно|получится|сдела)",
    r"^\W*(?:это |мне |уже |я |очень |для меня |пока )*(?:дорого|много|не готов|не могу|не потяну|не куплю|не буду|не интерес|перебор|дороговато)",
    r"^\W*(?:это |была |будет )*(?:цен|за что|за как|стоит|за вс|за шт|за од|за метр|в час|за час|за м|в мес|за сут|за день)",
    r"^\W*(?:руб|тыс|мил|к\b|р\b|₽)",
    r"^\s*[-–—]\s*\d",
    r"^\W*(?:или|и|плюс|с|без)\b",
]
PREV = [
    r"\b(сколько|поч[её]м|какая|какую|что|как)\b.{0,30}(хот|цен|дадит|предл|планир|сумм|готов|рассчит|устро|оцен|бюджет)",
    r"\b(бюджет\w*|предлагайте|предложите|предложения|ваша цена|вашу цену|ваш вариант|хотелки|пожелания|свою цену)\b",
    r"\b(пробег|год|метр|размер|площадь|сколько лет|объ[её]м|модель|адрес|сколько штук)\b",
    r"\b(миним\w*|край\w*|последн\w*|торг\w*|цен\w*|дешев\w*|отдам|могу|выкуп\w*)\b",
]
NEXT = [
    r"\b(нет|не[та]|неа|отказ|не готов|не отдам|не продам|не устраивает|мало|низк\w*|дешев\w*|смешно|не интерес\w*|ищите|увы|не получится|не могу|удачи)\b",
    r"\b(да|ладно|давайте|соглас\w*|приезжайте|устраива\w*|договор\w*|забирай\w*|хорошо|можно)\b",
    r"\b(миним\w*|край\w*|последн\w*|торг\w*|цен\w*|дешев\w*|отдам|готов|выкуп\w*)\b",
]
PATTERNS = [[re.compile(p) for p in pats] for pats in (BEFORE, AFTER, PREV, NEXT)]


def extra_features(c, spans, values, messages, j):
    s = spans[j]
    i = s.msg
    text = c.messages[i]["text"].lower()
    left = HIDDEN.sub("", text[: s.start]).strip()
    right = HIDDEN.sub("", text[s.end :]).strip()
    prev = next(
        (messages[k] for k in range(i - 1, -1, -1) if c.messages[k]["side"] and messages[k].strip()), ""
    )
    after = next(
        (messages[k] for k in range(i + 1, len(messages)) if c.messages[k]["side"] and messages[k].strip()),
        "",
    )
    row = []
    for pats, context in zip(PATTERNS, [left[-48:], right[:48], prev[-140:], after[:140]]):
        row.extend(int(bool(pat.search(context))) for pat in pats)
    value = s.text.lower()
    raw = re.sub(r"[^0-9]", "", value)
    prior = [n for n in values[:j] if n > 0]
    later = [n for n in values[j + 1 :] if n > 0]
    row.extend(
        [
            len(left.split()),
            len(right.split()),
            len(prev),
            len(after),
            len(re.findall(r"\d+", left)),
            len(re.findall(r"\d+", right)),
            bool(re.search(r"\d+\s*[-–—]$", left)),
            bool(re.search(r"за\s*[+/-]*$", left)),
            bool(re.search(r"(?:\bдо|бюджет|хотя бы|готов|предложу|могу)\s*$", left)),
            bool(re.search(r"(?:тыс|мил|₽|руб|[ктр]$)", value)),
            bool(re.search(r"(?:ть|т|к|тыс\w*|тр|т\.р\.?)$", value)),
            bool(re.search(r"(?:р|руб\w*|₽)$", value)),
            bool(re.search(r"мл|лям|мил", value)),
            bool(re.fullmatch(r"[а-яё ]+", value)),
            raw.startswith("0"),
            value in prev,
            value in after,
            bool(re.search(r"\d", prev)),
            bool(re.search(r"\d", after)),
            min(values[j] / max(prior), 100) if prior else -1,
            min(values[j] / max(later), 100) if later else -1,
            sum(n == values[j] for n in prior),
            sum(n == values[j] for n in later),
            sum(n > values[j] for n in prior),
            sum(n > values[j] for n in later),
            sum(0.5 * values[j] <= n <= 2 * values[j] for n in values),
            j > 0 and spans[j - 1].msg == i,
            j + 1 < len(spans) and spans[j + 1].msg == i,
        ]
    )
    return row
