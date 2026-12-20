"""Context adjustments for Services, where most numbers are not offers."""

import re

# The marker separates nearby context on either side of the price.
SURCHARGE = re.compile(
    r"(?:доплат\w*|скидк\w*|сброс\w*|снижени\w*|задат\w*|взнос\w*|переплат\w*)"
    r"\s*(?:в размере|до|за|в|всего|максимум|примерно|будет)?\s*#"
    r"|#\W*(?:скидк|сброс|скинете|снизите|доплат|задат|аванс|предоплат|взнос)"
)
QUESTION = re.compile(
    r"(?:что входит|входит ли|написано|объявлени\w*|вы пишете|указан\w*|так понимаю|"
    r"правильно поним\w*|уточнить|актуальн\w*|верно ли|в описании).{0,35}#"
    r"|#\W*(?:это )?(?:за что|за как\w*|верно|правильно понял|получается|актуальн\w*)"
)
FINANCING = re.compile(r"(?:кредит\w*|рассроч\w*|ипотек\w*|плат[её]ж\w*).{0,15}#")
HISTORY = re.compile(
    r"(?:раньше|уже|вчера|в прошлом|в том|прошлый раз|в прошлый|когда-то|у других|"
    r"в другом месте).{0,32}#|#.{0,6}(?:продавал|купил|взял|брали|наш[её]л|сделали|продал|делал)"
    r"|(?:покупал[аи]?|платил[аи]?|брал[аи]?|заказывал[аи]?)\s*(?:по|за)?\s*#"
)
INTENT = re.compile(
    r"(?:уложи\w*|мне бы|нам бы|рас+чит\w*|планиру\w*|желательно|хотелось бы|можно|давайте)"
    r"\s*(?:до|на|за|в|по|только)?\s*#"
    r"|#\W*(?:могу|даю|дам|заберу|беру|возьму|поедете|сделаете|готов|договоримся|интересно|можете|желательно|потолок|бюджет)"
)
MEASUREMENT = re.compile(
    r"\b(?:пробег|размер|объ[её]м|модель|артикул|форм[ауые]|номер|код|площадь|высота|ширина|длина)"
    r"\s*(?:до|максимум|примерно|около|№)?\s*#"
    r"|#\s*(?:км|мм|см|кг|кв\.?\s*м|штук|шт|метров|часов|минут)\b"
)


def service_context(chat):
    result = []
    for span in chat.spans:
        raw = chat.messages[span.msg]["text"].lower()
        before = raw[max(0, span.start - 60) : span.start]
        after = raw[span.end : span.end + 50]
        context = before + "#" + after
        delta = 0.0
        if SURCHARGE.search(context) or MEASUREMENT.search(context):
            delta -= 3
        if QUESTION.search(context) or FINANCING.search(context):
            delta -= 1.5
        if HISTORY.search(context):
            delta -= 1
        if INTENT.search(context):
            delta += 1
        result.append(delta)
    return result
