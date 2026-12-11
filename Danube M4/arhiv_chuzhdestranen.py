# -*- coding: utf-8 -*-
"""
Архив на нивата в чуждестранния участък на Дунав (ИАППД, appd-bg.org/foreignsection).
Пуска се сам от run_all.py. Не променя нито един модел.

Важно за станциите между Железни врата и Козлодуй: Турну Северин (км 931), Прахово (км 861),
Груя (км 851), Калафат (км 795) и Бекет (км 679, срещу Оряхово). Има и Базиаш (км 1072.5).

Страницата показва числата в сиво, когато са от предния ден (след 00:00 до въвеждането от дежурния),
и в черно, когато са въведени за деня. Затова за всяко число се записва и датата, за която е.
Притоците (Тиса, Сава, Морава) към 23.11.2026 са с еднаква стойност за всички станции.
Такива групи се отбелязват като съмнителни и не се ползват.

Пише: data/chuzhdestranen_uchastak.csv
  колони: zapisano (час на четене), stranica_data, za_data, grupa, darzhava, stanciya, km, nivo_cm, aktualno
"""
import os, re, datetime as dt
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "data", "chuzhdestranen_uchastak.csv")
URL = "https://www.appd-bg.org/foreignsection"


def fetch():
    import requests
    from bs4 import BeautifulSoup
    r = requests.get(URL, headers={"User-Agent": "Mozilla/5.0 (DanubeM4)"}, timeout=30)
    r.raise_for_status()
    r.encoding = r.apparent_encoding or "utf-8"
    soup = BeautifulSoup(r.text, "html.parser")
    head = soup.get_text(" ", strip=True)
    m = re.search(r"чуждестранния участък на река Дунав за (\d{2})\.(\d{2})\.(\d{4})", head)
    if not m:
        raise ValueError("не е намерена датата на страницата")
    pdate = dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    rows, grupa = [], "Дунав"
    for tr in soup.find_all("tr"):
        tds = tr.find_all("td")
        txt = [t.get_text(" ", strip=True) for t in tds]
        if len(tds) == 1 and "ПРИТОЦИ" in txt[0].upper():
            grupa = "приток"
            continue
        if len(tds) < 4:
            continue
        try:
            km = float(txt[2].replace(",", "."))
            lvl = int(re.search(r"-?\d+", txt[3]).group(0))
        except Exception:
            continue
        span = tds[3].find("span")
        style = (span.get("style", "") if span else "").lower()
        aktualno = 0 if "gray" in style or "grey" in style else 1
        rows.append({"stranica_data": pdate.isoformat(),
                     "za_data": (pdate if aktualno else pdate - dt.timedelta(days=1)).isoformat(),
                     "grupa": grupa, "darzhava": txt[0], "stanciya": txt[1], "km": km,
                     "nivo_cm": lvl, "aktualno": aktualno})
    return pd.DataFrame(rows)


def main():
    try:
        df = fetch()
    except Exception as e:
        print(" [Чуждестранен участък] Страницата не се прочете: %s" % str(e)[:120])
        return
    if df.empty:
        print(" [Чуждестранен участък] Не е разчетена нито една станция (форматът може да се е сменил).")
        return
    # притоци с една и съща стойност навсякъде: грешка на страницата
    pr = df[df.grupa == "приток"]
    if len(pr) > 2 and pr.nivo_cm.nunique() == 1:
        df.loc[df.grupa == "приток", "grupa"] = "приток_съмнително"
    df.insert(0, "zapisano", dt.datetime.now().strftime("%Y-%m-%d %H:%M"))
    if os.path.exists(OUT):
        old = pd.read_csv(OUT)
        df = pd.concat([old, df], ignore_index=True)
    # за всяка дата и станция пазим последния прочит, като актуалният има предимство пред сивия
    df = df.sort_values(["za_data", "stanciya", "aktualno", "zapisano"])
    df = df.drop_duplicates(["za_data", "stanciya"], keep="last")
    df.to_csv(OUT, index=False)
    d = df[df.zapisano == df.zapisano.max()]
    kl = d[d.stanciya.isin(["Базиаш", "Прахово", "Груя", "Калафат", "Бекет"])]
    print(" [Чуждестранен участък] Архивирано за %s (%s): %s" % (
        d.za_data.max(), "актуално" if d.aktualno.max() == 1 else "от предния ден",
        ", ".join("%s %d" % (r.stanciya, r.nivo_cm) for r in kl.itertuples())))


if __name__ == "__main__":
    main()
