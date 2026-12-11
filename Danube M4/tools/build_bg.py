# Дневни нива на Лом, Оряхово и Ново село от PDF архивите на ИАППД и реконструкция на котата при Козлодуй.
import os, re, glob, datetime as dt
import pdfplumber, pandas as pd
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def parse(path):
    text = "\n".join((p.extract_text() or "") for p in pdfplumber.open(path).pages)
    flat = re.sub(r"\s*\n\s*", " ", re.sub(r"[ \t]+", " ", text))
    first = re.search(r"\d{2}\.\d{2}\.\d{4}", flat)
    head = flat[:first.start()] if first else flat
    head = re.sub(r"(?<=\d)\s+(?=[\d.])", "", head); head = re.sub(r"(?<=\.)\s+(?=\d)", "", head)
    m = re.search(r"km\s+(\d+\.\d+).{0,80}?кота\s+на\s+нулата\s*[-–—]?\s*(\d+\.\d+)\s*m", head, re.I | re.S)
    ser = {}
    for rm in re.finditer(r"(\d{2}\.\d{2}\.\d{4})\s+(-?\d+)", flat):
        try: ser[dt.datetime.strptime(rm.group(1), "%d.%m.%Y").date()] = int(rm.group(2))
        except ValueError: pass
    return float(m.group(1)), float(m.group(2)), ser
rows, meta = {}, {}
for st, key in [("lom", "Лом"), ("ory", "Оряхово"), ("ns", "Ново_Село")]:
    for f in sorted(glob.glob(os.path.join(B, "data/stations_pdf/*%s*.pdf" % key))):
        km, k0, s = parse(f); meta[st] = (km, k0)
        for d, v in s.items(): rows.setdefault(d, {})[st] = v
df = pd.DataFrame.from_dict(rows, orient="index").sort_index(); df.index = pd.to_datetime(df.index); df = df.asfreq("D")
wO = (meta["lom"][0] - 703.9) / (meta["lom"][0] - meta["ory"][0])
df["E"] = (1 - wO) * (meta["lom"][1] + df.lom / 100) + wO * (meta["ory"][1] + df.ory / 100)
df.index.name = "date"
df.to_csv(os.path.join(B, "data/bg_levels.csv"))
print(meta, "wO=%.3f" % wO, df.index.min(), df.index.max(), df.notna().sum().to_dict())
