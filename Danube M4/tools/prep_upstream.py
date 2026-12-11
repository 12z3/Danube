# Подготовка на данните от DanubeHIS: дневни редове по станция, проверка на датите.
import os, pandas as pd, numpy as np
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
raw = pd.read_csv(os.path.join(B, "data/upstream/danubehis_danube_2016_2026.csv"))
raw["t"] = pd.to_datetime(raw.time_utc)
NAMES = {"RS42010": "Bezdan", "RS42020": "Bogojevo", "RS42035": "NoviSad", "RS42055": "Smederevo",
         "RS45090": "SavaSMitrovica", "RS45084": "SavaJamena", "RS44020": "TisaSenta", "RS47090": "MoravaLjubicevski",
         "RS47010": "MoravaVarvarin", "RS42929": "TimokZajecar", "RO42001": "Bazias", "RO42013": "Calafat",
         "RO42027": "Giurgiu", "RS42060": "BanatskaPalanka", "RS42070": "Golubac", "RS42050": "Pancevo", "RS42045": "Zemun"}
out = {}
qd = raw[raw.symbol == "Q_mean_daily"].copy()
qd["d"] = (qd.t + pd.Timedelta(hours=1)).dt.normalize()  # 23:00 UTC = 00:00 местно време на СЛЕДВАЩИЯ ден.
# Проверено: промените съвпадат с дневните средни от реалното време на следващия ден (корелация 0.89-1.00).
for c, g in qd.groupby("station"):
    out["QD_" + NAMES[c]] = g.set_index("d").value
rt = raw[raw.symbol.isin(["Q", "h"])].copy()
rt["d"] = rt.t.dt.normalize()
for (c, s), g in rt.groupby(["station", "symbol"]):
    v = g.value.astype(float)
    if s == "Q":
        v = v.where(v > 50)                          # отделните стойности под 50 m3/s (напр. 0.19 при Калафат) са грешки
    out[s + "_" + NAMES[c]] = v.groupby(g.d).mean()
df = pd.DataFrame(out).sort_index().asfreq("D")
df.to_csv(os.path.join(B, "data/upstream/upstream_daily.csv"))
print(df.index.min(), df.index.max(), df.shape)
# проверка на датата на дневните средни: Смедерево QD срещу дневното средно от реалното време
for lag in (-1, 0, 1):
    z = pd.concat([df.QD_Smederevo, df.Q_Smederevo.shift(lag)], axis=1).dropna()
    print("Смедерево QD срещу RT с изместване %+d: n=%d, ср.|разлика| %.1f m3/s" % (lag, len(z), (z.iloc[:, 0] - z.iloc[:, 1]).abs().mean()))
print("Калафат Q: отхвърлени стойности", int((rt[(rt.station == "RO42013") & (rt.symbol == "Q")].value <= 50).sum()))
