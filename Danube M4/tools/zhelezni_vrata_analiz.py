# -*- coding: utf-8 -*-
"""Анализ на регулирането от Железни врата (одобрена стратегия 10.12.2026). Само чете и печата,
пише отчет в sluzhebni/zhelezni_vrata_analiz.txt. Не променя нито един модел.
Данни: DanubeHIS (upstream_daily.csv): ниво h_Calafat, отток Q_Calafat и Q_Bazias, 11.2024-11.2026.
Цел: дневната промяна на Лом (bg_levels.csv, до 12.2025) и грешката на ден 1 на M3 (2026)."""
import os, numpy as np, pandas as pd
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = []
def p(s=""):
    print(s); out.append(s)
u = pd.read_csv(os.path.join(B, "data", "upstream", "upstream_daily.csv"), index_col=0, parse_dates=True).asfreq("D")
L = pd.read_csv(os.path.join(B, "data", "bg_levels.csv"), index_col=0, parse_dates=True)["lom"].astype(float).asfreq("D")
hC, QC, QB = u["h_Calafat"], u["Q_Calafat"], u["Q_Bazias"]
p("Данни: h_Calafat %d дни, Q_Calafat %d, Q_Bazias %d, Лом до %s" % (hC.notna().sum(), QC.notna().sum(), QB.notna().sum(), L.dropna().index.max().date()))
dL1 = L.shift(-1) - L          # промяна на Лом от t до t+1 (целта)
dLprev = L - L.shift(1)
dh = {k: hC.shift(k) - hC.shift(k + 1) for k in range(0, 4)}   # промяна на Калафат с закъснение k
p("\n1) Закъснение: корелация между промяната на Лом (t->t+1) и промяната на нивото в Калафат k дни по-рано")
for k in range(-1, 4):
    x = hC.shift(k) - hC.shift(k + 1)
    d = pd.concat([dL1, x], axis=1).dropna()
    p("   k=%+d  корелация %.2f  (n=%d)" % (k, d.corr().iloc[0, 1], len(d)))
p("\n2) Ден от седмицата: средна промяна (см/ден)")
D = pd.DataFrame({"dL": L - L.shift(1), "dhC": hC - hC.shift(1), "QC": QC, "QB": QB})
D["dow"] = D.index.dayofweek
names = ["пон", "вт", "ср", "чет", "пет", "съб", "нед"]
g = D.dropna(subset=["dhC"]).groupby("dow")
gl = D[(D.index >= "2024-11-17")].dropna(subset=["dL"]).groupby("dow")
for i in range(7):
    a = g.get_group(i) if i in g.groups else pd.DataFrame()
    b = gl.get_group(i) if i in gl.groups else pd.DataFrame()
    p("   %s  Калафат %+5.1f см (n=%d)   Лом %+5.1f см (n=%d)   Q Калафат %6.0f   Q Базиаш %6.0f" % (
        names[i], a["dhC"].mean() if len(a) else np.nan, len(a), b["dL"].mean() if len(b) else np.nan, len(b),
        a["QC"].mean() if len(a) else np.nan, a["QB"].mean() if len(a) else np.nan))
# отношение изтичане/приток по ден от седмицата
r = (QC / QB).dropna()
p("   изтичане/приток (Q Калафат / Q Базиаш) по дни: " + "  ".join("%s %.3f" % (names[i], r[r.index.dayofweek == i].mean()) for i in range(7)))
p("\n3) Модел за промяната на Лом утре, проверка: настройка до 2025-06-30, проверка 2025-07-01..2025-12-30")
X = pd.DataFrame({"dLprev": dLprev, "dh0": dh[0], "dh1": dh[1], "dh2": dh[2]})
for i in range(7):
    X["w%d" % i] = (X.index.dayofweek == i).astype(float)
X["S"] = (QB - QC).rolling(7).sum() / 1000.0     # натрупан баланс на язовира за 7 дни, хил. m3/s*ден
Y = dL1
def fit_eval(cols):
    d = pd.concat([Y.rename("y"), X[cols]], axis=1).dropna()
    tr, te = d[d.index <= "2025-06-30"], d[d.index > "2025-06-30"]
    A = np.c_[np.ones(len(tr)), tr[cols].values]
    b = np.linalg.lstsq(A, tr["y"].values, rcond=None)[0]
    pr = np.c_[np.ones(len(te)), te[cols].values] @ b
    return np.abs(pr - te["y"].values).mean(), len(tr), len(te)
base = pd.concat([Y.rename("y"), X["dLprev"]], axis=1).dropna(); base = base[base.index > "2025-06-30"]
p("   без промяна: %.1f см   постоянство (утре като днес): %.1f см   (n=%d)" % (base["y"].abs().mean(), (base["y"] - base["dLprev"]).abs().mean(), len(base)))
W = ["w%d" % i for i in range(6)]
for nm, cols in [("скорост на Лом", ["dLprev"]), ("+ Калафат днес", ["dLprev", "dh0"]),
                 ("+ Калафат днес и вчера", ["dLprev", "dh0", "dh1"]), ("+ ден от седмицата", ["dLprev", "dh0", "dh1"] + W),
                 ("+ баланс на язовира", ["dLprev", "dh0", "dh1", "S"]), ("всичко", ["dLprev", "dh0", "dh1", "S"] + W)]:
    m, a, b_ = fit_eval(cols)
    p("   %-24s %.1f см (настройка %d, проверка %d)" % (nm, m, a, b_))
open(os.path.join(B, "sluzhebni", "zhelezni_vrata_analiz.txt"), "w", encoding="utf-8").write("\n".join(out))

# 4) Добавя ли Калафат нещо към M3? Грешка на ден 1 на M3 (2026) срещу промяната на Калафат днес (DanubeHIS).
R = pd.read_csv(os.path.join(B, "sluzhebni", "razliki_prognozi.csv"))
R = R[R["ден"] == 1].copy(); R["t"] = pd.to_datetime(R["издадена"]); R = R.set_index("t")
R["e"] = (R["M3_m"] - R["реално_m"]) * 100
R["real"] = (R["реално_m"] - R["без_промяна_m"]) * 100
R["m3"] = (R["M3_m"] - R["без_промяна_m"]) * 100
R["dh0"] = dh[0].reindex(R.index); R["dh1"] = dh[1].reindex(R.index)
R["w"] = R.index.dayofweek
d = R.dropna(subset=["e", "dh0", "dh1", "m3", "real"])
p("\n4) M3 на ден 1, 2026 (дни с Калафат от DanubeHIS): n=%d, грешка M3 %.1f см" % (len(d), d["e"].abs().mean()))
p("   корелация на грешката на M3 с промяната на Калафат днес: %.2f, вчера: %.2f" % (d["e"].corr(d["dh0"]), d["e"].corr(d["dh1"])))
def loo(cols):
    e = []
    for i in range(len(d)):
        tr = d.drop(d.index[i]); A = np.c_[np.ones(len(tr)), tr[cols].values]
        b = np.linalg.lstsq(A, tr["real"].values, rcond=None)[0]
        e.append(np.r_[1, d.iloc[i][cols].values.astype(float)] @ b - d.iloc[i]["real"])
    return np.abs(e).mean()
for cols in (["m3"], ["m3", "dh0"], ["m3", "dh0", "dh1"]):
    p("   с оставяне на един случай, %-16s %.1f см" % ("+".join(cols), loo(cols)))
open(os.path.join(B, "sluzhebni", "zhelezni_vrata_analiz.txt"), "w", encoding="utf-8").write("\n".join(out))
