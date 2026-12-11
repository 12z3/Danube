# Тест: подобрява ли измереният отток нагоре по реката прогнозата за Козлодуй. Обучение 2020-2023, тест 2024.
import os, numpy as np, pandas as pd
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bg = pd.read_csv(os.path.join(B, "data/bg_levels.csv"), index_col=0, parse_dates=True)
up = pd.read_csv(os.path.join(B, "data/upstream/upstream_daily.csv"), index_col=0, parse_dates=True)
df = bg.join(up, how="left")
E = df.E * 100
lqin = np.log(df.QD_Smederevo + df.QD_MoravaLjubicevski)
tr = df.index.year <= 2023
# Крива ниво-отток (обучение): E(t) = a + b ln Qin(t-2) + c ln Qin(t-2)^2
Z = pd.concat([E, lqin.shift(2)], axis=1).dropna(); Z = Z[Z.index.year <= 2023]
cf = np.polyfit(Z.iloc[:, 1], Z.iloc[:, 0], 2)
rating = lambda x: pd.Series(np.polyval(cf, x), index=x.index)
F = pd.DataFrame({
    "dE1": E.diff(), "dE3": E.diff(3) / 3, "dN1": df.ns.diff(),
    "gap0": rating(lqin) - E,                    # водата при Смедерево сега -> кота след ~2 дни, спрямо днес
    "gap1": rating(lqin.shift(1)) - E,           # водата при Смедерево вчера -> кота след ~1 ден
    "dNS3": np.log(df.QD_NoviSad).diff(3), "dBZ3": np.log(df.QD_Bezdan).diff(3),
    "dSV3": np.log(df.QD_SavaSMitrovica).diff(3), "dSM3": lqin.diff(3),
})
base = ["dE1", "dE3", "dN1"]
full = base + ["gap0", "gap1", "dNS3", "dBZ3", "dSV3", "dSM3"]
print(" ден | без промяна | тренд+НС | +отток отгоре | подобрение")
for h in (1, 2, 3, 4, 5, 6, 7, 10):
    y = (E.shift(-h) - E).rename("y")
    Zz = pd.concat([F, y], axis=1).dropna()
    a, b = Zz[Zz.index.year <= 2023], Zz[Zz.index.year == 2024]
    res = []
    for cols in (base, full):
        A = lambda Q: np.c_[np.ones(len(Q)), Q[cols].values]
        w = np.linalg.lstsq(A(a), a.y.values, rcond=None)[0]
        res.append(np.abs(b.y.values - A(b) @ w).mean())
    p0 = np.abs(b.y).mean()
    print(" %3d | %11.1f | %8.1f | %13.1f | %+5.0f%%" % (h, p0, res[0], res[1], 100 * (res[1] - res[0]) / res[0]))
r2 = pd.concat([E, rating(lqin.shift(2))], axis=1).dropna()
print("Крива ниво-отток с отток 2 дни по-рано: СКО остатък %.1f см (2020-2024)" % (r2.iloc[:, 0] - r2.iloc[:, 1]).std())
