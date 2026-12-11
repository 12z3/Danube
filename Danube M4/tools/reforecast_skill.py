# Колко струва ПРОГНОЗНИЯТ отток на GloFAS (архив на минали прогнози 2020-2022) за котата при Козлодуй.
# Сравнение: тренд само  срещу  тренд + промяна на прогнозния отток (ln Q(h) - ln Q(1)).
# Кръстосана проверка по години: обучение на 2 години, тест на третата.
import os, numpy as np, pandas as pd
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rf = pd.read_csv(os.path.join(B, "data/reforecast/glofas_reforecast_Kozloduy.csv"), parse_dates=["init"])
bg = pd.read_csv(os.path.join(B, "data/bg_levels.csv"), index_col=0, parse_dates=True).asfreq("D")
E = bg.E * 100
Q = rf.pivot(index="init", columns="lead", values="Q")
lq = np.log(Q)
rows = []
for t in Q.index:
    if t not in E.index or pd.isna(E.get(t)):
        continue
    e0, e1, e3 = E.get(t), E.get(t - pd.Timedelta(days=1)), E.get(t - pd.Timedelta(days=3))
    if any(pd.isna(x) for x in (e1, e3)):
        continue
    for h in range(1, 15):
        eh = E.get(t + pd.Timedelta(days=h))
        if pd.isna(eh):
            continue
        rows.append({"t": t, "h": h, "y": eh - e0, "dE1": e0 - e1, "dE3": (e0 - e3) / 3,
                     "dq": lq.loc[t, h] - lq.loc[t, 1], "lev": e0 / 100})
D = pd.DataFrame(rows)
def cv(cols, sub):
    err = []
    for yr in (2020, 2021, 2022):
        tr, te = sub[sub.t.dt.year != yr], sub[sub.t.dt.year == yr]
        if len(te) < 5:
            continue
        A = lambda X: np.c_[np.ones(len(X)), X[cols].values]
        w = np.linalg.lstsq(A(tr), tr.y.values, rcond=None)[0]
        err.append(np.abs(te.y.values - A(te) @ w))
    return np.concatenate(err).mean() if err else np.nan
print("Средна абсолютна грешка (см), кръстосана проверка по години 2020-2022")
print(" ден |   n | без промяна | тренд | тренд+прогнозен отток | подобрение | корел. dq-y")
for h in range(1, 15):
    s = D[D.h == h]
    print(" %3d | %3d | %11.1f | %5.1f | %21.1f | %+9.0f%% | %.2f" % (
        h, len(s), s.y.abs().mean(), cv(["dE1", "dE3"], s), cv(["dE1", "dE3", "dq"], s),
        100 * (cv(["dE1", "dE3", "dq"], s) / cv(["dE1", "dE3"], s) - 1), s[["dq", "y"]].corr().iloc[0, 1]))
low = D[D.lev < D.lev.quantile(0.33)]
print("\nСамо при ниско ниво (долната третина, кота < %.2f m):" % D.lev.quantile(0.33))
for h in (3, 5, 7, 10, 14):
    s = low[low.h == h]
    print(" ден %2d (n=%d): тренд %.1f | тренд+прогнозен отток %.1f | корел. %.2f" % (
        h, len(s), cv(["dE1", "dE3"], s), cv(["dE1", "dE3", "dq"], s), s[["dq", "y"]].corr().iloc[0, 1]))
