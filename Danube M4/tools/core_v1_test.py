# Ядро v1: само промени. Сигнали: тренд на нивото, Базиаш (1-2 дни), Бездан и Сава (3-5 дни).
# Обучение: 11.2024-12.2025 с Лом като цел (Козлодуй се мени колкото Лом, наклон 1.05).
# Тест: живите дни на 2026 (водомер Козлодуй), същите дни като оценката на M3.
import os, numpy as np, pandas as pd
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bg = pd.read_csv(os.path.join(B, "data/bg_levels.csv"), index_col=0, parse_dates=True).asfreq("D")
up = pd.read_csv(os.path.join(B, "data/upstream/upstream_daily.csv"), index_col=0, parse_dates=True)
lc = pd.read_csv(os.path.join(B, "data/cache/live_anchor_cache_1811.csv"), index_col=0, parse_dates=True).asfreq("D")
ev = pd.read_csv(os.path.join(B, "data/archive_m3/eval_arhiv_M3_redove.csv"), parse_dates=["d"])

def q(name):  # обработени дневни средни, допълнени с реалното време
    s = up.get("QD_" + name)
    rt = up.get("Q_" + name)
    return rt if s is None else s.combine_first(rt)

lB, lZ, lS = np.log(q("Bazias")), np.log(q("Bezdan")), np.log(q("SavaSMitrovica"))

def feats(L):
    idx = L.index
    f = pd.DataFrame(index=idx)
    f["dL1"] = L.diff()
    f["dL3"] = L.diff(3) / 3
    b = lB.reindex(idx); z = lZ.reindex(idx); s = lS.reindex(idx)
    f["b1"] = b.diff(1); f["b2"] = b.diff(2); f["b3"] = b.diff(3)
    f["z3"] = z.diff(3); f["z3l"] = z.shift(2).diff(3)
    f["s3"] = s.diff(3)
    return f

SETS = {"тренд": ["dL1", "dL3"],
        "тренд+Базиаш": ["dL1", "dL3", "b1", "b2", "b3"],
        "тренд+Базиаш+Бездан+Сава": ["dL1", "dL3", "b1", "b2", "b3", "z3", "z3l", "s3"]}
LAM = 1.0

Ltr = bg.lom.loc["2024-11-18":"2025-12-31"].astype(float)          # см
Ftr = feats(Ltr)
Lte = lc.koz.astype(float)                                          # см, водомер Козлодуй
Fte = feats(Lte)

rows = []
for h in range(1, 15):
    ytr = (Ltr.shift(-h) - Ltr).rename("y")
    yte = (Lte.shift(-h) - Lte).rename("y")
    e = ev[ev.h == h].set_index("d")
    for nm, c in SETS.items():
        a = pd.concat([Ftr[c], ytr], axis=1).dropna()
        X = a[c].values; mu, sd = X.mean(0), X.std(0) + 1e-9
        Xs = (X - mu) / sd
        w = np.linalg.solve(Xs.T @ Xs + LAM * np.eye(len(c)), Xs.T @ (a.y.values - a.y.mean()))
        b = pd.concat([Fte[c], yte], axis=1).dropna()
        b = b[b.index.isin(e.index)]
        p = ((b[c].values - mu) / sd) @ w + a.y.mean()
        rows.append({"h": h, "model": nm, "n": len(b), "mae": float(np.abs(b.y.values - p).mean()),
                     "ntr": len(a)})
    s = e[e.index.isin(b.index)]
    rows.append({"h": h, "model": "M3", "n": len(s), "mae": float((s.pub - s.real).abs().mean())})
    rows.append({"h": h, "model": "без промяна", "n": len(s), "mae": float(s.real.abs().mean())})
R = pd.DataFrame(rows)
T = R.pivot(index="h", columns="model", values="mae")[["без промяна", "M3", "тренд", "тренд+Базиаш", "тренд+Базиаш+Бездан+Сава"]]
print("Живо 2026, средна абсолютна грешка (см). Обучение 11.2024-12.2025 (Лом), n обучение ~%d дни" % R.ntr.dropna().iloc[0])
print(T.round(1).to_string())
print("n тест по ден:", R[R.model == "M3"].set_index("h").n.to_dict())

# --- Комбинация: средно от M3 и ядрото (тренд+Базиаш), без нагласяне на тегла ---
print("\nКомбинация 50/50 M3 + ядро (тренд+Базиаш) и дял на дните, в които ядрото е по-близо от M3:")
c = SETS["тренд+Базиаш"]
for h in range(1, 15):
    ytr = (Ltr.shift(-h) - Ltr).rename("y"); yte = (Lte.shift(-h) - Lte).rename("y")
    a = pd.concat([Ftr[c], ytr], axis=1).dropna(); X = a[c].values; mu, sd = X.mean(0), X.std(0) + 1e-9
    w = np.linalg.solve(((X - mu) / sd).T @ ((X - mu) / sd) + LAM * np.eye(len(c)), ((X - mu) / sd).T @ (a.y.values - a.y.mean()))
    e = ev[ev.h == h].set_index("d")
    b = pd.concat([Fte[c], yte], axis=1).dropna(); b = b[b.index.isin(e.index)]
    p = pd.Series(((b[c].values - mu) / sd) @ w + a.y.mean(), index=b.index)
    m3 = e.pub.reindex(b.index); real = b.y
    comb = (p + m3) / 2
    better = float(((p - real).abs() < (m3 - real).abs()).mean() * 100)
    print(" ден %2d: M3 %5.1f | ядро %5.1f | комбинация %5.1f | ядрото по-близо в %3.0f%% от дните" % (
        h, (m3 - real).abs().mean(), (p - real).abs().mean(), (comb - real).abs().mean(), better))
