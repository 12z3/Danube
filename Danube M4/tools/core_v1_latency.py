# Същият тест като core_v1_test.py, но с реалното закъснение на данните за Базиаш:
# в деня t е известна стойността от t-1 или t-2 (на страницата latest-results Базиаш е на около 2 дни).
import os, sys, numpy as np, pandas as pd
sys.argv = [sys.argv[0]]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "core_v1_test.py"), encoding="utf-8").read()
src = src.split("SETS = {")[0]
for D in (0, 1, 2):
    ns = {"__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "core_v1_test.py")}
    exec(src.replace('lB, lZ, lS = np.log(q("Bazias"))', 'lB, lZ, lS = np.log(q("Bazias")).shift(%d)' % D), ns)
    Ltr, Lte, Ftr, Fte, ev = ns["feats"](ns["bg"].lom.loc["2024-11-18":"2025-12-31"].astype(float)), None, None, None, ns["ev"]
    Ltr = ns["bg"].lom.loc["2024-11-18":"2025-12-31"].astype(float); Ftr = ns["feats"](Ltr)
    Lte = ns["lc"].koz.astype(float); Fte = ns["feats"](Lte)
    c = ["dL1", "dL3", "b1", "b2", "b3"]
    out = []
    for h in (1, 2, 3, 5, 7, 10, 12, 14):
        ytr = (Ltr.shift(-h) - Ltr).rename("y"); yte = (Lte.shift(-h) - Lte).rename("y")
        a = pd.concat([Ftr[c], ytr], axis=1).dropna(); X = a[c].values; mu, sd = X.mean(0), X.std(0) + 1e-9
        Xs = (X - mu) / sd; w = np.linalg.solve(Xs.T @ Xs + np.eye(len(c)), Xs.T @ (a.y.values - a.y.mean()))
        e = ev[ev.h == h].set_index("d")
        b = pd.concat([Fte[c], yte], axis=1).dropna(); b = b[b.index.isin(e.index)]
        p = pd.Series(((b[c].values - mu) / sd) @ w + a.y.mean(), index=b.index)
        m3 = e.pub.reindex(b.index); r = b.y
        out.append("д%d: M3 %.1f ядро %.1f 50/50 %.1f" % (h, (m3 - r).abs().mean(), (p - r).abs().mean(), ((p + m3) / 2 - r).abs().mean()))
    print("Закъснение на Базиаш %d дни:\n  " % D + "\n  ".join(out))
