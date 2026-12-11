# -*- coding: utf-8 -*-
"""Диагностика (само чете, нищо не записва): защо физиката на M4v2 дава покачване за дни 7-14.
Разлага прогнозата на физиката по съставки: пренесен измерен отток, бъдещ прираст по подбасейни
(от валежа и температурата на ECMWF), скорост на Козлодуй. Показва и валежа и температурата напред.
Пуска се от PyCharm: tools/diag_fizika_razlozhenie.py (нужна е мрежа към Open-Meteo и DanubeHIS не е нужен)."""
import sys, os, json, inspect
import pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.argv = [sys.argv[0], "--offline"]          # да не записва нищо при зареждането
import DanubeM4_v2 as v2
src = inspect.getsource(v2.physics).replace('res[h] = float(coef["C_%d" % h] @ x)', 'res[h] = coef["C_%d" % h] * x')
ns = dict(v2.__dict__)
exec(src, ns)
par = json.load(open(os.path.join(v2.MET, "hbv_params.json")))
cj = json.load(open(os.path.join(v2.MET, "m4v2_coef.json")))
ops = pd.read_csv(v2.OPS, index_col=0, parse_dates=True)
fc = v2.fetch_meteo(par)
res = ns["physics"](par, cj, ops, fc, v2.v1.koz_series())
imena = ["константа", "пренесен отток"] + ["бъдещ " + b for b in v2.BS] + ["скорост 1 ден", "скорост 3 дни"]
print("Физика на M4v2 по съставки, см (издаване %s):" % v2.TODAY)
for h in (1, 3, 5, 6, 7, 10, 14):
    print(" ден %2d  общо %+7.1f  |  " % (h, res[h].sum()) + "  ".join("%s %+.1f" % (n, c) for n, c in zip(imena, res[h])))
t = pd.Timestamp(v2.TODAY)
print("\nВалеж напред (мм, 14 дни) и средна температура (°C) по подбасейни:")
for b in v2.BS:
    p = fc["P_" + b][fc.index >= t]
    tt = fc["T_" + b][fc.index >= t]
    print(" %-7s валеж %6.1f мм, по дни: %s | темп. %+.1f" % (b, p.sum(), " ".join("%.0f" % x for x in p.values[:14]), tt.mean()))
