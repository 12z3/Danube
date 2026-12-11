# Оценка на сегашния модел DanubeM_3 върху архива: публикувана прогноза срещу реалния водомер.
import glob, os, re, sys, datetime as dt
import numpy as np, pandas as pd
from openpyxl import load_workbook
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
fl = pd.read_csv(f"{BASE}/SysArchCashe/forecast_log.csv")
lc = pd.read_csv(f"{BASE}/SysArchCashe/live_anchor_cache.csv")
koz = {}
for _, r in lc.iterrows():
    if pd.notna(r["koz"]): koz[dt.date.fromisoformat(r["date"])] = float(r["koz"])
for _, r in fl.iterrows():
    if pd.notna(r["koz_cm"]): koz.setdefault(dt.date.fromisoformat(r["date"]), float(r["koz_cm"]))
# последното пускане за всеки ден
runs = {}
for f in glob.glob(f"{BASE}/ResArchive/**/prognoza_kozloduy - *.xlsx", recursive=True):
    b = os.path.basename(f)
    if b.startswith("~$"): continue
    d = dt.datetime.strptime(b.split(" - ")[1], "%d.%m.%Y").date()
    if d not in runs or b.split(" - ")[2] > os.path.basename(runs[d]).split(" - ")[2]: runs[d] = f
num = r"(-?\d+(?:\.\d+)?)"
rx = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})\s+(\d+)\s+" + r"\s+".join([num]*6))
pub = {}
for d, f in sorted(runs.items()):
    ws = load_workbook(f, read_only=True)["Прогноза"]
    lines = [str(r[0]) for r in ws.iter_rows(values_only=True) if r and r[0]]
    s = next((i for i, l in enumerate(lines) if "14-ДНЕВНА ПРОГНОЗА" in l), None)
    if s is None: continue
    dl = []
    for l in lines[s+1:]:
        m = rx.match(l)
        if m: dl.append(float(m.group(6)))
        elif dl: break
    if len(dl) == 14: pub[d] = np.cumsum(dl)
raw = {}
for _, r in fl.iterrows():
    v = [r.get("pred_c%d" % h) for h in range(1, 15)]
    if all(pd.notna(x) for x in v): raw[dt.date.fromisoformat(r["date"])] = np.array(v, float)
print("Пускания с публикувана таблица: %d (%s..%s), със сурова прогноза в дневника: %d" % (len(pub), min(pub), max(pub), len(raw)))
def slope3(d):
    p = [koz.get(d - dt.timedelta(days=k)) for k in (0, 3)]
    return None if None in p else (p[0] - p[1]) / 3.0
rows = []
for d, pc in pub.items():
    if d not in koz: continue
    s3 = slope3(d)
    for h in range(1, 15):
        t = d + dt.timedelta(days=h)
        if t not in koz: continue
        real = koz[t] - koz[d]
        rows.append(dict(d=d, h=h, real=real, pub=pc[h-1], raw=(raw[d][h-1] if d in raw else np.nan),
                         trend=(s3 * h if s3 is not None else np.nan), s3=s3))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(BASE, "SysArchCashe", "eval_arhiv_M3_redove.csv"), index=False)
def tab(sub, title):
    print("\n" + title)
    print(" Ден   n | MAE публ. | MAE без пром. | MAE тренд3 | Отклон. публ. | Посока вярна публ. (|реално|>=5)")
    for h in range(1, 15):
        s = sub[sub.h == h]
        if len(s) < 3: continue
        e = s.pub - s.real
        st = s.dropna(subset=["trend"])
        big = s[s.real.abs() >= 5]
        dirok = (np.sign(big.pub) == np.sign(big.real)).mean() * 100 if len(big) else np.nan
        print(" %3d %3d | %9.1f | %13.1f | %10.1f | %+13.1f | %5.0f%% от %d" % (h, len(s), e.abs().mean(), s.real.abs().mean(),
              (st.trend - st.real).abs().mean() if len(st) else np.nan, e.mean(), dirok, len(big)))
tab(df, "ВСИЧКИ ДНИ (грешка в см, реалност = промяна на водомера Козлодуй)")
dyn = df.s3.abs() >= 2.0
tab(df[dyn], "ДИНАМИЧНИ ДНИ (наблюдаван наклон за 3 дни >= 2 см/ден при издаването)")
tab(df[~dyn & df.s3.notna()], "ЗАСТОЙНИ ДНИ (наклон < 2 см/ден)")
# сурова срещу публикувана, където има и двете
both = df.dropna(subset=["raw"])
print("\nСУРОВА срещу ПУБЛИКУВАНА (само дни със сурова прогноза в дневника)")
print(" Ден   n | MAE сурова | MAE публ. | MAE без пром.")
for h in range(1, 15):
    s = both[both.h == h]
    if len(s) < 3: continue
    print(" %3d %3d | %10.1f | %9.1f | %13.1f" % (h, len(s), (s.raw - s.real).abs().mean(), (s.pub - s.real).abs().mean(), s.real.abs().mean()))
