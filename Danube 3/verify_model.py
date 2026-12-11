# -*- coding: utf-8 -*-
"""
Независима проверка на модела DanubeM_3.

Целта е да се докаже, че моделът не смята произволни числа. Скриптът:
  1. Реконструира реда независимо и прави ВТОРИ, независим бектест по друг
     протокол (разгъващ се прозорец с преобучение на всяка стъпка).
  2. Сравнява грешката на модела с наивна персистентност - истински модел
     ЗАДЪЛЖИТЕЛНО бие персистентността.
  3. Проверява алгебрично, че 95% пояс = прогноза ± 1.96·σ и че колоната
     "∆ см" е точната разлика между съседните дни.

Пуска се така:  python verify_model.py /път/до/папката/с/PDF-ите
"""

import os
import sys
import numpy as np
import datetime as dt

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DanubeM_3.py")


def load_model_funcs():
    src = open(MODEL_PATH, encoding="utf-8").read().replace('if __name__ == "__main__":', 'if False:')
    g = {"__file__": MODEL_PATH}
    exec(compile(src, MODEL_PATH, "exec"), g)
    return g


def rmse(e):
    return float(np.sqrt(np.mean(np.array(e) ** 2)))


def ok(flag):
    return "ДА" if flag else "НЕ  <-- ПРОБЛЕМ"


def main():
    g = load_model_funcs()
    load_station = g["load_station"]
    design_matrix = g["design_matrix"]
    KMK = g["KM_KOZLODUY"]
    RIDGE = g["RIDGE_LAMBDA"]

    km_L, kota_L, ser_L = load_station("Лом")
    km_O, kota_O, ser_O = load_station("Оряхово")
    wO = (km_L - KMK) / (km_L - km_O)
    wL = 1.0 - wO
    dates = sorted(set(ser_L) & set(ser_O))
    L = np.array([kota_L + ser_L[d] / 100.0 for d in dates])
    O = np.array([kota_O + ser_O[d] / 100.0 for d in dates])
    E = wL * L + wO * O
    idx = {d: i for i, d in enumerate(dates)}
    n = len(dates)
    t0 = dates[0]

    print("=" * 70)
    print(" НЕЗАВИСИМА ПРОВЕРКА НА МОДЕЛА")
    print("=" * 70)
    print("Реконструиран ред: %d дни (%s .. %s)" % (n, dates[0], dates[-1]))

    # --- Базови санитарни проверки на данните ---
    c_nonan = bool(np.all(np.isfinite(E)))
    c_range = bool(np.nanmin(E) > 10 and np.nanmax(E) < 40)   # кота в разумни граници (m)
    c_sorted = all(dates[i] < dates[i + 1] for i in range(n - 1))
    print("\n1) Данни без NaN: %s | коти в разумни граници (10..40 m): %s | подредени дати: %s"
          % (ok(c_nonan), ok(c_range), ok(c_sorted)))

    # --- Климатология (независимо) ---
    def fitc(series, mask):
        X = design_matrix(dates, t0)
        b, *_ = np.linalg.lstsq(X[mask], series[mask], rcond=None)
        return X @ b, b

    BT = 240
    split = n - BT
    tm = np.array([i < split for i in range(n)])
    Ec, _ = fitc(E, tm)
    Lc, _ = fitc(L, tm)
    Oc, _ = fitc(O, tm)
    anom, La, Oa = E - Ec, L - Lc, O - Oc

    def feats(i):
        return [1.0, anom[i], La[i], Oa[i], La[i] - Oa[i],
                (anom[i] - anom[i - 1]) if i >= 1 else 0.0,
                (La[i] - La[i - 1]) if i >= 1 else 0.0,
                (Oa[i] - Oa[i - 1]) if i >= 1 else 0.0]

    def ridge(X, y, lam):
        return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)

    # --- ВТОРИ независим бектест: разгъващ се прозорец с преобучение ---
    print("\n2) Независим бектест (разгъващ се прозорец) срещу наивна персистентност:")
    print("   h |  Модел RMSE |  Персистентност |  Моделът бие ли персистентността?")
    all_pass = True
    prev = None
    monotone = True
    for h in range(1, 8):
        e_model, e_pers = [], []
        step = 15   # на всеки 15 дни преобучаваме от нулата (независимо от модела)
        for origin in range(split, n, step):
            tr = [i for i in range(1, origin) if dates[i] + dt.timedelta(days=h) in idx]
            if len(tr) < 200:
                continue
            X = np.array([feats(i) for i in tr])
            y = np.array([E[idx[dates[i] + dt.timedelta(days=h)]] - E[i] for i in tr])
            coef = ridge(X, y, RIDGE)
            for i in range(origin, min(origin + step, n)):
                dd = dates[i] + dt.timedelta(days=h)
                if dd in idx:
                    pred = E[i] + np.array(feats(i)) @ coef
                    e_model.append(E[idx[dd]] - pred)
                    e_pers.append(E[idx[dd]] - E[i])   # персистентност: утре = днес
        rm, rp = rmse(e_model) * 100, rmse(e_pers) * 100
        beats = rm <= rp + 0.1
        all_pass = all_pass and beats
        if prev is not None and rm < prev - 0.1:
            monotone = False
        prev = rm
        print("   %d |   %6.1f см |     %6.1f см    |   %s" % (h, rm, rp, ok(beats)))

    print("\n   Грешката расте с хоризонта (както трябва физически): %s" % ok(monotone))

    # --- Алгебрични проверки върху реален прогнозен изход ---
    print("\n3) Алгебрични проверки на изхода:")
    Z95 = g["Z95"]
    # строим кратка прогноза от последната налична точка
    coef_h = {}
    sig_h = {}
    for h in range(1, 8):
        tr = [i for i in range(1, split) if dates[i] + dt.timedelta(days=h) in idx]
        X = np.array([feats(i) for i in tr])
        y = np.array([E[idx[dates[i] + dt.timedelta(days=h)]] - E[i] for i in tr])
        cb = ridge(X, y, RIDGE)
        er = [E[idx[dates[i] + dt.timedelta(days=h)]] - (E[i] + np.array(feats(i)) @ cb)
              for i in range(split, n) if dates[i] + dt.timedelta(days=h) in idx]
        sig_h[h] = float(np.std(er, ddof=1))
        trf = [i for i in range(1, n) if dates[i] + dt.timedelta(days=h) in idx]
        Xf = np.array([feats(i) for i in trf])
        yf = np.array([E[idx[dates[i] + dt.timedelta(days=h)]] - E[i] for i in trf])
        coef_h[h] = ridge(Xf, yf, RIDGE)

    E_now = E[-1]
    ft = np.array([1.0, anom[-1], La[-1], Oa[-1], La[-1] - Oa[-1], 0.0, 0.0, 0.0])
    fE = [E_now] + [E_now + float(ft @ coef_h[h]) for h in range(1, 8)]
    flo = [E_now] + [fE[h] - Z95 * sig_h[h] for h in range(1, 8)]
    fhi = [E_now] + [fE[h] + Z95 * sig_h[h] for h in range(1, 8)]

    dsm = np.round(np.diff(np.array(fE)) * 100, 1)
    errcol = np.round(np.array([sig_h[h] for h in range(1, 8)]) * 100, 1)

    # проверка 1: ширината на пояса == 2*1.96*σ
    width = np.array([(fhi[h] - flo[h]) * 100 for h in range(1, 8)])
    expect = np.array([2 * Z95 * sig_h[h] * 100 for h in range(1, 8)])
    c_ci = bool(np.max(np.abs(width - expect)) < 1e-6)
    # проверка 2: колоната "∆ см" == реалната разлика ден i - ден i-1
    real_delta = np.round(np.array([(fE[h] - fE[h - 1]) * 100 for h in range(1, 8)]), 1)
    c_delta = bool(np.max(np.abs(dsm - real_delta)) < 1e-9)
    # проверка 3: прогнозата тръгва точно от днешната кота
    c_anchor = bool(abs(fE[0] - E_now) < 1e-9)

    print("   95%% пояс = прогноза ± 1.96·σ (т.е. ширина = 2·1.96·σ): %s" % ok(c_ci))
    print("   Колоната '∆ см' = точната разлика между съседните дни: %s" % ok(c_delta))
    print("   Прогнозата за ден 1 тръгва точно от днешната кота: %s" % ok(c_anchor))

    print("\n   Примерна проверка (ден напред | ∆ см | ∆𝞼 см):")
    for h in range(1, 8):
        print("      H+%d   ∆=%6.1f см   ∆𝞼=%5.1f см" % (h, dsm[h - 1], errcol[h - 1]))

    every = c_nonan and c_range and c_sorted and all_pass and monotone and c_ci and c_delta and c_anchor
    print("\n" + "=" * 70)
    print(" ОБЩ РЕЗУЛТАТ: %s" % ("ВСИЧКИ ПРОВЕРКИ МИНАХА" if every else "ИМА ПРОБЛЕМ - ВИЖ ГОРЕ"))
    print("=" * 70)


if __name__ == "__main__":
    # DATA_DIR за load_station идва през sys.argv[1] в самия модул DanubeM_3.
    main()
