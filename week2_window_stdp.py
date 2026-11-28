"""
Пункт 2. Віконна функція Йоглекара і правило навчання STDP на мемристорі.

Запуск:  python week2_window_stdp.py
Результат: fig_week2_window.png і fig_week2_stdp.png, звіт перевірок у консолі.

Частина А: та сама модель HP, що й у пункті 1, але рух стану множиться на
           віконну функцію f(x) — «гальмо» біля країв плівки.
Частина Б: пари імпульсів «до» і «після» зі зсувом у часі dt;
           для кожного зсуву міряємо зміну провідності dG.
"""

import numpy as np
import matplotlib.pyplot as plt

# Параметри пристрою беремо з пункту 1, щоб модель була та сама
from week1_hp_model import V0, R_ON, R_OFF, T0, K, resistance


# ---------------- Віконна функція ----------------
P_WINDOW = 2   # показник у віконній функції Йоглекара (ціле число; більше -> пласкіша середина)


def window(x, p=P_WINDOW):
    """Віконна функція Йоглекара і Вольфа (2009): f(x) = 1 - (2x - 1)^(2p).
    Посередині (x = 0.5) дорівнює 1, на краях (x = 0 і x = 1) дорівнює 0."""
    return 1 - (2 * x - 1) ** (2 * p)


def rk4(rate, x0, t):
    """Метод Рунге-Кутти 4-го порядку для dx/dt = rate(t, x) на сітці часу t.
    Якщо стан виходить за межі, де модель має сенс (опір <= 0), рахунок зупиняється."""
    x = np.full(len(t), np.nan)
    x[0] = x0
    for k in range(len(t) - 1):
        h = t[k + 1] - t[k]
        tk, xk = t[k], x[k]
        k1 = rate(tk, xk)
        k2 = rate(tk + h / 2, xk + h / 2 * k1)
        k3 = rate(tk + h / 2, xk + h / 2 * k2)
        k4 = rate(tk + h, xk + h * k3)
        x[k + 1] = xk + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if resistance(x[k + 1]) <= 0 or not np.isfinite(x[k + 1]):
            break   # модель зламалась: далі значення лишаються NaN
    return x


# =====================================================================
# Частина А: перевірка віконної функції
# =====================================================================
def part_a():
    period = 400 * T0          # період, при якому модель з пункту 1 ламається
    omega = 2 * np.pi / period
    x0 = 0.1
    t = np.linspace(0, period, 40001)

    def v(t):
        return V0 * np.sin(omega * t)

    def rate_plain(t, x):      # пункт 1: без гальма
        return K * v(t) / resistance(x)

    def rate_window(t, x):     # пункт 2: те саме, помножене на f(x)
        return K * v(t) / resistance(x) * window(x)

    x_plain = rk4(rate_plain, x0, t)
    x_win = rk4(rate_window, x0, t)

    broke = np.isnan(x_plain).any()
    print("Частина А (віконна функція), період 400 t0 = 4 с:")
    if broke:
        t_break = t[np.argmax(np.isnan(x_plain))]
        print(f"  без вікна: x доходить до {np.nanmax(x_plain):.3f}, модель ламається на t = {t_break:.2f} с")
    print(f"  з вікном:  x від {np.nanmin(x_win):.3f} до {np.nanmax(x_win):.4f}  -> "
          f"{'в межах [0, 1]' if np.nanmax(x_win) <= 1 and np.nanmin(x_win) >= 0 else 'ВИХОДИТЬ'}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = np.linspace(0, 1, 201)
    for p in (1, 2, 5):
        ax1.plot(xs, window(xs, p), label=f'p = {p}')
    ax1.set_xlabel('Стан x = w/D')
    ax1.set_ylabel('f(x)')
    ax1.set_title('Віконна функція Йоглекара')
    ax1.legend()

    ax2.plot(t / T0, x_plain, label='без вікна (пункт 1)')
    ax2.plot(t / T0, x_win, '--', label=f'з вікном, p = {P_WINDOW}')
    ax2.axhline(1, color='gray', lw=0.7)
    ax2.set_xlabel(r'Час $t/t_0$')
    ax2.set_ylabel('Стан x = w/D')
    ax2.set_title('Стан при довгому періоді напруги')
    ax2.legend()
    fig.tight_layout()
    fig.savefig('fig_week2_window.png', dpi=150)


# =====================================================================
# Частина Б: STDP на мемристорі
# =====================================================================
# Форма одного імпульсу нейрона: короткий позитивний пік і повільний від'ємний «хвіст».
A_PEAK = 0.8      # В, висота піку
PEAK_W = 0.02     # с, тривалість піку
A_TAIL = 0.4      # В, глибина хвоста на початку
TAU_TAIL = 0.05   # с, як швидко хвіст згасає
V_TH = 1.0        # В, поріг: напруга нижча за поріг стан не змінює
X_START = 0.5     # початковий стан для кожної пари імпульсів


def spike(t):
    """Напруга одного імпульсу, що почався в момент t = 0."""
    v = np.zeros_like(np.asarray(t, dtype=float))
    peak = (t >= 0) & (t < PEAK_W)
    tail = t >= PEAK_W
    v = np.where(peak, A_PEAK, v)
    v = np.where(tail, -A_TAIL * np.exp(-(t - PEAK_W) / TAU_TAIL), v)
    return v


def rate_threshold(v, x):
    """Стан змінюється лише тією частиною напруги, що перевищує поріг."""
    excess = np.sign(v) * np.maximum(np.abs(v) - V_TH, 0.0)
    return K * excess / resistance(x) * window(x)


def run_pair(dt_spikes, h=1e-4):
    """Імпульс «до» у момент 0, імпульс «після» у момент dt_spikes.
    Напруга на мемристорі = V_після - V_до. Повертає зміну провідності dG."""
    t_start = min(0.0, dt_spikes) - 0.01
    t_end = max(0.0, dt_spikes) + PEAK_W + 8 * TAU_TAIL
    t = np.arange(t_start, t_end, h)

    def rate(tt, x):
        v = spike(tt - dt_spikes) - spike(tt)
        return rate_threshold(v, x)

    x = rk4(rate, X_START, t)
    G0 = 1 / resistance(X_START)
    G1 = 1 / resistance(x[-1])
    return G1 - G0


def part_b():
    # Окремий імпульс не повинен змінювати стан: його напруга нижча за поріг
    print("\nЧастина Б (STDP):")
    print(f"  максимум напруги одного імпульсу: {A_PEAK} В < поріг {V_TH} В "
          f"-> один імпульс стан не змінює")

    dts = np.arange(-0.15, 0.1501, 0.005)
    dG = np.array([run_pair(d) for d in dts])

    # Перевірка кроку: для однієї точки рахуємо з удвічі меншим кроком
    d_test = 0.01
    g1, g2 = run_pair(d_test, 1e-4), run_pair(d_test, 5e-5)
    print(f"  перевірка кроку (dt = 10 мс): dG = {g1:.4e} і {g2:.4e} См, "
          f"різниця {abs(g1 - g2) / abs(g1) * 100:.2f} %")

    G0 = 1 / resistance(X_START)
    rel = dG / G0 * 100     # зміна у відсотках від початкової провідності
    i_max, i_min = np.argmax(rel), np.argmin(rel)
    print(f"  найбільше посилення: {rel[i_max]:+.2f} % при dt = {dts[i_max]*1e3:+.0f} мс")
    print(f"  найбільше ослаблення: {rel[i_min]:+.2f} % при dt = {dts[i_min]*1e3:+.0f} мс")
    active = dts[np.abs(rel) > 1e-6]
    print(f"  зміна є лише при |dt| <= {np.max(np.abs(active))*1e3:.0f} мс; при dt = 0 зміни немає "
          f"(піки збігаються й віднімаються)")

    # Ідеальне STDP: експонента з тим самим максимумом і тим самим масштабом хвоста
    ideal = np.where(dts > 0, rel[i_max] * np.exp(-dts / TAU_TAIL),
                     np.where(dts < 0, rel[i_min] * np.exp(dts / TAU_TAIL), 0.0))

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(dts * 1e3, rel, 'o-', ms=3, label='мемристор (модель)')
    ax.plot(dts * 1e3, ideal, '--', label='ідеальне STDP (експонента)')
    ax.axhline(0, color='gray', lw=0.5)
    ax.axvline(0, color='gray', lw=0.5)
    ax.set_xlabel(r'$\Delta t = t_{після} - t_{до}$, мс')
    ax.set_ylabel(r'$\Delta G / G_0$, %')
    ax.set_title('Зміна провідності від зсуву імпульсів')
    ax.legend()
    fig.tight_layout()
    fig.savefig('fig_week2_stdp.png', dpi=150)


if __name__ == '__main__':
    part_a()
    part_b()
    print("\nЗбережено fig_week2_window.png і fig_week2_stdp.png")
