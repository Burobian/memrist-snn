"""
Тиждень 1. Модель мемристора HP з лінійним дрейфом (Струков та ін., Nature 453, 80 (2008)).

Запуск:  python week1_hp_model.py
Результат: fig_week1_iv.png (петлі струм-напруга для двох частот) і звіт перевірок у консолі.

Рівняння зі статті:
  (5)  v(t) = [ R_ON * x + R_OFF * (1 - x) ] * i(t),      x = w / D
  (6)  dw/dt = mu_v * R_ON / D * i(t)   =>   dx/dt = mu_v * R_ON / D**2 * i(t)
  (7)  w(t) = mu_v * R_ON / D * q(t)    (стан пропорційний заряду, що пройшов)
"""

import numpy as np
import matplotlib.pyplot as plt

# ---------------- Параметри з підпису до рис. 2 ----------------
V0 = 1.0            # амплітуда напруги, В
D = 10e-9           # товщина плівки, м (10 нм)
MU_V = 1e-14        # рухливість домішок, м^2/(В*с)  (= 1e-10 см^2/(В*с))
R_ON = 100.0        # Ом. ПРИПУЩЕННЯ: виводиться лише з нормування струму i0 = v0/R_ON ~ 10 мА
R_OFF = 160 * R_ON  # R_OFF / R_ON = 160

# ---------------- Припущення, яких підпис не дає ----------------
X0 = 0.1            # ПРИПУЩЕННЯ: початковий стан w0/D

# Природний масштаб часу моделі: t0 = D^2 / (mu_v * v0) = 10 мс
T0 = D**2 / (MU_V * V0)
OMEGA0 = 2 * np.pi / (100 * T0)   # ПРИПУЩЕННЯ: основна частота (період = 100 * t0 = 1 с)
FREQS = [OMEGA0, 10 * OMEGA0]     # основна і вдесятеро вища
N_PERIODS = 2

K = MU_V * R_ON / D**2            # dx/dt = K * i
DR = R_OFF - R_ON


def resistance(x):
    return R_ON * x + R_OFF * (1 - x)


def voltage(t, omega):
    return V0 * np.sin(omega * t)


def dxdt(t, x, omega):
    return K * voltage(t, omega) / resistance(x)


def simulate(omega, steps_per_period):
    """Метод Рунге-Кутти 4-го порядку з фіксованим кроком."""
    period = 2 * np.pi / omega
    n = steps_per_period * N_PERIODS
    t = np.linspace(0, N_PERIODS * period, n + 1)
    h = t[1] - t[0]
    x = np.empty(n + 1)
    x[0] = X0
    for k in range(n):
        tk, xk = t[k], x[k]
        k1 = dxdt(tk, xk, omega)
        k2 = dxdt(tk + h / 2, xk + h / 2 * k1, omega)
        k3 = dxdt(tk + h / 2, xk + h / 2 * k2, omega)
        k4 = dxdt(tk + h, xk + h * k3, omega)
        x[k + 1] = xk + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    v = voltage(t, omega)
    i = v / resistance(x)
    return t, v, i, x


def exact_x(t, omega):
    """Точний розв'язок лінійної моделі через потокозчеплення phi = інтеграл v dt.
    dphi/dq = M(q) = R0 - k*q  =>  q = (R0 - sqrt(R0^2 - 2*k*phi)) / k."""
    phi = V0 / omega * (1 - np.cos(omega * t))
    R0 = resistance(X0)
    k = DR * K
    q = (R0 - np.sqrt(R0**2 - 2 * k * phi)) / k
    return X0 + K * q


def loop_area(v, i):
    """Сумарна площа двох пелюсток петлі за один період.
    Петля защемлена (вісімка), пелюстки обходяться в протилежних напрямках,
    тому інтеграл по всьому контуру їх взаємно знищує. Рахуємо кожну половину
    періоду (v > 0 і v < 0) окремо і складаємо модулі."""
    n = len(v) - 1
    half = n // 2
    a1 = abs(np.trapezoid(i[:half + 1], v[:half + 1]))
    a2 = abs(np.trapezoid(i[half:], v[half:]))
    return a1 + a2


def main():
    results = []
    print(f"t0 = D^2/(mu_v v0) = {T0*1e3:.1f} мс,  i0 = v0/R_ON = {V0/R_ON*1e3:.1f} мА")
    for omega in FREQS:
        # Перевірка кроку: зменшуємо вдвічі, поки зміна не стане малою
        steps = 500
        _, _, _, x_prev = simulate(omega, steps)
        while True:
            steps *= 2
            t, v, i, x = simulate(omega, steps)
            diff = np.max(np.abs(x[::2] - x_prev))
            if diff < 1e-9 or steps > 64000:
                break
            x_prev = x
        err_exact = np.max(np.abs(x - exact_x(t, omega)))

        # одна повна петля (останній період)
        n_per = steps
        v1, i1 = v[-n_per - 1:], i[-n_per - 1:]
        i_at_zero_v = np.abs(i[np.isclose(v, 0, atol=1e-12)])

        res = dict(omega=omega, t=t, v=v, i=i, x=x, steps=steps,
                   step_diff=diff, err_exact=err_exact,
                   area=loop_area(v1, i1), xmin=x.min(), xmax=x.max(),
                   i0max=i_at_zero_v.max() if i_at_zero_v.size else 0.0)
        results.append(res)

        f = omega / (2 * np.pi)
        print(f"\nЧастота {f:.3g} Гц (період {1/f:.3g} с):")
        print(f"  кроків на період: {steps}, зміна при здрібненні кроку: {diff:.1e}")
        print(f"  відхилення від точного розв'язку: {err_exact:.1e}")
        print(f"  стан x від {res['xmin']:.3f} до {res['xmax']:.3f}"
              f"  -> {'в межах [0, 1]' if 0 <= res['xmin'] and res['xmax'] <= 1 else 'ВИХОДИТЬ за межі [0, 1]'}")
        print(f"  струм при v = 0: {res['i0max']:.1e} А (петля защемлена, якщо ~0)")
        print(f"  площа петлі: {res['area']:.3e} В*А")

    ratio = results[1]['area'] / results[0]['area']
    print(f"\nВідношення площ (висока / основна частота): {ratio:.3f}")

    # ---------------- Рисунок ----------------
    fig, (ax_iv, ax_t) = plt.subplots(1, 2, figsize=(11, 4.5))
    styles = [dict(color='tab:blue', label=r'$\omega_0$'),
              dict(color='tab:red', ls='--', label=r'$10\,\omega_0$')]
    for res, st in zip(results, styles):
        ax_iv.plot(res['v'] / V0, res['i'] / (V0 / R_ON) * 1e3, **st)
    ax_iv.set_xlabel(r'Напруга $v/v_0$')
    ax_iv.set_ylabel(r'Струм $i/i_0$, $\times10^{-3}$')
    ax_iv.set_title('Петлі струм–напруга (модель HP, лінійний дрейф)')
    ax_iv.axhline(0, color='gray', lw=0.5)
    ax_iv.axvline(0, color='gray', lw=0.5)
    ax_iv.legend()

    for res, st in zip(results, styles):
        ax_t.plot(res['t'] / T0, res['x'], **st)
    ax_t.set_xlabel(r'Час $t/t_0$')
    ax_t.set_ylabel('Стан x = w/D')
    ax_t.set_ylim(0, 1)
    ax_t.set_title('Стан мемристора')
    ax_t.legend()

    fig.tight_layout()
    fig.savefig('fig_week1_iv.png', dpi=150)
    print("\nЗбережено fig_week1_iv.png")


if __name__ == '__main__':
    main()
