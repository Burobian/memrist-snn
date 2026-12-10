"""
Пункт 4. Перевірка нюансів пункту 3: від чого насправді залежить провал навчання на мемристорі.

Запуск:  python week4_nuances.py
Результат: таблиці в консолі, results_week4.csv, fig_week4_nuances.png.
Скрипт самостійний: мережа і навчання скопійовані з week3_snn.py без змін,
лише швидкість навчання ETA передається як параметр.

Перевірки:
  А. Швидкість навчання ETA. У пункті 3 усе рахувалось з одним ETA = 0.002.
     Зміна ваги губиться, якщо вона менша за пів кроку між рівнями, а розмір зміни
     пропорційний ETA. Тому перебираємо ETA для кожної кількості рівнів.
     ETA підбирається за «проміжною перевіркою» (20 % навчальних картинок), а остаточна
     точність з обраним ETA рахується один раз на перевірочних картинках, яких підбір не бачив.
  Б. Непарна кількість рівнів. При парній кількості (4, 8, 16, ...) серед рівнів немає
     нуля, і малі початкові ваги округлюються до ±пів кроку. Порівнюємо з 3, 5, 9, 17, 33.
  В. Два способи не губити дрібні поправки (ETA = 0.002, як у пункті 3):
     - «правило Мангеттена»: кожна вага змінюється рівно на один крок у потрібний бік
       (або не змінюється, якщо поправка нульова) — один імпульс на мемристор;
     - ймовірнісне округлення: поправка 0.3 кроку дає +1 крок з ймовірністю 0.3,
       тож у середньому дрібні поправки не губляться.
"""

import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# =====================================================================
# Мережа і навчання — як у пункті 3 (week3_snn.py)
# =====================================================================
T_STEPS = 40          # кроків часу на одне зображення (1 крок = 1 мс)
MAX_PROB = 0.3        # ймовірність вхідного імпульсу за крок для найяскравішого пікселя
BETA = 0.9            # витік мембранного потенціалу за крок (0.9 -> стала часу ~10 мс)
THRESHOLD = 1.0       # поріг спрацювання вихідного нейрона
TARGET_HIGH = 15      # бажана кількість імпульсів правильного нейрона
EPOCHS = 15
BATCH = 32
W_MAX = 0.5           # межі ваг для мемристивного варіанту: [-W_MAX, W_MAX]


def encode(images, rng):
    """Перетворює зображення (значення 0..1) на імпульси: масив [кроки, зразки, 64] з 0 і 1."""
    p = images * MAX_PROB
    return (rng.random((T_STEPS,) + images.shape) < p).astype(np.float32)


def run_network(spikes_in, W):
    """Симуляція вихідного шару. spikes_in: [кроки, зразки, 64], W: [64, 10].
    Повертає кількість імпульсів кожного вихідного нейрона: [зразки, 10]."""
    n_samples = spikes_in.shape[1]
    v = np.zeros((n_samples, W.shape[1]), dtype=np.float32)       # мембранний потенціал
    counts = np.zeros_like(v)
    for t in range(T_STEPS):
        v = BETA * v + spikes_in[t] @ W        # витік + вхідний струм
        fired = v >= THRESHOLD
        counts += fired
        v[fired] = 0.0                          # скидання після імпульсу
    return counts


def predict(counts, rng):
    """Найактивніший нейрон; нічия вирішується випадково (щоб «мовчання» не вгадувало клас 0)."""
    noise = rng.random(counts.shape) * 1e-3
    return np.argmax(counts + noise, axis=1)


class IdealWeights:
    """Ідеальні ваги: дійсні числа."""
    def __init__(self, W0):
        self.W = W0.copy()

    def update(self, dW):
        self.W += dW


class MemristorWeights:
    """Мемристивні ваги: N рівнів провідності в межах [-W_MAX, W_MAX]."""
    def __init__(self, W0, n_levels):
        self.step = 2 * W_MAX / (n_levels - 1)
        self.max_level = n_levels - 1
        # рівень 0 відповідає -W_MAX, рівень max_level відповідає +W_MAX
        self.level = np.clip(np.round((W0 + W_MAX) / self.step), 0, self.max_level)

    @property
    def W(self):
        return (self.level * self.step - W_MAX).astype(np.float32)

    def update(self, dW):
        n_pulses = np.round(dW / self.step)    # скільки імпульсів подати на мемристор
        self.level = np.clip(self.level + n_pulses, 0, self.max_level)


def levels_word(n):
    """Правильна форма слова після числа: 1 рівень, 4 рівні, 16 рівнів."""
    if n % 10 == 1 and n % 100 != 11:
        return 'рівень'
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return 'рівні'
    return 'рівнів'


def train_and_test(make_weights, data, seed, eta):
    """Навчає мережу зі швидкістю eta і повертає точність на перевірці."""
    X_train, X_test, y_train, y_test = data
    rng = np.random.default_rng(seed)
    W0 = rng.normal(0, 0.05, size=(64, 10)).astype(np.float32)
    weights = make_weights(W0)
    targets = np.zeros((len(y_train), 10), dtype=np.float32)
    targets[np.arange(len(y_train)), y_train] = TARGET_HIGH

    for epoch in range(EPOCHS):
        order = rng.permutation(len(y_train))
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH]
            s = encode(X_train[idx], rng)
            counts = run_network(s, weights.W)
            in_counts = s.sum(axis=0)                       # [зразки, 64]
            error = targets[idx] - counts                   # [зразки, 10]
            dW = eta * in_counts.T @ error / len(idx)
            weights.update(dW)

    counts = run_network(encode(X_test, rng), weights.W)
    return np.mean(predict(counts, rng) == y_test)


# =====================================================================
# Пункт 4: нові правила запису і перевірки
# =====================================================================
SEEDS = [0, 1, 2, 3, 4]                       # п'ять зерен замість трьох
ETAS = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]
SWEEP_LEVELS = [32, 16, 8, 4]                 # для перебору ETA
EVEN_LEVELS = [4, 8, 16, 32]
ODD_LEVELS = [3, 5, 9, 17, 33]
ETA_BASE = 0.002                              # як у пункті 3


class ManhattanWeights(MemristorWeights):
    """Кожна вага змінюється рівно на один рівень у бік поправки."""
    def update(self, dW):
        self.level = np.clip(self.level + np.sign(dW), 0, self.max_level)


class StochasticWeights(MemristorWeights):
    """Ймовірнісне округлення: у середньому зміна дорівнює потрібній поправці."""
    def __init__(self, W0, n_levels, seed):
        super().__init__(W0, n_levels)
        self.rng = np.random.default_rng(seed + 1000)

    def update(self, dW):
        n = dW / self.step
        n_pulses = np.floor(n + self.rng.random(n.shape))
        self.level = np.clip(self.level + n_pulses, 0, self.max_level)


def evaluate(make_weights, data, eta=ETA_BASE):
    """Точність (%) для кожного зерна при заданому ETA."""
    return [train_and_test(lambda W0, s=s: make_weights(W0, s), data, s, eta) * 100 for s in SEEDS]


def summary(accs):
    return np.mean(accs), np.std(accs, ddof=1)     # ddof=1: незміщена оцінка розкиду


def main():
    digits = load_digits()
    X = (digits.data / 16.0).astype(np.float32)
    data = train_test_split(X, digits.target, test_size=0.3, random_state=42,
                            stratify=digits.target)
    rows = []   # (перевірка, варіант, рівні, eta, точності)

    def record(check, name, n, eta, accs):
        rows.append((check, name, n, eta, accs))
        m, s = summary(accs)
        print(f"  {name:38s} {m:6.1f} ± {s:3.1f}")
        return m, s

    # ---------------- А. Перебір ETA ----------------
    # Щоб не підбирати ETA за тими самими картинками, на яких потім міряємо точність,
    # з навчальних картинок відкладаємо 20 % як «проміжну перевірку».
    # ETA обирається за нею, а остаточна точність рахується один раз на перевірочних 540.
    X_train, X_test, y_train, y_test = data
    X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2,
                                                  random_state=42, stratify=y_train)
    val_data = (X_fit, X_val, y_fit, y_val)
    print(f"А. Перебір швидкості навчання (зерна {SEEDS})")
    print(f"   підбір: навчання на {len(y_fit)}, проміжна перевірка на {len(y_val)} картинках")

    def make_variant(key):
        if key == 'ideal':
            return lambda W0, s: IdealWeights(W0)
        return lambda W0, s, n=key: MemristorWeights(W0, n)

    def variant_name(key):
        return 'Ідеальні ваги' if key == 'ideal' else f'Мемристор, {key} {levels_word(key)}'

    keys = ['ideal'] + SWEEP_LEVELS
    sweep = {}   # варіант -> [(середнє, розкид) на проміжній перевірці для кожного ETA]
    for eta in ETAS:
        print(f" ETA = {eta}")
        for key in keys:
            sweep.setdefault(key, []).append(
                record('А, проміжна перевірка', variant_name(key), '' if key == 'ideal' else key,
                       eta, evaluate(make_variant(key), val_data, eta)))

    print(f"\n Найкраще ETA (за проміжною перевіркою) і остаточна точність "
          f"(навчання на {len(y_train)}, перевірка на {len(y_test)}):")
    best = {}    # варіант -> (ETA, середнє, розкид) на остаточній перевірці
    for key in keys:
        means = [m for m, _ in sweep[key]]
        eta_best = ETAS[int(np.argmax(means))]
        m, s = record('А, остаточна', variant_name(key) + ', найкраще ETA',
                      '' if key == 'ideal' else key, eta_best,
                      evaluate(make_variant(key), data, eta_best))
        best[key] = (eta_best, m, s)
        step = '' if key == 'ideal' else f'  (крок між рівнями {1 / (key - 1):.3f})'
        print(f"    -> ETA = {eta_best}{step}")

    # ---------------- Б. Парна і непарна кількість рівнів ----------------
    print(f"\nБ. Парна і непарна кількість рівнів (ETA = {ETA_BASE})")
    ideal_base = record('Б, еталон', 'Ідеальні ваги', '', ETA_BASE,
                        evaluate(lambda W0, s: IdealWeights(W0), data))[0]
    levels_res = {}
    for n in sorted(EVEN_LEVELS + ODD_LEVELS):
        check = 'Б, непарна' if n % 2 else 'Б, парна'
        levels_res[n] = record(check, f'Мемристор, {n} {levels_word(n)}', n, ETA_BASE,
                               evaluate(lambda W0, s, n=n: MemristorWeights(W0, n), data))

    # ---------------- В. Способи не губити дрібні поправки ----------------
    print(f"\nВ. Інші правила запису (ETA = {ETA_BASE}, парна кількість рівнів)")
    manhattan, stochastic = {}, {}
    for n in EVEN_LEVELS:
        manhattan[n] = record('В, Мангеттен', f'Мангеттен, {n} {levels_word(n)}', n, ETA_BASE,
                              evaluate(lambda W0, s, n=n: ManhattanWeights(W0, n), data))
    for n in EVEN_LEVELS:
        stochastic[n] = record('В, ймовірнісне', f'Ймовірнісне округлення, {n} {levels_word(n)}',
                               n, ETA_BASE,
                               evaluate(lambda W0, s, n=n: StochasticWeights(W0, n, s), data))

    with open('results_week4.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['check', 'variant', 'levels', 'eta', 'accuracy_mean_%', 'accuracy_std_%']
                   + [f'seed_{s}' for s in SEEDS])
        for check, name, n, eta, accs in rows:
            m, s = summary(accs)
            w.writerow([check, name, n, eta, f'{m:.2f}', f'{s:.2f}'] + [f'{a:.2f}' for a in accs])

    # ---------------- Рисунок ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.4))
    for key, res in sweep.items():
        label = 'ідеальні ваги' if key == 'ideal' else f'{key} {levels_word(key)}'
        style = dict(color='black', ls='--') if key == 'ideal' else {}
        ax1.errorbar(ETAS, [m for m, _ in res], yerr=[s for _, s in res],
                     marker='o', capsize=3, label=label, **style)
    ax1.axvline(ETA_BASE, color='gray', lw=0.7, ls=':')
    ax1.set_xscale('log')
    ax1.set_xlabel('Швидкість навчання ETA (пунктир — значення з пункту 3)')
    ax1.set_ylabel('Точність на проміжній перевірці, %')
    ax1.set_title('А. Підбір швидкості навчання')
    ax1.set_ylim(0, 100)
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=5, fontsize=8)

    def plot(ax, d, **kw):
        ns = sorted(d)
        ax.errorbar(ns, [d[n][0] for n in ns], yerr=[d[n][1] for n in ns], capsize=3, **kw)

    plot(ax2, {n: levels_res[n] for n in EVEN_LEVELS}, marker='o', label='парна кількість (як у пункті 3)')
    plot(ax2, {n: levels_res[n] for n in ODD_LEVELS}, marker='^', label='непарна кількість (є нуль)')
    plot(ax2, manhattan, marker='s', label='правило Мангеттена')
    plot(ax2, stochastic, marker='D', label='ймовірнісне округлення')
    ax2.axhline(ideal_base, color='black', ls='--', label='ідеальні ваги')
    ax2.axhline(10, color='gray', lw=0.7, label='випадкове вгадування')
    ax2.set_xscale('log', base=2)
    ticks = [3, 4, 5, 8, 9, 16, 32]          # 17 і 33 без підписів: злипаються з 16 і 32
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([str(n) for n in ticks])
    ax2.set_xlabel('Кількість рівнів провідності')
    ax2.set_ylabel('Точність на перевірці, %')
    ax2.set_title(f'Б, В. Рівні і правила запису (ETA = {ETA_BASE})')
    ax2.set_ylim(0, 100)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)

    fig.tight_layout()
    fig.savefig('fig_week4_nuances.png', dpi=150)
    print("\nЗбережено results_week4.csv і fig_week4_nuances.png")


if __name__ == '__main__':
    main()
