"""
Пункт 3. Мала імпульсна нейромережа: ідеальні ваги проти мемристивних.

Запуск:  python week3_snn.py
Результат: таблиця точності в консолі, results_week3.csv, fig_week3_levels.png.

Задача: розпізнавання рукописних цифр 8x8 пікселів (набір digits з бібліотеки scikit-learn,
1797 зображень, 10 класів).

Мережа: 64 вхідні нейрони (по одному на піксель) -> 10 вихідних нейронів
        «інтегрувати-і-спрацювати з витоком» (leaky integrate-and-fire).
  - Вхід: кожен піксель перетворюється на випадкову послідовність імпульсів,
    чим яскравіший піксель, тим частіше імпульси.
  - Вихід: відповідь мережі = нейрон, що дав найбільше імпульсів.

Навчання: правило за кількістю імпульсів (аналог правила дельти):
    dW = eta * (бажана кількість - фактична кількість) * (кількість вхідних імпульсів)
  Правильний вихідний нейрон має дати TARGET_HIGH імпульсів, решта — нуль.

Недосконалість мемристора (одна, як у плані): обмежена кількість рівнів провідності.
  Вага зберігається як провідність мемристора, яка може мати лише N дискретних значень
  у межах [-W_MAX, W_MAX]. Зміна ваги — це ціла кількість кроків між сусідніми рівнями;
  якщо потрібна зміна менша за пів кроку, вона просто не відбувається.
"""

import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# ---------------- Параметри мережі ----------------
T_STEPS = 40          # кроків часу на одне зображення (1 крок = 1 мс)
MAX_PROB = 0.3        # ймовірність вхідного імпульсу за крок для найяскравішого пікселя
BETA = 0.9            # витік мембранного потенціалу за крок (0.9 -> стала часу ~10 мс)
THRESHOLD = 1.0       # поріг спрацювання вихідного нейрона
TARGET_HIGH = 15      # бажана кількість імпульсів правильного нейрона
ETA = 0.002           # швидкість навчання
EPOCHS = 15
BATCH = 32
W_MAX = 0.5           # межі ваг для мемристивного варіанту: [-W_MAX, W_MAX]
SEEDS = [0, 1, 2]     # кілька випадкових зерен для усереднення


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
    """Ідеальні ваги: дійсні числа. bounded=True — лише обмежений діапазон, без рівнів."""
    def __init__(self, W0, bounded=False):
        self.W = W0.copy()
        self.bounded = bounded

    def update(self, dW):
        self.W += dW
        if self.bounded:
            np.clip(self.W, -W_MAX, W_MAX, out=self.W)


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


def quantize(W, n_levels):
    """Округлює готові ваги до N рівнів у межах [-W_MAX, W_MAX]."""
    step = 2 * W_MAX / (n_levels - 1)
    return (np.clip(np.round((W + W_MAX) / step), 0, n_levels - 1) * step - W_MAX).astype(np.float32)


def train_and_test(make_weights, data, seed, quantize_after=None):
    """Навчає мережу і повертає точність на перевірці.
    quantize_after=N: навчання з ідеальними вагами, а перед перевіркою ваги
    «записуються» в мемристори з N рівнями (навчання поза пристроєм)."""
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
            dW = ETA * in_counts.T @ error / len(idx)
            weights.update(dW)

    W_final = weights.W if quantize_after is None else quantize(weights.W, quantize_after)
    counts = run_network(encode(X_test, rng), W_final)
    return np.mean(predict(counts, rng) == y_test)


def main():
    digits = load_digits()
    X = (digits.data / 16.0).astype(np.float32)          # пікселі 0..16 -> 0..1
    data = train_test_split(X, digits.target, test_size=0.3, random_state=42,
                            stratify=digits.target)

    variants = [
        ('Ідеальні ваги (дійсні числа)', lambda W0: IdealWeights(W0)),
        ('Обмежений діапазон, без рівнів', lambda W0: IdealWeights(W0, bounded=True)),
    ]
    level_list = [256, 64, 32, 16, 8, 4]
    for n in level_list:
        variants.append((f'Мемристор, {n} {levels_word(n)}', lambda W0, n=n: MemristorWeights(W0, n)))

    # Навчання поза пристроєм: вчимо з ідеальними (обмеженими) вагами, потім записуємо в N рівнів
    offline_levels = [16, 8, 4]
    for n in offline_levels:
        variants.append((f'Навчено ідеально, записано в {n} {levels_word(n)}',
                         lambda W0: IdealWeights(W0, bounded=True), n))

    print(f"Навчання: {len(data[2])} зображень, перевірка: {len(data[3])}, "
          f"зерна {SEEDS}, {EPOCHS} епох\n")
    print(f"{'Варіант':42s} {'точність, %':>12s}   по зернах")
    rows = []
    for name, make, *q in variants:
        qa = q[0] if q else None
        accs = [train_and_test(make, data, s, quantize_after=qa) * 100 for s in SEEDS]
        mean, std = np.mean(accs), np.std(accs)
        rows.append((name, mean, std, accs))
        print(f"{name:42s} {mean:6.1f} ± {std:3.1f}   " + ", ".join(f"{a:.1f}" for a in accs))

    with open('results_week3.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['variant', 'accuracy_mean_%', 'accuracy_std_%'] + [f'seed_{s}' for s in SEEDS])
        for name, mean, std, accs in rows:
            w.writerow([name, f'{mean:.2f}', f'{std:.2f}'] + [f'{a:.2f}' for a in accs])

    # Рисунок: точність від кількості рівнів
    ideal_mean = rows[0][1]
    bounded_mean = rows[1][1]
    mem = rows[2:2 + len(level_list)]
    offline = rows[2 + len(level_list):]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.errorbar(level_list, [r[1] for r in mem], yerr=[r[2] for r in mem],
                marker='o', capsize=4, label='навчання на мемристорі')
    ax.errorbar(offline_levels, [r[1] for r in offline], yerr=[r[2] for r in offline],
                marker='s', capsize=4, color='tab:red', label='навчено ідеально, потім записано')
    ax.axhline(ideal_mean, color='tab:green', ls='--', label='ідеальні ваги')
    ax.axhline(bounded_mean, color='tab:orange', ls=':', label='обмежений діапазон, без рівнів')
    ax.axhline(10, color='gray', lw=0.7, label='випадкове вгадування (10 %)')
    ax.set_xscale('log', base=2)
    ax.set_xticks(level_list)
    ax.set_xticklabels([str(n) for n in level_list])
    ax.set_xlabel('Кількість рівнів провідності')
    ax.set_ylabel('Точність на перевірці, %')
    ax.set_title('Вплив обмеженої кількості рівнів на навчання')
    ax.set_ylim(0, 100)
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig('fig_week3_levels.png', dpi=150)
    print("\nЗбережено results_week3.csv і fig_week3_levels.png")


if __name__ == '__main__':
    main()
