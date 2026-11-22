
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, t, chi2

# ==========================================
# ЛАБОРАТОРНА РОБОТА № 4
# Варіант № 8
# ==========================================

# Вхідні дані

x = np.array([
    63.8, 64.0, 63.4, 63.8, 64.6, 64.6, 64.4, 63.8, 64.4, 64.2, 64.8,
    64.0, 63.6, 64.0, 63.6, 64.4, 64.2, 64.6, 64.2, 63.8, 64.4, 63.8,
    63.6, 64.4, 63.2, 65.0, 64.0, 63.4, 64.0, 64.0, 64.0, 64.0, 64.6,
    64.8, 63.8, 64.6, 64.6, 64.4, 64.0, 64.0, 64.6, 64.2, 63.8, 64.0,
    64.6, 64.0, 63.0, 63.6, 63.6, 64.4, 63.6, 64.2, 64.2, 63.6, 62.8,
    63.6, 64.2, 65.0, 64.0, 63.8, 63.0, 63.8, 64.6, 63.2, 63.6, 63.4,
    64.2, 64.4, 63.8, 64.6, 64.0, 63.6, 63.8
])

# Параметри варіанта

alpha = 0.05
a0 = 64.0
sigma_known = 0.6
D0 = 0.135

# Статистичні характеристики

n = len(x)
k = n - 1

x_mean = np.mean(x)
d = np.var(x, ddof=0)
sigma_sample = np.sqrt(d)

s2 = np.var(x, ddof=1)
s = np.sqrt(s2)

# Критичні точки

U = (x_mean - a0) * np.sqrt(n) / sigma_known
U_critical = norm.ppf(1 - alpha / 2)

T = (x_mean - a0) * np.sqrt(n) / s
T_critical = t.ppf(1 - alpha / 2, k)

T_one_critical = t.ppf(1 - alpha, k)

chi_observed = k * s2 / D0

chi_lower = chi2.ppf(alpha / 2, k)
chi_upper = chi2.ppf(1 - alpha / 2, k)

chi_one_critical = chi2.ppf(1 - alpha, k)

# Довірчі інтервали

mean_left = x_mean - T_critical * s / np.sqrt(n)
mean_right = x_mean + T_critical * s / np.sqrt(n)

variance_left = (k * s2) / chi2.ppf(1 - alpha / 2, k)
variance_right = (k * s2) / chi2.ppf(alpha / 2, k)


# ==========================================
# ФУНКЦІЯ 1. РОЗПОДІЛ ЧАСТОТ
# ==========================================

def frequencies():
    print("\n1. СТАТИСТИЧНИЙ РОЗПОДІЛ ЧАСТОТ")
    print("-" * 45)

    values, counts = np.unique(x, return_counts=True)

    print(f"{'Значення':<15}{'Частота':<15}{'Відносна частота'}")
    print("-" * 45)

    for value, count in zip(values, counts):
        print(f"{value:<15.1f}{count:<15}{count/n:.4f}")

    print("-" * 45)
    print(f"Загальна кількість спостережень: {n}")


# ==========================================
# ФУНКЦІЯ 2. СТАТИСТИЧНІ ХАРАКТЕРИСТИКИ
# ==========================================

def statistics():
    print("\n2. СТАТИСТИЧНІ ХАРАКТЕРИСТИКИ")
    print("-" * 45)

    print(f"Обсяг вибірки n = {n}")
    print(f"Вибіркове середнє x̄ = {x_mean:.6f}")
    print(f"Вибіркова дисперсія d = {d:.6f}")
    print(f"Вибіркове відхилення σ = {sigma_sample:.6f}")
    print(f"Виправлена дисперсія s² = {s2:.6f}")
    print(f"Виправлене відхилення s = {s:.6f}")


# ==========================================
# ФУНКЦІЯ 3. U-КРИТЕРІЙ
# ==========================================

def u_test():
    print("\n3. ПЕРЕВІРКА ГІПОТЕЗИ ПРО СЕРЕДНЄ (U-КРИТЕРІЙ)")
    print("-" * 55)

    print("H0: a = a0")
    print("H1: a != a0")

    print(f"\nСпостережуване значення U = {U:.6f}")
    print(f"Критична точка Uкр = ±{U_critical:.6f}")

    if abs(U) > U_critical:
        print("Результат: нульову гіпотезу H0 відхиляємо.")
    else:
        print("Результат: немає підстав відхилити H0.")


# ==========================================
# ФУНКЦІЯ 4. T-КРИТЕРІЙ
# ==========================================

def t_test():
    print("\n4. ПЕРЕВІРКА ГІПОТЕЗИ ПРО СЕРЕДНЄ (T-КРИТЕРІЙ)")
    print("-" * 55)

    print("H0: a = a0")
    print("H1: a != a0")

    print(f"\nКількість ступенів вільності k = {k}")
    print(f"Спостережуване значення T = {T:.6f}")
    print(f"Критична точка Tкр = ±{T_critical:.6f}")

    if abs(T) > T_critical:
        print("Результат: нульову гіпотезу H0 відхиляємо.")
    else:
        print("Результат: немає підстав відхилити H0.")


# ==========================================
# ФУНКЦІЯ 5. ОДНОБІЧНА ПЕРЕВІРКА СЕРЕДНЬОГО
# ==========================================

def one_mean_test():
    print("\n5. ОДНОБІЧНА ПЕРЕВІРКА ГІПОТЕЗИ ПРО СЕРЕДНЄ")
    print("-" * 55)

    print("H0: a = a0")
    print("H1: a > a0")

    print(f"\nСпостережуване значення T = {T:.6f}")
    print(f"Критична точка Tкр = {T_one_critical:.6f}")
    print(f"Критична область: T > {T_one_critical:.6f}")

    if T > T_one_critical:
        print("Результат: нульову гіпотезу H0 відхиляємо.")
    else:
        print("Результат: немає підстав відхилити H0.")


# ==========================================
# ФУНКЦІЯ 6. ДВОБІЧНА ПЕРЕВІРКА ДИСПЕРСІЇ
# ==========================================

def chi_test():
    print("\n6. ДВОБІЧНА ПЕРЕВІРКА ГІПОТЕЗИ ПРО ДИСПЕРСІЮ")
    print("-" * 55)

    print("H0: σ² = D0")
    print("H1: σ² != D0")

    print(f"\nСпостережуване значення χ² = {chi_observed:.6f}")
    print(f"Нижня критична точка = {chi_lower:.6f}")
    print(f"Верхня критична точка = {chi_upper:.6f}")

    if chi_observed < chi_lower or chi_observed > chi_upper:
        print("Результат: нульову гіпотезу H0 відхиляємо.")
    else:
        print("Результат: немає підстав відхилити H0.")


# ==========================================
# ФУНКЦІЯ 7. ОДНОБІЧНА ПЕРЕВІРКА ДИСПЕРСІЇ
# ==========================================

def one_variance_test():
    print("\n7. ОДНОБІЧНА ПЕРЕВІРКА ГІПОТЕЗИ ПРО ДИСПЕРСІЮ")
    print("-" * 55)

    print("H0: σ² = D0")
    print("H1: σ² > D0")

    print(f"\nСпостережуване значення χ² = {chi_observed:.6f}")
    print(f"Критична точка χ²кр = {chi_one_critical:.6f}")
    print(f"Критична область: χ² > {chi_one_critical:.6f}")

    if chi_observed > chi_one_critical:
        print("Результат: нульову гіпотезу H0 відхиляємо.")
    else:
        print("Результат: немає підстав відхилити H0.")


# ==========================================
# ФУНКЦІЯ 8. ДОВІРЧІ ІНТЕРВАЛИ
# ==========================================

def confidence_intervals():
    print("\n8. ДОВІРЧІ ІНТЕРВАЛИ")
    print("-" * 55)

    print("Довірчий інтервал для математичного сподівання:")
    print(f"{mean_left:.6f} < a < {mean_right:.6f}")

    print("\nДовірчий інтервал для дисперсії:")
    print(f"{variance_left:.6f} < σ² < {variance_right:.6f}")

    print("\nПеревірка гіпотетичного середнього:")

    if mean_left <= a0 <= mean_right:
        print("a0 належить довірчому інтервалу.")
    else:
        print("a0 не належить довірчому інтервалу.")

    print("\nПеревірка гіпотетичної дисперсії:")

    if variance_left <= D0 <= variance_right:
        print("D0 належить довірчому інтервалу.")
    else:
        print("D0 не належить довірчому інтервалу.")


# ==========================================
# ФУНКЦІЯ 9. ГРАФІК
# ==========================================

def graph():
    values, counts = np.unique(x, return_counts=True)

    plt.figure(figsize=(10, 6))

    plt.bar(values, counts, width=0.15, edgecolor='black')

    plt.title("Статистичний розподіл температури")
    plt.xlabel("Температура, °C")
    plt.ylabel("Частота")

    plt.xticks(values)
    plt.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.show()


# ==========================================
# ФУНКЦІЯ 10. ПІДСУМКОВА ТАБЛИЦЯ
# ==========================================

def summary():
    print("\n10. ПІДСУМКОВА ТАБЛИЦЯ РЕЗУЛЬТАТІВ")
    print("=" * 85)

    print(f"{'Гіпотеза':<28}{'Статистика':<16}"
          f"{'Критична точка':<20}{'Результат'}")

    print("-" * 85)

    results = [
        ("Середнє (U)", U, f"±{U_critical:.4f}",
         abs(U) > U_critical),

        ("Середнє (T)", T, f"±{T_critical:.4f}",
         abs(T) > T_critical),

        ("Середнє (T, >)", T, f"{T_one_critical:.4f}",
         T > T_one_critical),

        ("Дисперсія (χ²)", chi_observed,
         f"{chi_lower:.4f}; {chi_upper:.4f}",
         chi_observed < chi_lower or chi_observed > chi_upper),

        ("Дисперсія (χ², >)", chi_observed,
         f"{chi_one_critical:.4f}",
         chi_observed > chi_one_critical)
    ]

    for name, value, critical, rejected in results:
        result = "Відхилити H0" if rejected else "Не відхиляти H0"

        print(f"{name:<28}{value:<16.4f}"
              f"{critical:<20}{result}")

    print("=" * 85)


# ==========================================
# ФУНКЦІЯ 11. ВИКОНАННЯ ВСІХ ЗАВДАНЬ
# ==========================================

def all_tasks():
    frequencies()
    statistics()
    u_test()
    t_test()
    one_mean_test()
    chi_test()
    one_variance_test()
    confidence_intervals()
    graph()
    summary()


# ==========================================
# ГОЛОВНЕ МЕНЮ ПРОГРАМИ
# ==========================================

def menu():

    while True:

        print("\n" + "=" * 55)
        print("       ЛАБОРАТОРНА РОБОТА № 4")
        print("              ВАРІАНТ № 8")
        print("=" * 55)

        print("1. Статистичний розподіл частот")
        print("2. Статистичні характеристики")
        print("3. Перевірка гіпотези про середнє (U-критерій)")
        print("4. Перевірка гіпотези про середнє (T-критерій)")
        print("5. Однобічна перевірка гіпотези про середнє")
        print("6. Двобічна перевірка гіпотези про дисперсію")
        print("7. Однобічна перевірка гіпотези про дисперсію")
        print("8. Довірчі інтервали")
        print("9. Побудова графіка частот")
        print("10. Підсумкова таблиця результатів")
        print("11. Виконати всі завдання")
        print("0. Вихід із програми")

        print("=" * 55)

        choice = input("Оберіть пункт меню: ")

        if choice == "1":
            frequencies()

        elif choice == "2":
            statistics()

        elif choice == "3":
            u_test()

        elif choice == "4":
            t_test()

        elif choice == "5":
            one_mean_test()

        elif choice == "6":
            chi_test()

        elif choice == "7":
            one_variance_test()

        elif choice == "8":
            confidence_intervals()

        elif choice == "9":
            graph()

        elif choice == "10":
            summary()

        elif choice == "11":
            all_tasks()

        elif choice == "0":
            print("\nПрограму завершено.")
            break

        else:
            print("\nПомилка! Такого пункту меню не існує.")

        input("\nНатисніть Enter, щоб повернутися до меню...")


# Запуск програми

if __name__ == "__main__":
    menu()