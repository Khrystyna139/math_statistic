import math
from scipy.stats import chi2
import matplotlib.pyplot as plt


# ==========================================
# ПРАКТИЧНА РОБОТА №5
# ВАРІАНТ №8
# ==========================================

# Початкові дані: ємність конденсатора, мкФ

x = [
    10.04, 10.04, 9.92, 9.95, 9.98, 10.00, 10.00, 10.01, 10.00, 9.96, 9.97,
    10.04, 10.02, 10.02, 10.04, 9.98, 10.03, 10.05, 9.96, 10.03, 9.98, 10.02,
    10.00, 9.95, 9.99, 10.01, 10.00, 10.00, 10.02, 10.02, 10.00, 9.99, 9.93,
    10.03, 10.05, 10.01, 9.99, 9.98, 10.01, 9.96, 10.04, 9.97, 10.02, 9.97,
    9.99, 9.98, 10.00, 10.05, 9.96, 9.97, 9.94, 9.98, 10.00, 9.99, 10.01,
    10.04, 10.04, 10.00, 10.04, 10.03, 9.94, 10.03, 10.03, 9.93, 10.03, 10.02,
    9.98
]

n = len(x)
alpha = 0.05


# ==========================================
# ДОПОМІЖНІ ФУНКЦІЇ
# ==========================================

def normal_cdf(z):
    """Функція розподілу стандартного нормального закону."""
    return (1 + math.erf(z / math.sqrt(2))) / 2


def calculate():

    # 1. Групування вибірки за формулою Стерджеса

    xmin = min(x)
    xmax = max(x)
    R = xmax - xmin

    K = round(1 + 3.322 * math.log10(n))

    h = math.ceil((R / K) * 100) / 100

    a0 = math.floor(xmin / h) * h

    borders = [
        round(a0 + i * h, 2)
        for i in range(K + 1)
    ]

    # Обчислення спостережуваних частот

    ni = []

    for i in range(K):

        if i == K - 1:
            count = sum(
                1 for value in x
                if borders[i] <= value <= borders[i + 1]
            )
        else:
            count = sum(
                1 for value in x
                if borders[i] <= value < borders[i + 1]
            )

        ni.append(count)

    # Середини інтервалів

    xi = [
        (borders[i] + borders[i + 1]) / 2
        for i in range(K)
    ]

    # 2. Вибіркове середнє та дисперсія

    mean_x = sum(
        ni[i] * xi[i] for i in range(K)
    ) / n

    Dv = sum(
        ni[i] * xi[i] ** 2 for i in range(K)
    ) / n - mean_x ** 2

    sigma = math.sqrt(Dv)

    # 3. Теоретичні частоти

    theoretical = []

    for i in range(K):

        if i == 0:
            z1 = -math.inf
            F1 = 0
        else:
            z1 = (borders[i] - mean_x) / sigma
            F1 = normal_cdf(z1)

        if i == K - 1:
            z2 = math.inf
            F2 = 1
        else:
            z2 = (borders[i + 1] - mean_x) / sigma
            F2 = normal_cdf(z2)

        pi = F2 - F1

        theoretical.append(n * pi)

    # Формування таблиці інтервалів

    groups = []

    for i in range(K):

        groups.append({
            "left": borders[i],
            "right": borders[i + 1],
            "observed": ni[i],
            "theoretical": theoretical[i]
        })

    # 4. Об'єднання груп із частотами меншими за 5

    while len(groups) > 1:

        small = [
            i for i, group in enumerate(groups)
            if group["theoretical"] < 5
        ]

        if not small:
            break

        i = small[0]

        if i == 0:
            j = 1

        elif i == len(groups) - 1:
            j = i - 1

        else:
            left_value = groups[i - 1]["theoretical"]
            right_value = groups[i + 1]["theoretical"]

            if left_value <= right_value:
                j = i - 1
            else:
                j = i + 1

        first = min(i, j)
        second = max(i, j)

        merged = {
            "left": groups[first]["left"],
            "right": groups[second]["right"],
            "observed": (
                groups[first]["observed"]
                + groups[second]["observed"]
            ),
            "theoretical": (
                groups[first]["theoretical"]
                + groups[second]["theoretical"]
            )
        }

        groups[first] = merged
        del groups[second]

    # 5. Критерій Пірсона

    chi_observed = sum(
        (g["observed"] - g["theoretical"]) ** 2
        / g["theoretical"]
        for g in groups
    )

    s = len(groups)

    k = s - 3

    if k > 0:
        chi_critical = chi2.ppf(1 - alpha, k)
    else:
        chi_critical = None

    return {
        "xmin": xmin,
        "xmax": xmax,
        "R": R,
        "K": K,
        "h": h,
        "borders": borders,
        "ni": ni,
        "xi": xi,
        "mean": mean_x,
        "Dv": Dv,
        "sigma": sigma,
        "theoretical": theoretical,
        "groups": groups,
        "s": s,
        "k": k,
        "chi_observed": chi_observed,
        "chi_critical": chi_critical
    }


# ==========================================
# 1. ГРУПУВАННЯ ВИБІРКИ
# ==========================================

def task1(res):

    print("\n1. ГРУПУВАННЯ ВИБІРКИ\n")

    print("Обсяг вибірки n =", n)
    print("Мінімальне значення =", res["xmin"])
    print("Максимальне значення =", res["xmax"])
    print("Розмах варіації R =", res["R"])
    print("Кількість інтервалів K =", res["K"])
    print("Крок інтервалу h =", res["h"])

    print("\nІнтервальний варіаційний ряд:")
    print("-" * 55)

    print(f"{'Інтервал':<22}{'Середина':<15}{'Частота'}")

    for i in range(res["K"]):

        print(
            f"[{res['borders'][i]:.2f}; "
            f"{res['borders'][i+1]:.2f})"
            f"{res['xi'][i]:>12.3f}"
            f"{res['ni'][i]:>12}"
        )

    print("-" * 55)

    print("Сума частот =", sum(res["ni"]))
    print("Перевірка обсягу вибірки:", sum(res["ni"]), "=", n)


# ==========================================
# 2. ЧИСЛОВІ ХАРАКТЕРИСТИКИ
# ==========================================

def task2(res):

    print("\n2. ЧИСЛОВІ ХАРАКТЕРИСТИКИ\n")

    print("Вибіркове середнє =", round(res["mean"], 6))

    print("Вибіркова дисперсія =", round(res["Dv"], 8))

    print(
        "Середнє квадратичне відхилення =",
        round(res["sigma"], 6)
    )


# ==========================================
# 3. ТЕОРЕТИЧНІ ЧАСТОТИ
# ==========================================

def task3(res):

    print("\n3. ТЕОРЕТИЧНІ ЧАСТОТИ\n")

    print(
        f"{'Інтервал':<22}"
        f"{'n_i':<12}"
        f"{'n_i теор.'}"
    )

    print("-" * 50)

    for i in range(res["K"]):

        print(
            f"[{res['borders'][i]:.2f}; "
            f"{res['borders'][i+1]:.2f})"
            f"{res['ni'][i]:>12}"
            f"{res['theoretical'][i]:>14.4f}"
        )

    print("-" * 50)

    print(
        "Сума теоретичних частот =",
        round(sum(res["theoretical"]), 6)
    )


# ==========================================
# 4. ОБ'ЄДНАННЯ МАЛОЧИСЕЛЬНИХ ГРУП
# ==========================================

def task4(res):

    print("\n4. ОБ'ЄДНАННЯ МАЛОЧИСЕЛЬНИХ ГРУП\n")

    print("Об'єднуємо групи, теоретична частота яких менша за 5.\n")

    print(
        f"{'Інтервал':<22}"
        f"{'n_i':<12}"
        f"{'n_i теор.'}"
    )

    print("-" * 50)

    for g in res["groups"]:

        print(
            f"[{g['left']:.2f}; {g['right']:.2f}]"
            f"{g['observed']:>12}"
            f"{g['theoretical']:>14.4f}"
        )

    print("-" * 50)

    print("Кількість груп після об'єднання s =", res["s"])


# ==========================================
# 5. КРИТЕРІЙ ЗГОДИ ПІРСОНА
# ==========================================

def task5(res):

    print("\n5. КРИТЕРІЙ ЗГОДИ ПІРСОНА\n")

    print(
        "Спостережуване значення chi^2 =",
        round(res["chi_observed"], 6)
    )

    print("Кількість груп s =", res["s"])

    print("Число степенів вільності k = s - 3 =", res["k"])

    if res["chi_critical"] is not None:

        print(
            "Критичне значення chi^2 =",
            round(res["chi_critical"], 6)
        )

    else:
        print("Недостатньо степенів вільності.")


# ==========================================
# 6. СТАТИСТИЧНИЙ ВИСНОВОК
# ==========================================

def task6(res):

    print("\n6. СТАТИСТИЧНИЙ ВИСНОВОК\n")

    print("Рівень значущості alpha =", alpha)

    print(
        "chi^2 спостережуване =",
        round(res["chi_observed"], 6)
    )

    if res["chi_critical"] is None:

        print("Неможливо зробити висновок.")
        return

    print(
        "chi^2 критичне =",
        round(res["chi_critical"], 6)
    )

    print()

    if res["chi_observed"] > res["chi_critical"]:

        print("Оскільки chi^2 спост > chi^2 крит,")
        print("нульову гіпотезу H0 відхиляємо.")

        print(
            "\nВисновок: вибіркові дані не узгоджуються "
            "з гіпотезою про нормальний розподіл "
            "генеральної сукупності."
        )

    else:

        print("Оскільки chi^2 спост <= chi^2 крит,")
        print("немає підстав відхиляти нульову гіпотезу H0.")

        print(
            "\nВисновок: вибіркові дані узгоджуються "
            "з гіпотезою про нормальний розподіл "
            "генеральної сукупності."
        )


# ==========================================
# 7. ПОБУДОВА ДІАГРАМИ
# ==========================================

def task7(res):

    print("\n7. ДІАГРАМА ЧАСТОТ\n")

    groups = res["groups"]

    labels = [
        f"[{g['left']:.2f}; {g['right']:.2f}]"
        for g in groups
    ]

    observed = [g["observed"] for g in groups]

    theoretical = [g["theoretical"] for g in groups]

    positions = list(range(len(groups)))

    width = 0.35

    plt.figure(figsize=(10, 6))

    plt.bar(
        [p - width / 2 for p in positions],
        observed,
        width,
        label="Спостережувані частоти"
    )

    plt.bar(
        [p + width / 2 for p in positions],
        theoretical,
        width,
        label="Теоретичні частоти"
    )

    plt.xticks(positions, labels, rotation=30)

    plt.xlabel("Інтервали")

    plt.ylabel("Частоти")

    plt.title("Спостережувані та теоретичні частоти")

    plt.legend()

    plt.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()

    plt.show()


# ==========================================
# ГОЛОВНЕ КОНСОЛЬНЕ МЕНЮ
# ==========================================

while True:

    print("\n========================================")
    print("          ПРАКТИЧНА РОБОТА №5")
    print("               ВАРІАНТ №8")
    print("========================================")

    print("1 - Групування вибірки")
    print("2 - Обчислення числових характеристик")
    print("3 - Обчислення теоретичних частот")
    print("4 - Об'єднання малочисельних груп")
    print("5 - Обчислення критерію Пірсона")
    print("6 - Статистичний висновок")
    print("7 - Побудова діаграми")
    print("0 - Вихід із програми")

    print("========================================")

    choice = input("Оберіть пункт меню: ")

    if choice == "0":

        print("\nПрограму завершено.")
        break

    elif choice in ["1", "2", "3", "4", "5", "6", "7"]:

        res = calculate()

        if choice == "1":
            task1(res)

        elif choice == "2":
            task2(res)

        elif choice == "3":
            task3(res)

        elif choice == "4":
            task4(res)

        elif choice == "5":
            task5(res)

        elif choice == "6":
            task6(res)

        elif choice == "7":
            task7(res)

    else:

        print("\nПомилка! Введіть число від 0 до 7.")