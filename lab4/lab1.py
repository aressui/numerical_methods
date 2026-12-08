import math
import matplotlib.pyplot as plt


def f(x, y, z):
    return (1 + 2 * math.tan(x) ** 2) * y


def exact(x):
    return 1 / math.cos(x) + math.sin(x) + x / math.cos(x)


def system(x, u):
    return [u[1], f(x, u[0], u[1])]


def read_input(filename):
    with open(filename, "r", encoding="utf-8") as file:
        lines = [line.strip() for line in file if line.strip()]

    a, b = [float(value) for value in lines[0].split()]
    h = float(lines[1])

    return a, b, h


def steps_count(a, b, h):
    n = round((b - a) / h)

    if n < 4 or abs((b - a) / h - n) > 1e-9:
        raise ValueError("Отрезок должен делиться на целое число шагов (не меньше 4)")

    return n


def euler(a, h, n, u0):
    u = u0[:]
    result = [u[:]]

    for k in range(n):
        x = a + k * h
        d = system(x, u)
        u = [u[i] + h * d[i] for i in range(2)]
        result.append(u)

    return result


def runge_kutta(a, h, n, u0):
    u = u0[:]
    result = [u[:]]

    for k in range(n):
        x = a + k * h

        k1 = [h * v for v in system(x, u)]
        k2 = [h * v for v in system(x + h / 2, [u[i] + k1[i] / 2 for i in range(2)])]
        k3 = [h * v for v in system(x + h / 2, [u[i] + k2[i] / 2 for i in range(2)])]
        k4 = [h * v for v in system(x + h, [u[i] + k3[i] for i in range(2)])]

        u = [u[i] + (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6 for i in range(2)]
        result.append(u)

    return result


def adams(a, h, n, u0):
    result = runge_kutta(a, h, 3, u0)
    derivs = [system(a + k * h, result[k]) for k in range(4)]

    for k in range(3, n):
        u = result[k]
        new = []

        for i in range(2):
            s = 55 * derivs[k][i] - 59 * derivs[k - 1][i] + 37 * derivs[k - 2][i] - 9 * derivs[k - 3][i]
            new.append(u[i] + h / 24 * s)

        result.append(new)
        derivs.append(system(a + (k + 1) * h, new))

    return result


def report(name, p, a, h, y_coarse, y_fine):
    print("\n" + name + " (порядок p = {})".format(p))
    print("x        y(h)       y(h/2)     точное     |ошибка|   оценка Рунге")

    max_exact = 0.0
    max_runge = 0.0

    for k in range(len(y_coarse)):
        x = a + k * h
        fine = y_fine[2 * k]
        error = abs(fine - exact(x))
        runge = abs(fine - y_coarse[k]) / (2 ** p - 1)

        max_exact = max(max_exact, error)
        max_runge = max(max_runge, runge)

        print("{:.2f}   {:.6f}   {:.6f}   {:.6f}   {:.2e}   {:.2e}".format(
            x, y_coarse[k], fine, exact(x), error, runge))

    print("Максимальная ошибка по точному решению: {:.2e}".format(max_exact))
    print("Максимальная оценка по Рунге-Ромбергу: {:.2e}".format(max_runge))


def plot_result(a, b, h, data):
    count = 500
    x_values = [a + (b - a) * i / count for i in range(count + 1)]
    y_exact = [exact(x) for x in x_values]

    plt.figure(figsize=(9, 6))

    colors = ["C0", "C1", "C2"]

    for i in range(len(data)):
        name, short, coarse, fine = data[i]
        coarse_x = [a + k * h for k in range(len(coarse))]
        fine_x = [a + k * h / 2 for k in range(len(fine))]

        plt.scatter(coarse_x, coarse, color=colors[i], label="Метод " + name)
        plt.plot(fine_x, fine, color=colors[i], label="{}, $h={}$".format(short, h / 2))

    plt.plot(x_values, y_exact, color="C3", linewidth=2, label="Точное решение")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    try:
        a, b, h = read_input("1.txt")
        n = steps_count(a, b, h)
    except (OSError, ValueError, IndexError) as error:
        print("Ошибка:", error)
        return

    u0 = [1.0, 2.0]

    print("Задача Коши: y'' = (1 + 2tg^2(x))y, y({}) = {}, y'({}) = {}".format(a, u0[0], a, u0[1]))
    print("Отрезок [{}, {}], шаги h = {} и h/2 = {}".format(a, b, h, h / 2))

    methods = [
        ("Эйлера", "Эйлер", euler, 1),
        ("Рунге-Кутты 4-ого порядка", "Рунге-Кутта", runge_kutta, 4),
        ("Адамса 4-ого порядка", "Адамс", adams, 4),
    ]

    data = []

    for name, short, method, p in methods:
        coarse = [u[0] for u in method(a, h, n, u0)]
        fine = [u[0] for u in method(a, h / 2, 2 * n, u0)]

        report("Метод " + name, p, a, h, coarse, fine)
        data.append((name, short, coarse, fine))

    plot_result(a, b, h, data)


if __name__ == "__main__":
    main()