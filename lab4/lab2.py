import math
import matplotlib.pyplot as plt


A = math.pi / 4
B = math.pi / 3
YA_DERIVATIVE = 3 + math.pi / 2
YB_CONDITION = 3 + math.pi * (4 - math.sqrt(3)) / 3

EPSILON = 0.000001


def p(x):
    return 0.0


def q(x):
    return -2 * (1 + math.tan(x) ** 2)


def g(x):
    return 0.0


def exact(x):
    return 1 + (x + 1) * math.tan(x)


def system(x, u):
    return [u[1], g(x) - p(x) * u[1] - q(x) * u[0]]


def read_input(filename):
    with open(filename, "r", encoding="utf-8") as file:
        lines = [line.strip() for line in file if line.strip()]

    return int(lines[0])


def runge_kutta(n, u0):
    h = (B - A) / n
    u = u0[:]
    result = [u[:]]

    for k in range(n):
        x = A + k * h

        k1 = [h * v for v in system(x, u)]
        k2 = [h * v for v in system(x + h / 2, [u[i] + k1[i] / 2 for i in range(2)])]
        k3 = [h * v for v in system(x + h / 2, [u[i] + k2[i] / 2 for i in range(2)])]
        k4 = [h * v for v in system(x + h, [u[i] + k3[i] for i in range(2)])]

        u = [u[i] + (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6 for i in range(2)]
        result.append(u)

    return result


def phi(eta, n):
    u = runge_kutta(n, [eta, YA_DERIVATIVE])[-1]
    return u[1] - u[0] - YB_CONDITION


def shooting(n):
    eta_prev = 1.0
    eta = 2.0
    phi_prev = phi(eta_prev, n)
    phi_cur = phi(eta, n)

    print("j   eta_j          |Phi(eta_j)|")
    print("0   {:.9f}   {:.3e}".format(eta_prev, abs(phi_prev)))
    print("1   {:.9f}   {:.3e}".format(eta, abs(phi_cur)))

    j = 1

    while abs(phi_cur) > EPSILON:
        if phi_cur == phi_prev:
            raise ValueError("Метод секущих не может продолжить: Phi(eta) не меняется")

        eta_next = eta - (eta - eta_prev) / (phi_cur - phi_prev) * phi_cur
        eta_prev, phi_prev = eta, phi_cur
        eta = eta_next
        phi_cur = phi(eta, n)
        j += 1

        print("{}   {:.9f}   {:.3e}".format(j, eta, abs(phi_cur)))

        if j > 100:
            raise ValueError("Метод стрельбы не сошёлся")

    return [u[0] for u in runge_kutta(n, [eta, YA_DERIVATIVE])]


def solve_gauss(matrix, rhs):
    n = len(rhs)
    m = [matrix[i][:] + [rhs[i]] for i in range(n)]

    for k in range(n):
        pivot = k
        for i in range(k + 1, n):
            if abs(m[i][k]) > abs(m[pivot][k]):
                pivot = i

        if abs(m[pivot][k]) < 1e-12:
            raise ValueError("Система вырождена")

        m[k], m[pivot] = m[pivot], m[k]

        for i in range(k + 1, n):
            factor = m[i][k] / m[k][k]

            for j in range(k, n + 1):
                m[i][j] -= factor * m[k][j]

    y = [0.0] * n

    for i in range(n - 1, -1, -1):
        s = m[i][n]

        for j in range(i + 1, n):
            s -= m[i][j] * y[j]

        y[i] = s / m[i][i]

    return y


def finite_difference(n):
    h = (B - A) / n
    size = n + 1
    matrix = [[0.0] * size for i in range(size)]
    rhs = [0.0] * size

    matrix[0][0] = -3 / (2 * h)
    matrix[0][1] = 4 / (2 * h)
    matrix[0][2] = -1 / (2 * h)
    rhs[0] = YA_DERIVATIVE

    for k in range(1, n):
        x = A + k * h
        matrix[k][k - 1] = 1 - p(x) * h / 2
        matrix[k][k] = -2 + h * h * q(x)
        matrix[k][k + 1] = 1 + p(x) * h / 2
        rhs[k] = h * h * g(x)

    matrix[n][n - 2] = 1 / (2 * h)
    matrix[n][n - 1] = -4 / (2 * h)
    matrix[n][n] = 3 / (2 * h) - 1
    rhs[n] = YB_CONDITION

    return solve_gauss(matrix, rhs)


def report(name, order, coarse, fine, h):
    print("\n" + name + " (порядок p = {})".format(order))
    print("x          y(h)       y(h/2)     точное     |ошибка|   оценка Рунге")

    max_exact = 0.0
    max_runge = 0.0

    for k in range(len(coarse)):
        x = A + k * h
        value = fine[2 * k]
        error = abs(value - exact(x))
        runge = abs(value - coarse[k]) / (2 ** order - 1)

        max_exact = max(max_exact, error)
        max_runge = max(max_runge, runge)

        print("{:.5f}   {:.6f}   {:.6f}   {:.6f}   {:.2e}   {:.2e}".format(
            x, coarse[k], value, exact(x), error, runge))

    print("Максимальная ошибка по точному решению: {:.2e}".format(max_exact))
    print("Максимальная оценка по Рунге-Ромбергу: {:.2e}".format(max_runge))


def plot_result(n, data):
    h = (B - A) / n
    count = 500
    x_values = [A + (B - A) * i / count for i in range(count + 1)]
    y_exact = [exact(x) for x in x_values]

    plt.figure(figsize=(9, 6))

    for i in range(len(data)):
        label, values, step_h = data[i]
        nodes = [A + k * step_h for k in range(len(values))]
        plt.scatter(nodes, values, color="C{}".format(i), label=label)

    plt.plot(x_values, y_exact, color="C4", linewidth=2, label="Точное решение")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    try:
        n = read_input("2.txt")
    except (OSError, ValueError, IndexError):
        print("Ошибка чтения файла.")
        return

    if n < 2:
        print("Число отрезков должно быть не меньше 2.")
        return

    h = (B - A) / n

    print("Краевая задача: y'' - 2(1 + tg^2(x))y = 0")
    print("y'({:.5f}) = {:.5f}".format(A, YA_DERIVATIVE))
    print("y'({:.5f}) - y({:.5f}) = {:.5f}".format(B, B, YB_CONDITION))
    print("Отрезок [{:.5f}, {:.5f}], шаги h = {:.5f} и h/2 = {:.5f}".format(A, B, h, h / 2))

    try:
        print("\nМетод стрельбы, шаг h:")
        shoot_coarse = shooting(n)
        print("\nМетод стрельбы, шаг h/2:")
        shoot_fine = shooting(2 * n)

        fd_coarse = finite_difference(n)
        fd_fine = finite_difference(2 * n)
    except ValueError as error:
        print("Ошибка:", error)
        return

    report("Метод стрельбы", 4, shoot_coarse, shoot_fine, h)
    report("Конечно-разностный метод", 2, fd_coarse, fd_fine, h)

    plot_result(n, [
        ("Метод стрельбы, h = {:.4f}".format(h), shoot_coarse, h),
        ("Метод стрельбы, h = {:.4f}".format(h / 2), shoot_fine, h / 2),
        ("Конечно-разностный метод, h = {:.4f}".format(h), fd_coarse, h),
        ("Конечно-разностный метод, h = {:.4f}".format(h / 2), fd_fine, h / 2),
    ])


if __name__ == "__main__":
    main()