import numpy as np
import math

# --- Fungsi f ---
def f1(x, y):
    return x**2 + x*y - 10

def f2(x, y):
    return y + 3*x*y**2 - 57

# --- g1A dan g2A (fungsi iterasi yang diminta untuk NIMx=0) ---
def g1A(x, y):
    val = 10 - x*y
    if val < 0:
        # hindari nilai kompleks: return nan supaya kamu melihat divergen
        return float('nan')
    return math.sqrt(val)

def g2A(x, y):
    val = 57 - 3*x*(y**2)
    if val < 0:
        return float('nan')
    return math.sqrt(val)

# --- Jacobi ---
def jacobi(x0, y0, eps=1e-6, max_iter=200):
    x, y = x0, y0
    table = []
    for r in range(max_iter):
        x_next = g1A(x, y)
        y_next = g2A(x, y)
        dx, dy = abs(x_next - x), abs(y_next - y)
        table.append((r, x_next, y_next, dx, dy))
        if dx < eps and dy < eps:
            break
        x, y = x_next, y_next
    return table

# --- Seidel ---
def seidel(x0, y0, eps=1e-6, max_iter=200):
    x, y = x0, y0
    table = []
    for r in range(max_iter):
        x_next = g1A(x, y)
        y_next = g2A(x_next, y)   # pakai x terbaru (Seidel)
        dx, dy = abs(x_next - x), abs(y_next - y)
        table.append((r, x_next, y_next, dx, dy))
        if dx < eps and dy < eps:
            break
        x, y = x_next, y_next
    return table

# --- Newton-Raphson ---
def jacobian(x, y):
    return np.array([[2*x + y, x], [3*y**2, 1 + 6*x*y]])

def newton(x0, y0, eps=1e-6, max_iter=50):
    x, y = x0, y0
    table = []
    for r in range(max_iter):
        F = np.array([f1(x, y), f2(x, y)])
        J = jacobian(x, y)
        delta = np.linalg.solve(J, -F)
        x_next, y_next = x + delta[0], y + delta[1]
        dx, dy = abs(x_next - x), abs(y_next - y)
        table.append((r, x_next, y_next, dx, dy))
        if dx < eps and dy < eps:
            break
        x, y = x_next, y_next
    return table

# --- Secant (numerical Jacobian) ---
def jacobian_num(x, y, h=1e-6):
    df1dx = (f1(x+h, y) - f1(x, y)) / h
    df1dy = (f1(x, y+h) - f1(x, y)) / h
    df2dx = (f2(x+h, y) - f2(x, y)) / h
    df2dy = (f2(x, y+h) - f2(x, y)) / h
    return np.array([[df1dx, df1dy], [df2dx, df2dy]])

def secant(x0, y0, eps=1e-6, max_iter=50):
    x, y = x0, y0
    table = []
    for r in range(max_iter):
        F = np.array([f1(x, y), f2(x, y)])
        J = jacobian_num(x, y)
        delta = np.linalg.solve(J, -F)
        x_next, y_next = x + delta[0], y + delta[1]
        dx, dy = abs(x_next - x), abs(y_next - y)
        table.append((r, x_next, y_next, dx, dy))
        if dx < eps and dy < eps:
            break
        x, y = x_next, y_next
    return table

# --- Run semua metode ---
x0, y0 = 1.5, 3.5
eps = 1e-6

for name, fn in [('Jacobi', jacobi), ('Seidel', seidel), ('Newton', newton), ('Secant', secant)]:
    print(f"\\n--- {name} ---")
    tab = fn(x0, y0, eps)
    for r, x, y, dx, dy in tab[:30]:
        print(f"r={r:2d}  x={x: .6f}  y={y: .6f}  dx={dx:.6e}  dy={dy:.6e}")
    if tab:
        r, x, y, dx, dy = tab[-1]
        print(f"finished at r={r}, x={x:.6f}, y={y:.6f}, dx={dx:.2e}, dy={dy:.2e}")
    else:
        print("no iterations (maybe divergen immediately)")
