import matplotlib.pyplot as plt
import numpy as np

# Параметры сетки
GRID_SIZE = 100
CELL_SIZE_MM = 2.5
DPI = 96

# мм в дюймы
mm_to_inch = 1 / 25.4
cell_size_inch = CELL_SIZE_MM * mm_to_inch
fig_width = GRID_SIZE * cell_size_inch
fig_height = GRID_SIZE * cell_size_inch

grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)

def set_pixel(x, y, value=1):
    """Установка пикселя в сетке"""
    if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE:
        grid[y, x] = value

# Алгоритм Брезенхема для отрезка
def draw_line_bresenham(x0, y0, x1, y1, value=1):
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    while True:
        set_pixel(x0, y0, value)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy

# Алгоритм Брезенхема для окружности
def draw_circle_bresenham(xc, yc, r, value=1):
    x = 0
    y = r
    d = 3 - 2 * r

    def plot_points(xc, yc, x, y):
        points = [
            (xc + x, yc + y),
            (xc - x, yc + y),
            (xc + x, yc - y),
            (xc - x, yc - y),
            (xc + y, yc + x),
            (xc - y, yc + x),
            (xc + y, yc - x),
            (xc - y, yc - x),
        ]
        for px, py in points:
            set_pixel(px, py, value)

    while y >= x:
        plot_points(xc, yc, x, y)
        x += 1
        if d > 0:
            y -= 1
            d = d + 4 * (x - y) + 10
        else:
            d = d + 4 * x + 6

# Очистка сетки и рисование
grid.fill(0)

draw_line_bresenham(10, 20, 80, 60, value=1)
draw_circle_bresenham(50, 50, 30, value=2)

# Визуализация
fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=DPI)
cmap = plt.cm.colors.ListedColormap(['white', 'red', 'blue'])
bounds = [-0.5, 0.5, 1.5, 2.5]
norm = plt.cm.colors.BoundaryNorm(bounds, cmap.N)

ax.imshow(grid, cmap=cmap, norm=norm, origin='lower')

ax.set_xticks(np.arange(-0.5, GRID_SIZE, 1), minor=True)
ax.set_yticks(np.arange(-0.5, GRID_SIZE, 1), minor=True)
ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.3)
ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

plt.title("Растеризация отрезка (красный) и окружности (синяя)\n"
          f"Ячейка ≈ {CELL_SIZE_MM} мм при DPI={DPI}")
plt.tight_layout()
plt.show()