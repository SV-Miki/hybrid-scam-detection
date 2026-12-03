"""Общий стиль графиков проекта."""

# Цвета помогают сопоставлять классы на разных графиках.
COLORS = {"Non-scam": "#256b9c", "Scam": "#b84a2d"}

# Общие параметры читаемости графиков EDA и разбиения.
PLOT_STYLE = {
    # Шрифты и заголовки.
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    # Положение и оформление осей.
    "axes.labelcolor": "#243447",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    # Сетка, легенда и фон.
    "grid.color": "#dbe3ec",
    "grid.linewidth": 0.65,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "text.color": "#182638",
}
