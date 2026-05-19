from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ============================================================
# 1. НАСТРОЙКИ ПУТЕЙ
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

# Если файл лежит в проекте "Графики", то корневая папка задания находится на уровень выше.
# Если файл запустили прямо из корневой папки, то код тоже сработает.
if (SCRIPT_DIR / "data").exists():
    ROOT_DIR = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "data").exists():
    ROOT_DIR = SCRIPT_DIR.parent
else:
    ROOT_DIR = SCRIPT_DIR

DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILE = DATA_DIR / "data.xlsx"
RESULTS_FILE = OUTPUT_DIR / "results.xlsx"

if not DATA_FILE.exists():
    excel_files = list(DATA_DIR.glob("*.xlsx"))
    if not excel_files:
        raise FileNotFoundError(f"В папке {DATA_DIR} не найден Excel-файл с данными.")
    DATA_FILE = excel_files[0]

if not RESULTS_FILE.exists():
    raise FileNotFoundError(
        f"Файл {RESULTS_FILE} не найден. Сначала запустите программу с расчётами."
    )

# ============================================================
# 2. ОПИСАНИЕ СТОЛБЦОВ
# ============================================================

GENRE_ATTR_COLS = {
    "Шутеры": "attr_shooter",
    "MOBA-игры": "attr_moba",
    "Battle Royale": "attr_battle_royale",
    "RPG": "attr_rpg",
    "Стратегии": "attr_strategy",
    "Симуляторы /\nпесочницы": "attr_simulator",
}

RANK_COLS = {
    "Шутеры": "rank_shooter",
    "MOBA-игры": "rank_moba",
    "Battle Royale": "rank_battle_royale",
    "RPG": "rank_rpg",
    "Стратегии": "rank_strategy",
    "Симуляторы /\nпесочницы": "rank_simulator",
}

EXPERT_COLS = {
    "Частота игры": "play_frequency",
    "Опыт игрока": "player_experience",
    "Знание жанров": "genre_knowledge",
    "Важность\nсоревнования": "competition_importance",
    "Важность\nкомандности": "teamwork_importance",
    "Важность\nонлайна": "online_importance",
}

# ============================================================
# 3. ОБЩИЕ ФУНКЦИИ
# ============================================================

def load_data():
    """Загрузка исходных данных и результатов расчётов."""
    data = pd.read_excel(DATA_FILE, sheet_name="Data")
    results = pd.ExcelFile(RESULTS_FILE)
    return data, results


def save_plot(filename):
    """Сохранение графика в папку output."""
    path = OUTPUT_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def add_values_above_bars(bars, digits=2):
    """Подписи значений над столбцами."""
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.{digits}f}",
            ha="center",
            va="bottom",
            fontsize=9
        )


def make_bar_chart(labels, values, title, xlabel, ylabel, filename, ylim=None, rotate=False):
    """Обычная столбчатая диаграмма."""
    plt.figure(figsize=(10, 6))
    bars = plt.bar(labels, values)

    plt.title(title, fontsize=14)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    if ylim is not None:
        plt.ylim(ylim)

    if rotate:
        plt.xticks(rotation=30, ha="right")

    add_values_above_bars(bars)
    plt.grid(axis="y", alpha=0.3)

    save_plot(filename)


def make_heatmap(matrix, row_labels, col_labels, title, filename):
    """Тепловая карта для корреляций и факторных нагрузок."""
    plt.figure(figsize=(10, 7))
    plt.imshow(matrix, aspect="auto")

    plt.title(title, fontsize=14)
    plt.xticks(range(len(col_labels)), col_labels, rotation=30, ha="right")
    plt.yticks(range(len(row_labels)), row_labels)

    plt.colorbar(label="Значение")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            plt.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=9)

    save_plot(filename)


# ============================================================
# 4. ГРАФИКИ
# ============================================================

def plot_group_distribution(data):
    """Распределение респондентов по учебным группам."""
    group_counts = data["group"].value_counts().sort_index()

    plt.figure(figsize=(8, 6))
    bars = plt.bar(group_counts.index.astype(str), group_counts.values)

    plt.title("Распределение респондентов по учебным группам", fontsize=14)
    plt.xlabel("Учебная группа")
    plt.ylabel("Количество респондентов")
    add_values_above_bars(bars, digits=0)
    plt.grid(axis="y", alpha=0.3)

    save_plot("01_group_distribution.png")


def plot_genre_means(data):
    """Средняя привлекательность жанров."""
    labels = list(GENRE_ATTR_COLS.keys())
    values = [data[col].mean() for col in GENRE_ATTR_COLS.values()]

    make_bar_chart(
        labels=labels,
        values=values,
        title="Средняя привлекательность жанров компьютерных игр",
        xlabel="Жанр",
        ylabel="Средняя оценка привлекательности",
        filename="02_genre_mean_scores.png",
        ylim=(0, 5.5),
        rotate=True
    )


def plot_genre_rating_distribution(data):
    """Распределение оценок привлекательности жанров."""
    labels = list(GENRE_ATTR_COLS.keys())
    rating_values = [1, 2, 3, 4, 5]

    x = np.arange(len(labels))
    width = 0.15

    plt.figure(figsize=(12, 7))

    for i, rating in enumerate(rating_values):
        counts = []
        for col in GENRE_ATTR_COLS.values():
            counts.append((data[col] == rating).sum())

        plt.bar(x + (i - 2) * width, counts, width, label=f"Оценка {rating}")

    plt.title("Распределение оценок привлекательности жанров", fontsize=14)
    plt.xlabel("Жанр")
    plt.ylabel("Количество ответов")
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.legend(title="Оценка")
    plt.grid(axis="y", alpha=0.3)

    save_plot("03_genre_rating_distribution.png")


def plot_expert_characteristics(data):
    """Средние значения характеристик экспертов."""
    labels = list(EXPERT_COLS.keys())
    values = [data[col].mean() for col in EXPERT_COLS.values()]

    make_bar_chart(
        labels=labels,
        values=values,
        title="Средние значения характеристик экспертов",
        xlabel="Характеристика эксперта",
        ylabel="Среднее значение",
        filename="04_expert_characteristics.png",
        ylim=(0, 5.5),
        rotate=True
    )


def plot_mean_ranks(results):
    """Средние ранги жанров."""
    ranks = pd.read_excel(results, sheet_name="mean_ranks_all")

    plt.figure(figsize=(10, 6))
    bars = plt.bar(ranks["genre"], ranks["mean_rank"])

    plt.title("Средние ранги жанров по результатам ранжирования", fontsize=14)
    plt.xlabel("Жанр")
    plt.ylabel("Средний ранг")
    plt.xticks(rotation=30, ha="right")
    plt.gca().invert_yaxis()
    add_values_above_bars(bars)
    plt.grid(axis="y", alpha=0.3)

    plt.text(
        0.5,
        0.95,
        "Меньший средний ранг означает более высокую привлекательность",
        transform=plt.gca().transAxes,
        ha="center",
        va="top",
        fontsize=10
    )

    save_plot("05_mean_ranks.png")


def plot_correlation_genres(data):
    """Корреляционная матрица привлекательности жанров."""
    labels = list(GENRE_ATTR_COLS.keys())
    corr = data[list(GENRE_ATTR_COLS.values())].corr().to_numpy()

    make_heatmap(
        matrix=corr,
        row_labels=labels,
        col_labels=labels,
        title="Корреляционная матрица оценок жанров",
        filename="06_genre_correlation_matrix.png"
    )


def plot_correlation_experts(data):
    """Корреляционная матрица характеристик экспертов."""
    labels = list(EXPERT_COLS.keys())
    corr = data[list(EXPERT_COLS.values())].corr().to_numpy()

    make_heatmap(
        matrix=corr,
        row_labels=labels,
        col_labels=labels,
        title="Корреляционная матрица характеристик экспертов",
        filename="07_expert_correlation_matrix.png"
    )


def plot_factor_loadings_genres(results):
    """Факторные нагрузки для жанров."""
    loadings = pd.read_excel(results, sheet_name="fa_genres_load")

    variables = loadings["variable"].tolist()
    factor_cols = [col for col in loadings.columns if col.startswith("Фактор")]
    matrix = loadings[factor_cols].to_numpy()

    make_heatmap(
        matrix=matrix,
        row_labels=variables,
        col_labels=factor_cols,
        title="Факторные нагрузки для жанров компьютерных игр",
        filename="08_factor_loadings_genres.png"
    )


def plot_factor_loadings_experts(results):
    """Факторные нагрузки для характеристик экспертов."""
    loadings = pd.read_excel(results, sheet_name="fa_experts_load")

    variables = loadings["variable"].tolist()
    factor_cols = [col for col in loadings.columns if col.startswith("Фактор")]
    matrix = loadings[factor_cols].to_numpy()

    make_heatmap(
        matrix=matrix,
        row_labels=variables,
        col_labels=factor_cols,
        title="Факторные нагрузки для характеристик экспертов",
        filename="09_factor_loadings_experts.png"
    )


def plot_explained_variance_genres(results):
    """Объяснённая дисперсия факторов для жанров."""
    eigen = pd.read_excel(results, sheet_name="fa_genres_eigen")

    make_bar_chart(
        labels=eigen["factor"],
        values=eigen["explained_variance_%"],
        title="Объяснённая дисперсия факторов для жанров",
        xlabel="Фактор",
        ylabel="Доля объяснённой дисперсии, %",
        filename="10_explained_variance_genres.png",
        rotate=False
    )


def plot_explained_variance_experts(results):
    """Объяснённая дисперсия факторов для характеристик экспертов."""
    eigen = pd.read_excel(results, sheet_name="fa_experts_eigen")

    make_bar_chart(
        labels=eigen["factor"],
        values=eigen["explained_variance_%"],
        title="Объяснённая дисперсия факторов для характеристик экспертов",
        xlabel="Фактор",
        ylabel="Доля объяснённой дисперсии, %",
        filename="11_explained_variance_experts.png",
        rotate=False
    )


def plot_attention_check(results):
    """График проверки внимательности."""
    attention = pd.read_excel(results, sheet_name="attention_check")

    counts = attention["attention_status"].value_counts()

    plt.figure(figsize=(8, 6))
    bars = plt.bar(counts.index, counts.values)

    plt.title("Результаты проверки внимательности экспертов", fontsize=14)
    plt.xlabel("Статус")
    plt.ylabel("Количество экспертов")
    plt.xticks(rotation=20, ha="right")
    add_values_above_bars(bars, digits=0)
    plt.grid(axis="y", alpha=0.3)

    save_plot("12_attention_check.png")


def plot_regression_game_interest(results):
    """Фактические и предсказанные значения для первой регрессии."""
    pred = pd.read_excel(results, sheet_name="reg_game_predict")

    plt.figure(figsize=(8, 6))
    plt.scatter(pred["actual"], pred["predicted"])

    min_value = min(pred["actual"].min(), pred["predicted"].min())
    max_value = max(pred["actual"].max(), pred["predicted"].max())
    plt.plot([min_value, max_value], [min_value, max_value], linestyle="--")

    plt.title("Регрессия: интерес к играм в свободное время", fontsize=14)
    plt.xlabel("Фактическое значение")
    plt.ylabel("Предсказанное значение")
    plt.grid(alpha=0.3)

    save_plot("13_regression_game_interest.png")


def plot_regression_competitive_interest(results):
    """Фактические и предсказанные значения для второй регрессии."""
    pred = pd.read_excel(results, sheet_name="reg_comp_predict")

    plt.figure(figsize=(8, 6))
    plt.scatter(pred["actual"], pred["predicted"])

    min_value = min(pred["actual"].min(), pred["predicted"].min())
    max_value = max(pred["actual"].max(), pred["predicted"].max())
    plt.plot([min_value, max_value], [min_value, max_value], linestyle="--")

    plt.title("Регрессия: интерес к соревновательным онлайн-играм", fontsize=14)
    plt.xlabel("Фактическое значение")
    plt.ylabel("Предсказанное значение")
    plt.grid(alpha=0.3)

    save_plot("14_regression_competitive_interest.png")


def plot_friedman_comparison(results):
    """Сравнение конкордации до и после удаления потенциально невнимательных экспертов."""
    friedman_all = pd.read_excel(results, sheet_name="friedman_all")
    friedman_filtered = pd.read_excel(results, sheet_name="friedman_filtered")

    w_all = float(friedman_all.loc[
        friedman_all["metric"] == "Коэффициент конкордации Кендалла W",
        "value"
    ].iloc[0])

    w_filtered = float(friedman_filtered.loc[
        friedman_filtered["metric"] == "Коэффициент конкордации Кендалла W",
        "value"
    ].iloc[0])

    labels = ["Все эксперты", "Без потенциально\nневнимательных"]
    values = [w_all, w_filtered]

    make_bar_chart(
        labels=labels,
        values=values,
        title="Сравнение коэффициента конкордации Кендалла W",
        xlabel="Выборка",
        ylabel="Коэффициент W",
        filename="15_kendall_w_comparison.png",
        ylim=(0, 1),
        rotate=False
    )


# ============================================================
# 5. ОСНОВНАЯ ПРОГРАММА
# ============================================================

def main():
    data, results = load_data()

    plot_group_distribution(data)
    plot_genre_means(data)
    plot_genre_rating_distribution(data)
    plot_expert_characteristics(data)
    plot_mean_ranks(results)
    plot_correlation_genres(data)
    plot_correlation_experts(data)
    plot_factor_loadings_genres(results)
    plot_factor_loadings_experts(results)
    plot_explained_variance_genres(results)
    plot_explained_variance_experts(results)
    plot_attention_check(results)
    plot_regression_game_interest(results)
    plot_regression_competitive_interest(results)
    plot_friedman_comparison(results)

    print("Графики успешно построены.")
    print(f"Исходный файл: {DATA_FILE}")
    print(f"Файл расчётов: {RESULTS_FILE}")
    print(f"Графики сохранены в папку: {OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except PermissionError:
        print("Ошибка: один из файлов открыт и заблокирован.")
        print("Закройте Excel-файл или открытый PNG-файл и запустите программу ещё раз.")
    except Exception as error:
        print("Произошла ошибка при построении графиков:")
        print(error)