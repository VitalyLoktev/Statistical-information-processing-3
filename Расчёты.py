from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import friedmanchisquare

from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

warnings.filterwarnings("ignore")

# ============================================================
# 1. НАСТРОЙКИ ПУТЕЙ
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

if (SCRIPT_DIR / "data").exists():
    ROOT_DIR = SCRIPT_DIR
elif (SCRIPT_DIR.parent / "data").exists():
    ROOT_DIR = SCRIPT_DIR.parent
else:
    ROOT_DIR = SCRIPT_DIR

DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "results.xlsx"

DATA_FILE = DATA_DIR / "data.xlsx"
if not DATA_FILE.exists():
    excel_files = list(DATA_DIR.glob("*.xlsx"))
    if not excel_files:
        raise FileNotFoundError(f"В папке {DATA_DIR} не найден Excel-файл с данными.")
    DATA_FILE = excel_files[0]

# ============================================================
# 2. ОПИСАНИЕ ПЕРЕМЕННЫХ
# ============================================================

GENRE_ATTR_COLS = {
    "Шутеры": "attr_shooter",
    "MOBA-игры": "attr_moba",
    "Battle Royale": "attr_battle_royale",
    "RPG": "attr_rpg",
    "Стратегии": "attr_strategy",
    "Симуляторы / песочницы": "attr_simulator",
}

RANK_COLS = {
    "Шутеры": "rank_shooter",
    "MOBA-игры": "rank_moba",
    "Battle Royale": "rank_battle_royale",
    "RPG": "rank_rpg",
    "Стратегии": "rank_strategy",
    "Симуляторы / песочницы": "rank_simulator",
}

EXPERT_COLS = {
    "Частота игры": "play_frequency",
    "Опыт игрока": "player_experience",
    "Знание жанров": "genre_knowledge",
    "Важность соревнования": "competition_importance",
    "Важность командности": "teamwork_importance",
    "Важность онлайна": "online_importance",
}

TARGET_COLS = {
    "Интерес к играм в свободное время": "game_interest",
    "Интерес к соревновательным онлайн-играм": "competitive_online_interest",
}

VAR_LABELS = {
    "group": "Учебная группа",
    **{v: k for k, v in GENRE_ATTR_COLS.items()},
    **{v: k for k, v in RANK_COLS.items()},
    **{v: k for k, v in EXPERT_COLS.items()},
    **{v: k for k, v in TARGET_COLS.items()},
}

REQUIRED_COLUMNS = [
    "timestamp",
    "group",
    *EXPERT_COLS.values(),
    *GENRE_ATTR_COLS.values(),
    *RANK_COLS.values(),
    *TARGET_COLS.values(),
]

# ============================================================
# 3. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def load_data():
    """Загрузка листа Data из Excel-файла."""
    xls = pd.ExcelFile(DATA_FILE)
    sheet_name = "Data" if "Data" in xls.sheet_names else xls.sheet_names[0]
    return pd.read_excel(DATA_FILE, sheet_name=sheet_name)


def check_required_columns(df):
    """Проверка наличия всех нужных столбцов."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError("В таблице не найдены обязательные столбцы: " + ", ".join(missing))


def standardize(data):
    """Стандартизация данных."""
    x = data.astype(float).to_numpy()
    means = x.mean(axis=0)
    stds = x.std(axis=0, ddof=1)
    stds = np.where(stds == 0, 1, stds)
    return (x - means) / stds


def varimax(loadings, gamma=1.0, q=100, tol=1e-6):
    """Varimax-вращение факторных нагрузок."""
    p, k = loadings.shape
    rotation = np.eye(k)
    previous_sum = 0

    for _ in range(q):
        rotated = loadings @ rotation
        u, s, vh = np.linalg.svd(
            loadings.T @ (
                rotated ** 3 - (gamma / p) * rotated @ np.diag(np.diag(rotated.T @ rotated))
            )
        )
        rotation = u @ vh
        current_sum = s.sum()

        if previous_sum != 0 and current_sum / previous_sum < 1 + tol:
            break

        previous_sum = current_sum

    return loadings @ rotation


def kmo_and_bartlett(data):
    """Расчёт общего KMO и критерия Бартлетта."""
    x = standardize(data)
    n, p = x.shape

    corr = np.corrcoef(x, rowvar=False)
    corr = np.nan_to_num(corr)

    det_corr = max(float(np.linalg.det(corr)), 1e-12)

    chi2_value = -(n - 1 - (2 * p + 5) / 6) * np.log(det_corr)
    df_value = p * (p - 1) // 2
    p_value = stats.chi2.sf(chi2_value, df_value)

    inv_corr = np.linalg.pinv(corr)
    partial_corr = -inv_corr / np.sqrt(np.outer(np.diag(inv_corr), np.diag(inv_corr)))
    np.fill_diagonal(partial_corr, 0)

    corr_squared = corr ** 2
    np.fill_diagonal(corr_squared, 0)

    partial_squared = partial_corr ** 2

    kmo_total = corr_squared.sum() / (corr_squared.sum() + partial_squared.sum())

    return kmo_total, chi2_value, df_value, p_value


def pca_factor_analysis(data, labels, max_factors=3):
    """
    Факторный анализ на основе метода главных компонент:
    1. Корреляционная матрица.
    2. Выбор факторов по критерию Кайзера eigenvalue > 1.
    3. Varimax-вращение.
    """
    x = standardize(data)
    n, p = x.shape

    corr = np.corrcoef(x, rowvar=False)

    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    n_factors = int(np.sum(eigenvalues > 1.0))
    n_factors = max(1, min(n_factors, max_factors, p))

    loadings = eigenvectors[:, :n_factors] * np.sqrt(eigenvalues[:n_factors])
    rotated_loadings = varimax(loadings) if n_factors > 1 else loadings

    communalities = (rotated_loadings ** 2).sum(axis=1)

    eigen_df = pd.DataFrame({
        "factor": [f"Фактор {i + 1}" for i in range(p)],
        "eigenvalue": eigenvalues,
        "explained_variance_%": eigenvalues / p * 100,
        "cumulative_%": np.cumsum(eigenvalues / p * 100),
        "selected": ["да" if i < n_factors else "нет" for i in range(p)],
    })

    loadings_df = pd.DataFrame(
        rotated_loadings,
        index=labels,
        columns=[f"Фактор {i + 1}" for i in range(n_factors)]
    )

    loadings_df["communality"] = communalities
    loadings_df = loadings_df.reset_index().rename(columns={"index": "variable"})

    kmo_total, bartlett_chi2, bartlett_df, bartlett_p = kmo_and_bartlett(data)

    quality_df = pd.DataFrame({
        "metric": [
            "Количество наблюдений",
            "Количество признаков",
            "Выбрано факторов",
            "KMO общий",
            "Критерий Бартлетта: chi-square",
            "Критерий Бартлетта: df",
            "Критерий Бартлетта: p-value",
            "Суммарная объяснённая дисперсия выбранных факторов, %",
        ],
        "value": [
            n,
            p,
            n_factors,
            kmo_total,
            bartlett_chi2,
            bartlett_df,
            bartlett_p,
            eigen_df.loc[eigen_df["selected"] == "да", "explained_variance_%"].sum(),
        ],
    })

    return quality_df, eigen_df, loadings_df


def descriptive_stats(df, columns_dict):
    """Описательная статистика по переменным."""
    rows = []

    for label, col in columns_dict.items():
        s = df[col].astype(float)

        rows.append({
            "variable": label,
            "column": col,
            "n": s.count(),
            "mean": s.mean(),
            "median": s.median(),
            "std": s.std(ddof=1),
            "variance": s.var(ddof=1),
            "min": s.min(),
            "max": s.max(),
        })

    return pd.DataFrame(rows)


def calculate_friedman_and_w(df, rank_columns):
    """Критерий Фридмана и коэффициент конкордации Кендалла W."""
    rank_data = df[list(rank_columns.values())].astype(float)

    n_experts = rank_data.shape[0]
    n_objects = rank_data.shape[1]

    friedman_stat, p_value = friedmanchisquare(
        *[rank_data[col] for col in rank_data.columns]
    )

    kendall_w = friedman_stat / (n_experts * (n_objects - 1))

    if kendall_w < 0.1:
        interpretation = "очень слабая согласованность"
    elif kendall_w < 0.3:
        interpretation = "слабая согласованность"
    elif kendall_w < 0.5:
        interpretation = "умеренная согласованность"
    elif kendall_w < 0.7:
        interpretation = "заметная согласованность"
    else:
        interpretation = "высокая согласованность"

    result_df = pd.DataFrame({
        "metric": [
            "Количество экспертов",
            "Количество объектов",
            "Статистика Фридмана",
            "p-value Фридмана",
            "Коэффициент конкордации Кендалла W",
            "Интерпретация W",
            "Есть статистически значимые различия между жанрами на уровне 0.05",
        ],
        "value": [
            n_experts,
            n_objects,
            friedman_stat,
            p_value,
            kendall_w,
            interpretation,
            "да" if p_value < 0.05 else "нет",
        ],
    })

    mean_ranks = []

    for genre, col in rank_columns.items():
        mean_ranks.append({
            "genre": genre,
            "mean_rank": rank_data[col].mean(),
            "rank_sum": rank_data[col].sum(),
        })

    mean_ranks_df = pd.DataFrame(mean_ranks)
    mean_ranks_df = mean_ranks_df.sort_values("mean_rank").reset_index(drop=True)
    mean_ranks_df.insert(0, "preference_place", range(1, len(mean_ranks_df) + 1))
    mean_ranks_df["note"] = "меньший средний ранг означает более высокую привлекательность"

    return result_df, mean_ranks_df


def ols_regression(df, target, predictors):
    """Множественная линейная регрессия."""
    data = df[[target] + predictors].dropna().astype(float)

    y = data[target].to_numpy()
    x = data[predictors].to_numpy()
    x = np.column_stack([np.ones(len(x)), x])

    variable_names = ["Константа"] + predictors

    n, k = x.shape

    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ x.T @ y

    y_pred = x @ beta
    residuals = y - y_pred

    sse = float(np.sum(residuals ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    ssr = sst - sse

    r_squared = 1 - sse / sst if sst != 0 else np.nan
    adj_r_squared = 1 - (1 - r_squared) * (n - 1) / (n - k) if n > k and sst != 0 else np.nan

    mse = sse / (n - k) if n > k else np.nan

    cov_beta = mse * xtx_inv
    std_errors = np.sqrt(np.diag(cov_beta))

    t_values = beta / std_errors
    p_values = 2 * stats.t.sf(np.abs(t_values), df=n - k)

    f_stat = (ssr / (k - 1)) / (sse / (n - k)) if k > 1 and n > k and sse != 0 else np.nan
    f_p_value = stats.f.sf(f_stat, k - 1, n - k) if not np.isnan(f_stat) else np.nan

    coef_df = pd.DataFrame({
        "variable": variable_names,
        "variable_label": ["Константа"] + [VAR_LABELS.get(v, v) for v in predictors],
        "coefficient": beta,
        "std_error": std_errors,
        "t_value": t_values,
        "p_value": p_values,
        "significant_0_05": ["да" if p < 0.05 else "нет" for p in p_values],
    })

    metrics_df = pd.DataFrame({
        "metric": [
            "Зависимая переменная",
            "Количество наблюдений",
            "Количество параметров с константой",
            "R_squared",
            "Adjusted_R_squared",
            "F_statistic",
            "F_p_value",
            "SSE",
        ],
        "value": [
            VAR_LABELS.get(target, target),
            n,
            k,
            r_squared,
            adj_r_squared,
            f_stat,
            f_p_value,
            sse,
        ],
    })

    predict_df = pd.DataFrame({
        "respondent_id": data.index + 1,
        "actual": y,
        "predicted": y_pred,
        "residual": residuals,
    })

    return coef_df, metrics_df, predict_df


def build_validation_table(df):
    """Краткая проверка качества данных."""
    checks = []

    total_missing = int(df.isna().sum().sum())

    checks.append({
        "check": "Количество респондентов",
        "status": "OK" if len(df) >= 30 else "ERROR",
        "details": f"n = {len(df)}",
    })

    checks.append({
        "check": "Пропуски в данных",
        "status": "OK" if total_missing == 0 else "WARNING",
        "details": f"Всего пропусков: {total_missing}",
    })

    likert_cols = (
        list(EXPERT_COLS.values())
        + list(GENRE_ATTR_COLS.values())
        + list(TARGET_COLS.values())
    )

    out_of_range = 0
    for col in likert_cols:
        out_of_range += int((~df[col].between(1, 5)).sum())

    checks.append({
        "check": "Шкальные вопросы 1-5",
        "status": "OK" if out_of_range == 0 else "ERROR",
        "details": f"Значений вне диапазона 1-5: {out_of_range}",
    })

    rank_cols = list(RANK_COLS.values())
    rank_data = df[rank_cols]

    ranks_out_of_range = int((~rank_data.apply(lambda col: col.between(1, 6))).sum().sum())

    unique_ranks = rank_data.apply(
        lambda row: sorted(row.tolist()) == [1, 2, 3, 4, 5, 6],
        axis=1
    )

    checks.append({
        "check": "Ранги 1-6",
        "status": "OK" if ranks_out_of_range == 0 else "ERROR",
        "details": f"Значений вне диапазона 1-6: {ranks_out_of_range}",
    })

    checks.append({
        "check": "Уникальность рангов у каждого респондента",
        "status": "OK" if unique_ranks.all() else "ERROR",
        "details": f"Некорректных строк: {int((~unique_ranks).sum())}",
    })

    duplicate_count = int(df.duplicated().sum())

    checks.append({
        "check": "Дубликаты строк",
        "status": "OK" if duplicate_count == 0 else "WARNING",
        "details": f"Найдено дубликатов: {duplicate_count}",
    })

    return pd.DataFrame(checks)


def build_attention_table(df):
    """
    Проверка внимательности.
    Сравниваются похожие вопросы:
    play_frequency и game_interest.
    Разница 3 и более считается подозрительной.
    """
    attention = pd.DataFrame({
        "respondent_id": range(1, len(df) + 1),
        "play_frequency": df["play_frequency"],
        "game_interest": df["game_interest"],
    })

    attention["absolute_difference"] = (
        attention["play_frequency"] - attention["game_interest"]
    ).abs()

    attention["attention_status"] = np.where(
        attention["absolute_difference"] >= 3,
        "потенциально невнимательный эксперт",
        "норма",
    )

    return attention


def build_summary_table(
    df,
    bad_expert_ids,
    fa_genres_quality,
    fa_experts_quality,
    friedman_all,
    friedman_filtered,
    reg_game_metrics,
    reg_comp_metrics
):
    """Краткая сводка основных результатов."""
    def get_value(table, metric):
        return table.loc[table["metric"] == metric, "value"].iloc[0]

    summary = pd.DataFrame({
        "metric": [
            "Количество респондентов",
            "Группы в выборке",
            "Количество потенциально невнимательных экспертов",
            "ID потенциально невнимательных экспертов",

            "Факторный анализ жанров: выбрано факторов",
            "Факторный анализ жанров: KMO",
            "Факторный анализ жанров: p-value Бартлетта",
            "Факторный анализ жанров: суммарная объяснённая дисперсия, %",

            "Факторный анализ характеристик экспертов: выбрано факторов",
            "Факторный анализ характеристик экспертов: KMO",
            "Факторный анализ характеристик экспертов: p-value Бартлетта",
            "Факторный анализ характеристик экспертов: суммарная объяснённая дисперсия, %",

            "Фридман по всем экспертам: p-value",
            "Конкордация по всем экспертам: W",

            "Фридман без потенциально невнимательных: p-value",
            "Конкордация без потенциально невнимательных: W",

            "Регрессия интереса к играм: R_squared",
            "Регрессия интереса к играм: F_p_value",

            "Регрессия интереса к соревновательным онлайн-играм: R_squared",
            "Регрессия интереса к соревновательным онлайн-играм: F_p_value",
        ],
        "value": [
            len(df),
            ", ".join(map(str, sorted(df["group"].unique()))),
            len(bad_expert_ids),
            ", ".join(map(str, bad_expert_ids)) if bad_expert_ids else "нет",

            get_value(fa_genres_quality, "Выбрано факторов"),
            get_value(fa_genres_quality, "KMO общий"),
            get_value(fa_genres_quality, "Критерий Бартлетта: p-value"),
            get_value(fa_genres_quality, "Суммарная объяснённая дисперсия выбранных факторов, %"),

            get_value(fa_experts_quality, "Выбрано факторов"),
            get_value(fa_experts_quality, "KMO общий"),
            get_value(fa_experts_quality, "Критерий Бартлетта: p-value"),
            get_value(fa_experts_quality, "Суммарная объяснённая дисперсия выбранных факторов, %"),

            get_value(friedman_all, "p-value Фридмана"),
            get_value(friedman_all, "Коэффициент конкордации Кендалла W"),

            get_value(friedman_filtered, "p-value Фридмана"),
            get_value(friedman_filtered, "Коэффициент конкордации Кендалла W"),

            get_value(reg_game_metrics, "R_squared"),
            get_value(reg_game_metrics, "F_p_value"),

            get_value(reg_comp_metrics, "R_squared"),
            get_value(reg_comp_metrics, "F_p_value"),
        ],
    })

    return summary


def format_excel_file(filename):
    """Оформление итогового Excel-файла."""
    from openpyxl import load_workbook

    wb = load_workbook(filename)

    header_fill = PatternFill("solid", fgColor="7030A0")
    header_font = Font(color="FFFFFF", bold=True)

    thin_border = Border(
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
        top=Side(style="thin", color="D9D9D9"),
        bottom=Side(style="thin", color="D9D9D9"),
    )

    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions

        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = thin_border

        for row in ws.iter_rows():
            for cell in row:
                cell.border = thin_border
                cell.alignment = Alignment(vertical="top", wrap_text=True)

        for col in ws.columns:
            max_length = 0
            col_letter = col[0].column_letter

            for cell in col:
                value = "" if cell.value is None else str(cell.value)
                max_length = max(max_length, len(value))

            ws.column_dimensions[col_letter].width = min(max(max_length + 2, 12), 45)

    wb.save(filename)

# ============================================================
# 4. ОСНОВНАЯ ПРОГРАММА
# ============================================================

def main():
    df = load_data()
    check_required_columns(df)

    validation_df = build_validation_table(df)
    attention_df = build_attention_table(df)

    bad_expert_ids = attention_df.loc[
        attention_df["attention_status"] == "потенциально невнимательный эксперт",
        "respondent_id"
    ].tolist()

    df_filtered = df[~attention_df["respondent_id"].isin(bad_expert_ids)].copy()

    # --------------------------------------------------------
    # Описательная статистика
    # --------------------------------------------------------

    group_counts_df = df["group"].value_counts().sort_index().reset_index()
    group_counts_df.columns = ["group", "count"]
    group_counts_df["percent"] = group_counts_df["count"] / len(df) * 100

    genre_stats_df = descriptive_stats(df, GENRE_ATTR_COLS)
    expert_stats_df = descriptive_stats(df, EXPERT_COLS)
    target_stats_df = descriptive_stats(df, TARGET_COLS)

    # --------------------------------------------------------
    # Корреляции
    # --------------------------------------------------------

    corr_genres_df = df[list(GENRE_ATTR_COLS.values())].corr().rename(
        index=VAR_LABELS,
        columns=VAR_LABELS
    ).reset_index().rename(columns={"index": "variable"})

    corr_experts_df = df[list(EXPERT_COLS.values())].corr().rename(
        index=VAR_LABELS,
        columns=VAR_LABELS
    ).reset_index().rename(columns={"index": "variable"})

    # --------------------------------------------------------
    # Факторный анализ жанров
    # --------------------------------------------------------

    fa_genres_quality_df, fa_genres_eigen_df, fa_genres_loadings_df = pca_factor_analysis(
        df[list(GENRE_ATTR_COLS.values())],
        list(GENRE_ATTR_COLS.keys())
    )

    # --------------------------------------------------------
    # Факторный анализ характеристик экспертов
    # --------------------------------------------------------

    fa_experts_quality_df, fa_experts_eigen_df, fa_experts_loadings_df = pca_factor_analysis(
        df[list(EXPERT_COLS.values())],
        list(EXPERT_COLS.keys())
    )

    # --------------------------------------------------------
    # Фридман и конкордация
    # --------------------------------------------------------

    friedman_all_df, mean_ranks_all_df = calculate_friedman_and_w(df, RANK_COLS)
    friedman_filtered_df, mean_ranks_filtered_df = calculate_friedman_and_w(df_filtered, RANK_COLS)

    # --------------------------------------------------------
    # Регрессионный анализ
    # --------------------------------------------------------

    reg_game_coef_df, reg_game_metrics_df, reg_game_predict_df = ols_regression(
        df,
        target="game_interest",
        predictors=["play_frequency", "player_experience", "genre_knowledge"]
    )

    reg_comp_coef_df, reg_comp_metrics_df, reg_comp_predict_df = ols_regression(
        df,
        target="competitive_online_interest",
        predictors=[
            "competition_importance",
            "teamwork_importance",
            "online_importance",
            "player_experience",
        ]
    )

    # --------------------------------------------------------
    # Краткая сводка
    # --------------------------------------------------------

    summary_df = build_summary_table(
        df=df,
        bad_expert_ids=bad_expert_ids,
        fa_genres_quality=fa_genres_quality_df,
        fa_experts_quality=fa_experts_quality_df,
        friedman_all=friedman_all_df,
        friedman_filtered=friedman_filtered_df,
        reg_game_metrics=reg_game_metrics_df,
        reg_comp_metrics=reg_comp_metrics_df
    )

    # --------------------------------------------------------
    # Сохранение результатов
    # --------------------------------------------------------

    sheets = {
        "summary": summary_df,
        "validation": validation_df,

        "group_counts": group_counts_df,
        "genre_stats": genre_stats_df,
        "expert_stats": expert_stats_df,
        "target_stats": target_stats_df,

        "corr_genres": corr_genres_df,
        "corr_experts": corr_experts_df,

        "fa_genres_quality": fa_genres_quality_df,
        "fa_genres_eigen": fa_genres_eigen_df,
        "fa_genres_load": fa_genres_loadings_df,

        "fa_experts_quality": fa_experts_quality_df,
        "fa_experts_eigen": fa_experts_eigen_df,
        "fa_experts_load": fa_experts_loadings_df,

        "friedman_all": friedman_all_df,
        "mean_ranks_all": mean_ranks_all_df,

        "attention_check": attention_df,

        "friedman_filtered": friedman_filtered_df,
        "mean_ranks_filtered": mean_ranks_filtered_df,

        "reg_game_coef": reg_game_coef_df,
        "reg_game_metrics": reg_game_metrics_df,
        "reg_game_predict": reg_game_predict_df,

        "reg_comp_coef": reg_comp_coef_df,
        "reg_comp_metrics": reg_comp_metrics_df,
        "reg_comp_predict": reg_comp_predict_df,
    }

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl", mode="w") as writer:
        for sheet_name, table in sheets.items():
            table.to_excel(writer, sheet_name=sheet_name[:31], index=False)

    format_excel_file(OUTPUT_FILE)

    print("Расчёты успешно выполнены.")
    print(f"Количество респондентов: {len(df)}")
    print(f"Потенциально невнимательных экспертов: {len(bad_expert_ids)}")
    print(f"Результаты сохранены в файл: {OUTPUT_FILE}")


if __name__ == "__main__":
    try:
        main()
    except PermissionError:
        print("Ошибка: не удалось перезаписать results.xlsx.")
        print("Скорее всего, файл открыт в Excel. Закройте его и запустите программу ещё раз.")
    except Exception as error:
        print("Произошла ошибка при выполнении программы:")
        print(error)