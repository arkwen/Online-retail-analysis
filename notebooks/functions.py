import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, signal
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")


def clean_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Очистка от отмен, неположительных цен и количеств, расчет выручки, заполнение пропусков в описании и ID."""
    df_clean = df_raw.copy()
    df_clean['StockCode'] = df_clean['StockCode'].astype(str)
    df_clean = df_clean[
        (~df_clean['InvoiceNo'].astype(str).str.startswith('C')) &
        (df_clean['Quantity'] > 0) &
        (df_clean['UnitPrice'] > 0)
    ].copy()
    df_clean['Revenue'] = df_clean['Quantity'] * df_clean['UnitPrice']
    df_clean['CustomerID'] = df_clean['CustomerID'].fillna(-1)
    df_clean['Description'] = df_clean['Description'].fillna('No description')

    return df_clean


def load_and_clean_data(filepath: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Загрузка исходных данных (в формате .xlsx) и очистка от отмен, неположительных цен и количеств."""
    df_raw = pd.read_excel(filepath)
    return df_raw, clean_data(df_raw)


def get_top_products(df_clean: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Топ-n товаров по числу дней с продажами (плотные ряды лучше подходят для анализа)."""
    return (
        df_clean.groupby(['StockCode', 'Description'])
        .agg(
            transactions=('InvoiceNo', 'nunique'),
            active_days=('InvoiceDate', lambda x: x.dt.date.nunique()),
            total_qty=('Quantity', 'sum'),
            total_revenue=('Revenue', 'sum')
        )
        .sort_values(by='active_days', ascending=False)
        .head(n)
    )


def build_aggregations(df_clean: pd.DataFrame, stock_code: str, metric: str = 'Revenue') -> dict:
    """Агрегация продаж выбранного товара по дням, неделям и месяцам."""
    item_df = df_clean[df_clean['StockCode'] == stock_code].copy()
    item_df = item_df.set_index('InvoiceDate').sort_index()

    return {
        'daily': item_df[metric].resample('D').sum(),
        'weekly': item_df[metric].resample('W').sum(),
        'monthly': item_df[metric].resample('ME').sum()
    }


def analyze_missing_and_zeros(df_raw: pd.DataFrame, df_clean: pd.DataFrame, aggs: dict) -> pd.DatetimeIndex:
    """Анализ пропусков в сырых данных и нулевых периодов в агрегированных рядах."""
    print("Пропуски:\n", df_raw.isna().sum(), "\n")
    all_store_daily = df_clean.set_index('InvoiceDate')['Quantity'].resample('D').sum()
    store_closed_days = all_store_daily[all_store_daily == 0].index

    daily, weekly, monthly = aggs['daily'], aggs['weekly'], aggs['monthly']
    item_zero_days = daily[daily == 0].index
    print(f"Дней: {len(daily)}, нулевых: {len(item_zero_days)} "
          f"(магазин закрыт: {len(item_zero_days.intersection(store_closed_days))}, "
          f"магазин работал: {len(item_zero_days.difference(store_closed_days))})")
    print(f"Недель: {len(weekly)}, нулевых: {(weekly == 0).sum()}")
    print(f"Месяцев: {len(monthly)}, нулевых: {(monthly == 0).sum()}\n")
    print("Дни, когда магазин работал, но товар не покупали:", list(item_zero_days.difference(store_closed_days).date))
    print("Недели с нулевыми продажами:", list(weekly[weekly == 0].index.date), "\n")

    return store_closed_days

def flag_incomplete_periods(df_clean: pd.DataFrame, aggs: dict) -> dict:
    """Проверка крайних недель и месяцев: попадает ли период в окно наблюдений целиком."""
    data_start, data_end = df_clean['InvoiceDate'].min().normalize(), df_clean['InvoiceDate'].max().normalize()
    print(f"Окно наблюдений: {data_start.date()} - {data_end.date()}")
    incomplete = {}
    for key in ('weekly', 'monthly'):
        idx = aggs[key].index
        starts = idx - pd.Timedelta(days=6) if key == 'weekly' else idx.to_period('M').start_time
        bad = idx[(starts < data_start) | (idx > data_end)]
        incomplete[key] = bad
        print(f"{key}: неполные периоды (метка = конец периода): {list(bad.date)}")
    return incomplete


def get_open_days_series(daily_series: pd.Series, store_closed_days: pd.DatetimeIndex) -> pd.Series:
    """Дневной ряд только по рабочим дням магазина (структурные нули закрытых дней исключаются, а не заполняются)."""
    return daily_series[daily_series.index.difference(store_closed_days)]


def detect_outliers(series):
    """Находим выбросы по межквартильному размаху и по модифицированной Z-оценке."""
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_iqr = Q1 - 1.5 * IQR
    upper_iqr = Q3 + 1.5 * IQR
    outliers_iqr = series[(series < lower_iqr) | (series > upper_iqr)]

    median = series.median()
    mad = np.median(np.abs(series - median))
    mod_z = 0.6745 * (series - median) / mad if mad != 0 else pd.Series(0, index=series.index)
    outliers_z = series[np.abs(mod_z) > 3.5]
    
    return {
        'Q1': Q1, 'Q3': Q3, 'IQR': IQR,
        'upper_iqr': upper_iqr,
        'outliers_iqr': outliers_iqr,
        'outliers_z': outliers_z
    }

def plot_outliers_overview(daily: pd.Series, open_days: pd.Series, res_daily: dict,
                           weekly: pd.Series, res_weekly: dict, ylabel: str = "Revenue") -> None:
    """Визуализация дневного и недельного рядов до обработки с подсветкой выбросов и boxplot."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), gridspec_kw={'width_ratios': [3, 1]})

    # Дневной ряд
    axes[0, 0].plot(daily.index, daily.values, label='Дневные продажи', color='steelblue', alpha=0.8)
    axes[0, 0].scatter(res_daily['outliers_iqr'].index, res_daily['outliers_iqr'].values, color='red', label='Выбросы (IQR)', zorder=5)
    axes[0, 0].axhline(res_daily['upper_iqr'], color='red', linestyle='--', alpha=0.6, label='Верхняя граница IQR')
    axes[0, 0].set_title('Дневной временной ряд до обработки (с выбросами)')
    axes[0, 0].set_xlabel('Дата')
    axes[0, 0].set_ylabel(ylabel)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    sns.boxplot(y=open_days.values, ax=axes[0, 1], color='steelblue')
    axes[0, 1].set_title('Boxplot (рабочие дни)')
    axes[0, 1].set_ylabel(ylabel)

    # Недельный ряд
    axes[1, 0].plot(weekly.index, weekly.values, marker='o', label='Недельные продажи', color='darkgreen', alpha=0.8)
    axes[1, 0].scatter(res_weekly['outliers_iqr'].index, res_weekly['outliers_iqr'].values, color='red', s=80, label='Выбросы (IQR)', zorder=5)
    axes[1, 0].axhline(res_weekly['upper_iqr'], color='red', linestyle='--', alpha=0.6, label='Верхняя граница IQR')
    axes[1, 0].set_title('Недельный временной ряд до обработки (с выбросами)')
    axes[1, 0].set_xlabel('Дата')
    axes[1, 0].set_ylabel(ylabel)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    sns.boxplot(y=weekly.values, ax=axes[1, 1], color='darkgreen')
    axes[1, 1].set_title('Boxplot (недели)')
    axes[1, 1].set_ylabel(ylabel)

    plt.tight_layout()
    plt.show()


def inspect_outlier_days(df_clean: pd.DataFrame, stock_code: str, dates, top_n: int = 2) -> pd.DataFrame:
    """Крупнейшие чеки товара в дни-выбросы: одна гигантская ошибочная запись или реальный оптовый спрос."""
    item = df_clean[df_clean['StockCode'] == stock_code].copy()
    item['Date'] = item['InvoiceDate'].dt.normalize()
    sub = item[item['Date'].isin(pd.to_datetime(dates))].copy()
    sub['Выручка дня'] = sub.groupby('Date')['Revenue'].transform('sum')
    sub['Доля чека в выручке дня'] = (sub['Revenue'] / sub['Выручка дня']).round(3)
    sub['Чеков в день'] = sub.groupby('Date')['InvoiceNo'].transform('nunique')
    sub = sub.sort_values(['Date', 'Revenue'], ascending=[True, False]).groupby('Date').head(top_n)
    return sub[['Date', 'InvoiceNo', 'Quantity', 'UnitPrice', 'Revenue', 'Чеков в день', 'Доля чека в выручке дня', 'CustomerID', 'Country']]


def get_descriptive_stats(series: pd.Series, series_name: str = "Ряд") -> pd.DataFrame:
    """Расчет описательных статистик временного ряда."""
    s = series.dropna()
    q25, q50, q75 = np.percentile(s, [25, 50, 75])
    mean_val = s.mean()
    std_val = s.std()
    cv = std_val / abs(mean_val) if mean_val != 0 else np.nan
    
    stats_dict = {
        "Количество наблюдений (N)": len(s),
        "Среднее (Mean)": round(mean_val, 2),
        "Медиана (Median)": round(q50, 2),
        "Ст. отклонение (Std)": round(std_val, 2),
        "Коэф. вариации (CV)": round(cv, 3),
        "Минимум (Min)": round(s.min(), 2),
        "25% квартиль (Q1)": round(q25, 2),
        "75% квартиль (Q3)": round(q75, 2),
        "Межквартильный размах (IQR)": round(q75 - q25, 2),
        "Максимум (Max)": round(s.max(), 2),
        "Асимметрия (Skewness)": round(stats.skew(s), 3),
        "Эксцесс (Kurtosis)": round(stats.kurtosis(s), 3)
    }
    return pd.DataFrame.from_dict(stats_dict, orient='index', columns=[series_name])

def get_extra_characteristics(series: pd.Series, series_name: str = "Ряд") -> pd.DataFrame:
    """Дополнительные характеристики продаж: прерывистость, концентрация, автокорреляция, линейный тренд, нормальность."""
    s = series.dropna()
    n = len(s)
    top_k = max(1, int(np.ceil(0.1 * n)))
    slope, _, _, p_slope, _ = stats.linregress(np.arange(n), s.values)

    extra_dict = {
        "Доля нулевых периодов": round((s == 0).mean(), 3),
        "Автокорреляция (лаг 1)": round(s.autocorr(lag=1), 3),
        "Пик / медиана": round(s.max() / s.median(), 2) if s.median() != 0 else np.nan,
        "Доля выручки в топ-10% периодов": round(s.sort_values(ascending=False).head(top_k).sum() / s.sum(), 3),
        "Наклон линейного тренда (за шаг)": round(slope, 3),
        "p-value наклона": round(p_slope, 4),
        "p-value теста Харке-Бера (норм.)": round(stats.jarque_bera(s).pvalue, 4)
    }
    return pd.DataFrame.from_dict(extra_dict, orient='index', columns=[series_name])

def plot_rolling_dynamics(series: pd.Series, window: int = 7, title: str = "Динамика ряда", ylabel: str = "Revenue") -> None:
    """Визуализация исходного ряда, скользящего среднего (уровня) и скользящего ст. отклонения (разброса)."""
    rolling_mean = series.rolling(window=window).mean()
    rolling_std = series.rolling(window=window).std()

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    
    # 1. Скользящее среднее с окном размера window
    axes[0].plot(series.index, series.values, label='Исходный ряд', color='steelblue', alpha=0.7)
    axes[0].plot(rolling_mean.index, rolling_mean.values, label=f'Скользящее среднее (окно={window})', color='crimson', linewidth=2)
    axes[0].set_title(f'{title}: изменение уровня во времени')
    axes[0].set_ylabel(ylabel)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. Скользящее СКО с окном размера window
    axes[1].plot(rolling_std.index, rolling_std.values, label=f'Скользящее ст. отклонение (окно={window})', color='darkorange', linewidth=2)
    axes[1].axhline(series.std(), color='black', linestyle='--', alpha=0.6, label='Общее ст. отклонение')
    axes[1].set_title(f'{title}: изменение разброса во времени')
    axes[1].set_xlabel('Дата')
    axes[1].set_ylabel('Std')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_weekday_distribution(daily_series: pd.Series, ylabel: str = "Revenue") -> None:
    """Визуализация распределения дневных продаж по дням недели."""
    df_dow = daily_series.to_frame(name='Value')
    df_dow['DayOfWeek'] = df_dow.index.day_name()
    days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

    plt.figure(figsize=(10, 4.5))
    sns.boxplot(
        data=df_dow,
        x='DayOfWeek',
        y='Value',
        hue='DayOfWeek',
        order=days_order,
        palette='Set2',
        legend=False
    )
    plt.title('Распределение дневных продаж по дням недели')
    plt.xlabel('День недели')
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.show()

def analyze_acf_pacf_spectrum(series: pd.Series, max_lags: int = 28, title: str = "Ряд") -> None:
    """Построение ACF, PACF и периодограммы Фурье для строгого выявления периодичности."""
    s = series.dropna()
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    
    # 1. ACF
    plot_acf(s, lags=max_lags, ax=axes[0], title=f'ACF: {title}')
    axes[0].set_xlabel('Лаг')
    axes[0].grid(True, alpha=0.3)

    # 2. PACF
    plot_pacf(s, lags=min(max_lags, len(s) // 2 - 1), ax=axes[1], title=f'PACF: {title}')
    axes[1].set_xlabel('Лаг')
    axes[1].grid(True, alpha=0.3)

    # 3. Периодограмма Фурье (после удаления линейного тренда)
    detrended = signal.detrend(s.values)
    freqs, psd = signal.periodogram(detrended, fs=1.0)
    valid = freqs > 0
    periods = 1.0 / freqs[valid]
    psd_valid = psd[valid]

    axes[2].plot(freqs[valid], psd_valid, color='purple')
    axes[2].set_title(f'Периодограмма Фурье: {title}')
    axes[2].set_xlabel('Частота (циклов за шаг времени)')
    axes[2].set_ylabel('Спектральная мощность')
    axes[2].grid(True, alpha=0.3)

    # Вывод топ-3 доминирующих периодов
    top_idx = np.argsort(psd_valid)[::-1][:3]
    print(f"Топ-3 доминирующих периода по спектру Фурье ({title}):")
    for idx in top_idx:
        print(f"  - Период: {periods[idx]:.2f} шагов (частота={freqs[valid][idx]:.3f}, мощность={psd_valid[idx]:.1f})")

    plt.tight_layout()
    plt.show()


def run_stl_decomposition(series: pd.Series, period: int, title: str = "Ряд", robust: bool = True):
    """STL-декомпозиция ряда на тренд, сезонность и остатки с расчетом силы компонент."""
    stl = STL(series, period=period, robust=robust)
    res = stl.fit()

    fig = res.plot()
    fig.set_size_inches(14, 9)
    fig.suptitle(f'STL-декомпозиция: {title} (период = {period})', fontsize=14, y=1.02)
    for ax in fig.axes:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    var_resid = np.var(res.resid)
    f_trend = max(0.0, 1.0 - var_resid / np.var(res.trend + res.resid))
    f_seas = max(0.0, 1.0 - var_resid / np.var(res.seasonal + res.resid))
    print(f"[{title}] Сила тренда (F_T) = {f_trend:.3f} | Сила сезонности (F_S) = {f_seas:.3f}\n")
    return res

def check_stationarity(series: pd.Series, title: str = "Ряд") -> dict:
    """Совместная проверка стационарности тестами ADF и KPSS."""
    s = series.dropna()
    
    adf_stat, adf_p, _, _, _, _ = adfuller(s, autolag='AIC')
    kpss_stat, kpss_p, _, _ = kpss(s, regression='c', nlags='auto')

    adf_stationary = adf_p < 0.05
    kpss_stationary = kpss_p >= 0.05

    if adf_stationary and kpss_stationary:
        verdict = "СТАЦИОНАРЕН (оба теста согласованы)"
    elif not adf_stationary and not kpss_stationary:
        verdict = "НЕСТАЦИОНАРЕН (единичный корень, требуется дифференцирование)"
    elif adf_stationary and not kpss_stationary:
        verdict = "ТЕСТЫ РАСХОДЯТСЯ (ADF: стационарен, KPSS: нет; вероятны сдвиг уровня / разностная стационарность, рекомендуется преобразование)"
    else:
        verdict = "ТЕСТЫ РАСХОДЯТСЯ (ADF: единичный корень, KPSS: стационарен; вероятна тренд-стационарность или низкая мощность ADF)"

    print(f"=== Проверка стационарности: {title} ===")
    print(f"  ADF-тест:  stat = {adf_stat:.4f}, p-value = {adf_p:.4f} -> {'Отвергаем H0 (стац.)' if adf_stationary else 'Не отвергаем H0 (нестац.)'}")
    print(f"  KPSS-тест: stat = {kpss_stat:.4f}, p-value = {kpss_p:.4f} -> {'Не отвергаем H0 (стац.)' if kpss_stationary else 'Отвергаем H0 (нестац.)'}")
    print(f"  ИТОГОВЫЙ ВЫВОД: {verdict}\n")
    
    return {
        "Ряд": title,
        "ADF stat": round(adf_stat, 4),
        "ADF p-value": round(adf_p, 4),
        "KPSS stat": round(kpss_stat, 4),
        "KPSS p-value": round(kpss_p, 4),
        "Вывод": verdict
    }


def transform_series(series: pd.Series, use_log: bool = True, diff_order: int = 0, seasonal_period: int = None) -> pd.Series:
    """Преобразование ряда к стационарному виду: стабилизация дисперсии и дифференцирование."""
    s = series.copy()
    if use_log:
        s = np.log1p(s)  # ln(1 + y), корректно работает при наличии нулей
    if seasonal_period is not None and seasonal_period > 0:
        s = s.diff(seasonal_period)
    for _ in range(diff_order):
        s = s.diff(1)
    return s.dropna()