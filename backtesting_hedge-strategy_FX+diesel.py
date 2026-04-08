import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple


@dataclass
class Config:
    base_path: str = r"D:\MAF-O\Proyecto de Finanzas\Historico_precios_petroliferos"
    diesel_file: str = "diesel_daily.csv"
    fx_file: str = "usdmxn_daily.csv"

    start_date: str = "2017-01-01"
    end_date: str = "2026-04-01"

    # Operación mensual empresa tipo
    liters_per_month: float = 120_000.0
    km_per_month: float = 35_000.0
    revenue_per_km: float = 32.0
    other_cost_per_km: float = 18.0

    # Ventanas
    optimization_window_months: int = 12
    short_window_months: int = 3
    long_window_months: int = 6

    # Cobertura FX conservadora
    fx_hr_min: float = 0.05
    fx_hr_max: float = 0.25
    fx_hr_step: float = 0.025

    fx_pass_through_min: float = 0.10
    fx_pass_through_max: float = 0.30
    fx_pass_through_step: float = 0.025

    fx_cost_bps: float = 4.0

    # Riesgo
    alpha_cvar: float = 0.95

    # Suavizado
    smoothing: float = 0.75

    # Penalización por cobertura excesiva
    penalty_lambda_hr: float = 1500.0
    penalty_lambda_pass: float = 1000.0

    # Intensidad mínima para considerar cobertura
    min_signal_strength: float = 0.15


# =========================================================
# LIMPIEZA
# =========================================================
def clean_numeric_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(
        s.astype(str)
         .str.replace(",", "", regex=False)
         .str.replace("$", "", regex=False)
         .str.strip(),
        errors="coerce"
    )


def normalize_date_series(s: pd.Series, dayfirst: bool = False) -> pd.Series:
    dt = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)
    return dt.dt.normalize()


# =========================================================
# CARGA DE DATOS
# =========================================================
def load_diesel(cfg: Config) -> pd.DataFrame:
    path = Path(cfg.base_path) / cfg.diesel_file
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de diésel: {path}")

    diesel = pd.read_csv(path)

    required = ["numero_permiso", "fecha", "anio", "precio_diesel"]
    missing = [c for c in required if c not in diesel.columns]
    if missing:
        raise KeyError(f"Faltan columnas en diésel: {missing}")

    diesel["fecha"] = normalize_date_series(diesel["fecha"], dayfirst=True)
    diesel["precio_diesel"] = clean_numeric_series(diesel["precio_diesel"])
    diesel = diesel.dropna(subset=["fecha", "precio_diesel"]).copy()

    diesel_daily = (
        diesel.groupby("fecha", as_index=False)["precio_diesel"]
        .mean()
        .rename(columns={"fecha": "date", "precio_diesel": "diesel_price"})
        .sort_values("date")
        .reset_index(drop=True)
    )
    return diesel_daily


def load_fx(cfg: Config) -> pd.DataFrame:
    path = Path(cfg.base_path) / cfg.fx_file
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo FX: {path}")

    fx = pd.read_csv(path)

    possible_date_cols = ["Date", "date", "Fecha", "fecha"]
    possible_fx_cols = ["MXN= (BID)", "MXN= (MID)", "MXN=", "Close", "close", "Price", "price"]

    fx_date_col = next((c for c in possible_date_cols if c in fx.columns), None)
    fx_price_col = next((c for c in possible_fx_cols if c in fx.columns), None)

    if fx_date_col is None:
        raise KeyError("No se encontró columna de fecha en FX.")
    if fx_price_col is None:
        raise KeyError("No se encontró columna de precio en FX.")

    fx = fx[[fx_date_col, fx_price_col]].copy()
    fx[fx_date_col] = normalize_date_series(fx[fx_date_col], dayfirst=False)
    fx[fx_price_col] = clean_numeric_series(fx[fx_price_col])
    fx = fx.dropna().copy()

    fx = fx.rename(columns={fx_date_col: "date", fx_price_col: "fx_price"})
    fx = fx.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    return fx


def load_data(cfg: Config) -> pd.DataFrame:
    diesel = load_diesel(cfg)
    fx = load_fx(cfg)

    df = pd.merge(diesel, fx, on="date", how="inner")
    df = df.sort_values("date").reset_index(drop=True)

    df = df[
        (df["date"] >= pd.to_datetime(cfg.start_date)) &
        (df["date"] <= pd.to_datetime(cfg.end_date))
    ].copy()

    if df.empty:
        raise ValueError("No quedaron datos después de unir diésel y FX.")

    return df


# =========================================================
# DATASET MENSUAL
# =========================================================
def build_monthly_dataset(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    temp = df.copy()
    temp["year_month"] = temp["date"].dt.to_period("M")

    monthly = (
        temp.groupby("year_month", as_index=False)
        .agg(
            month_start_date=("date", "min"),
            month_end_date=("date", "max"),
            diesel_open=("diesel_price", "first"),
            diesel_close=("diesel_price", "last"),
            diesel_avg=("diesel_price", "mean"),
            fx_open=("fx_price", "first"),
            fx_close=("fx_price", "last"),
            fx_avg=("fx_price", "mean"),
        )
        .sort_values("month_end_date")
        .reset_index(drop=True)
    )

    monthly["diesel_return"] = monthly["diesel_close"].pct_change()
    monthly["fx_return"] = monthly["fx_close"].pct_change()

    monthly["fx_vol"] = monthly["fx_return"].rolling(cfg.short_window_months).std()
    monthly["fx_ma_short"] = monthly["fx_close"].rolling(cfg.short_window_months).mean()
    monthly["fx_ma_long"] = monthly["fx_close"].rolling(cfg.long_window_months).mean()
    monthly["fx_trend"] = (monthly["fx_ma_short"] / monthly["fx_ma_long"]) - 1

    return monthly.dropna().reset_index(drop=True)


# =========================================================
# UTILIDADES DE RIESGO
# =========================================================
def historical_var_loss(losses: pd.Series, alpha: float = 0.95) -> float:
    clean = losses.dropna()
    if clean.empty:
        return np.nan
    return np.quantile(clean, alpha)


def historical_cvar_loss(losses: pd.Series, alpha: float = 0.95) -> float:
    clean = losses.dropna()
    if clean.empty:
        return np.nan
    var = np.quantile(clean, alpha)
    tail = clean[clean >= var]
    return tail.mean() if not tail.empty else var


def smooth_series(series: pd.Series, alpha_keep_prev: float) -> pd.Series:
    s = series.copy().astype(float)
    for i in range(1, len(s)):
        s.iloc[i] = alpha_keep_prev * s.iloc[i - 1] + (1 - alpha_keep_prev) * s.iloc[i]
    return s


def compute_drawdown(series: pd.Series) -> Tuple[pd.Series, float]:
    cumulative = series.cumsum()
    running_max = cumulative.cummax()
    drawdown = cumulative - running_max
    return drawdown, drawdown.min()


def variance_reduction(unhedged: pd.Series, hedged: pd.Series) -> float:
    var_u = np.var(unhedged.dropna(), ddof=1)
    var_h = np.var(hedged.dropna(), ddof=1)
    return 1 - (var_h / var_u) if var_u != 0 else np.nan


# =========================================================
# PAYOFF FORWARD FX
# =========================================================
def transaction_cost(notional: pd.Series, bps: float) -> pd.Series:
    return notional * (bps / 10_000.0)


def fx_forward_payoff_for_cost(
    fx_end: pd.Series,
    fx_start: pd.Series,
    usd_quantity: pd.Series,
    hedge_ratio: pd.Series
) -> pd.Series:
    return hedge_ratio * usd_quantity * (fx_end - fx_start)


# =========================================================
# SEÑAL TÁCTICA GRADUAL
# =========================================================
def min_max_scale(series: pd.Series) -> pd.Series:
    s = series.copy()
    s_min = s.min()
    s_max = s.max()
    if pd.isna(s_min) or pd.isna(s_max) or s_max == s_min:
        return pd.Series(0.0, index=s.index)
    return (s - s_min) / (s_max - s_min)


def build_fx_gradual_signal(bt: pd.DataFrame, cfg: Config) -> pd.Series:
    vol_score = min_max_scale(bt["fx_vol"].fillna(bt["fx_vol"].median()))
    trend_score = min_max_scale(bt["fx_trend"].clip(lower=0).fillna(0.0))

    signal = 0.6 * vol_score + 0.4 * trend_score
    signal = signal.clip(lower=0.0, upper=1.0)

    signal = smooth_series(signal, 0.60)

    signal = np.where(signal < cfg.min_signal_strength, 0.0, signal)
    return pd.Series(signal, index=bt.index)


# =========================================================
# EVALUACIÓN SOBRE CVaR DEL MARGEN
# =========================================================
def evaluate_margin_cvar_with_penalty(
    revenue: pd.Series,
    other_costs: pd.Series,
    diesel_cost_spot: pd.Series,
    hedge_pnl: pd.Series,
    tc: pd.Series,
    alpha: float,
    hr: float,
    fx_pass: float,
    cfg: Config
) -> float:
    margin = revenue - (diesel_cost_spot + other_costs - hedge_pnl + tc)
    margin_change = margin.diff().dropna()
    losses = (-margin_change).clip(lower=0)

    cvar = historical_cvar_loss(losses, alpha)

    penalty = (
        cfg.penalty_lambda_hr * (hr ** 2) +
        cfg.penalty_lambda_pass * (fx_pass ** 2)
    )

    return cvar + penalty


# =========================================================
# OPTIMIZACIÓN CONSERVADORA
# =========================================================
def optimize_fx_conservative(bt: pd.DataFrame, cfg: Config) -> Tuple[pd.Series, pd.Series]:
    hr_candidates = np.arange(cfg.fx_hr_min, cfg.fx_hr_max + cfg.fx_hr_step / 2, cfg.fx_hr_step)
    pass_candidates = np.arange(
        cfg.fx_pass_through_min,
        cfg.fx_pass_through_max + cfg.fx_pass_through_step / 2,
        cfg.fx_pass_through_step
    )

    raw_hr = pd.Series(index=bt.index, dtype=float)
    raw_pass = pd.Series(index=bt.index, dtype=float)

    for i in range(len(bt)):
        if i < cfg.optimization_window_months:
            raw_hr.iloc[i] = 0.10
            raw_pass.iloc[i] = 0.15
            continue

        window = bt.iloc[i - cfg.optimization_window_months:i].copy()

        best_hr = 0.10
        best_pass = 0.15
        best_score = np.inf

        for fx_pass in pass_candidates:
            usd_exposure = (fx_pass * window["diesel_cost_spot"]) / window["fx_open"]

            for hr in hr_candidates:
                pnl = fx_forward_payoff_for_cost(
                    fx_end=window["fx_close"],
                    fx_start=window["fx_open"],
                    usd_quantity=usd_exposure,
                    hedge_ratio=pd.Series(hr, index=window.index)
                )
                notional = hr * usd_exposure * window["fx_open"]
                tc = transaction_cost(notional, cfg.fx_cost_bps)

                score = evaluate_margin_cvar_with_penalty(
                    revenue=window["revenue"],
                    other_costs=window["other_costs"],
                    diesel_cost_spot=window["diesel_cost_spot"],
                    hedge_pnl=pnl,
                    tc=tc,
                    alpha=cfg.alpha_cvar,
                    hr=hr,
                    fx_pass=fx_pass,
                    cfg=cfg
                )

                if score < best_score:
                    best_score = score
                    best_hr = hr
                    best_pass = fx_pass

        raw_hr.iloc[i] = best_hr
        raw_pass.iloc[i] = best_pass

    raw_hr = smooth_series(raw_hr.fillna(0.10), cfg.smoothing).clip(cfg.fx_hr_min, cfg.fx_hr_max)
    raw_pass = smooth_series(raw_pass.fillna(0.15), cfg.smoothing).clip(
        cfg.fx_pass_through_min, cfg.fx_pass_through_max
    )

    return raw_hr, raw_pass


# =========================================================
# BACKTEST
# =========================================================
def build_backtest(monthly: pd.DataFrame, cfg: Config) -> Tuple[pd.DataFrame, float]:
    bt = monthly.copy()

    bt["liters"] = cfg.liters_per_month
    bt["km"] = cfg.km_per_month
    bt["revenue"] = bt["km"] * cfg.revenue_per_km
    bt["other_costs"] = bt["km"] * cfg.other_cost_per_km

    bt["diesel_cost_spot"] = bt["liters"] * bt["diesel_close"]
    bt["total_cost_unhedged"] = bt["diesel_cost_spot"] + bt["other_costs"]
    bt["margin_unhedged"] = bt["revenue"] - bt["total_cost_unhedged"]
    bt["real_cost_per_liter_spot"] = bt["diesel_cost_spot"] / bt["liters"]

    bt["fx_signal_gradual"] = build_fx_gradual_signal(bt, cfg)

    bt["hr_fx_raw"], bt["fx_pass_raw"] = optimize_fx_conservative(bt, cfg)

    bt["hr_fx_tactical"] = bt["hr_fx_raw"] * bt["fx_signal_gradual"]
    bt["fx_pass_tactical"] = bt["fx_pass_raw"] * bt["fx_signal_gradual"]

    bt["usd_exposure_tactical"] = (bt["fx_pass_tactical"] * bt["diesel_cost_spot"]) / bt["fx_open"]

    bt["fx_forward_pnl_tactical"] = fx_forward_payoff_for_cost(
        fx_end=bt["fx_close"],
        fx_start=bt["fx_open"],
        usd_quantity=bt["usd_exposure_tactical"],
        hedge_ratio=bt["hr_fx_tactical"]
    )

    bt["fx_notional_tactical"] = bt["hr_fx_tactical"] * bt["usd_exposure_tactical"] * bt["fx_open"]
    bt["fx_tc_tactical"] = transaction_cost(bt["fx_notional_tactical"], cfg.fx_cost_bps)

    bt["total_cost_fx_tactical"] = (
        bt["diesel_cost_spot"] + bt["other_costs"]
        - bt["fx_forward_pnl_tactical"] + bt["fx_tc_tactical"]
    )
    bt["margin_fx_tactical"] = bt["revenue"] - bt["total_cost_fx_tactical"]
    bt["real_cost_per_liter_fx_tactical"] = (
        bt["diesel_cost_spot"] - bt["fx_forward_pnl_tactical"] + bt["fx_tc_tactical"]
    ) / bt["liters"]

    bt["cost_change_unhedged"] = bt["total_cost_unhedged"].diff()
    bt["cost_change_fx_tactical"] = bt["total_cost_fx_tactical"].diff()

    bt["margin_change_unhedged"] = bt["margin_unhedged"].diff()
    bt["margin_change_fx_tactical"] = bt["margin_fx_tactical"].diff()

    bt = bt.dropna().reset_index(drop=True)

    corr = bt["diesel_return"].corr(bt["fx_return"])

    return bt, corr


# =========================================================
# RESUMEN
# =========================================================
def summarize_strategy(bt: pd.DataFrame, cfg: Config) -> Dict[str, float]:
    _, max_dd = compute_drawdown(bt["margin_change_fx_tactical"].fillna(0))

    losses_unhedged_cost = bt["cost_change_unhedged"].clip(lower=0)
    losses_hedged_cost = bt["cost_change_fx_tactical"].clip(lower=0)

    losses_unhedged_margin = (-bt["margin_change_unhedged"]).clip(lower=0)
    losses_hedged_margin = (-bt["margin_change_fx_tactical"]).clip(lower=0)

    return {
        "Strategy": "FX Tactical Conservative",
        "Avg FX Hedge Ratio": bt["hr_fx_tactical"].mean(),
        "Avg FX Pass-Through": bt["fx_pass_tactical"].mean(),
        "Avg FX Signal": bt["fx_signal_gradual"].mean(),
        "Variance Reduction Cost": variance_reduction(bt["cost_change_unhedged"], bt["cost_change_fx_tactical"]),
        "VaR 95% Cost Unhedged": historical_var_loss(losses_unhedged_cost, cfg.alpha_cvar),
        "VaR 95% Cost Hedged": historical_var_loss(losses_hedged_cost, cfg.alpha_cvar),
        "CVaR 95% Cost Unhedged": historical_cvar_loss(losses_unhedged_cost, cfg.alpha_cvar),
        "CVaR 95% Cost Hedged": historical_cvar_loss(losses_hedged_cost, cfg.alpha_cvar),
        "VaR 95% Margin Unhedged": historical_var_loss(losses_unhedged_margin, cfg.alpha_cvar),
        "VaR 95% Margin Hedged": historical_var_loss(losses_hedged_margin, cfg.alpha_cvar),
        "CVaR 95% Margin Unhedged": historical_cvar_loss(losses_unhedged_margin, cfg.alpha_cvar),
        "CVaR 95% Margin Hedged": historical_cvar_loss(losses_hedged_margin, cfg.alpha_cvar),
        "Real Cost per Liter Spot": bt["real_cost_per_liter_spot"].mean(),
        "Real Cost per Liter Hedged": bt["real_cost_per_liter_fx_tactical"].mean(),
        "Max Drawdown Hedged": max_dd,
    }


# =========================================================
# VISUALES
# =========================================================
def plot_margin_index(bt: pd.DataFrame) -> None:
    plt.figure(figsize=(13, 7))

    plt.plot(
        bt["month_end_date"],
        100 * bt["margin_unhedged"] / bt["margin_unhedged"].iloc[0],
        label="Sin cobertura",
        linewidth=3.8,
        color="#000000"
    )
    plt.plot(
        bt["month_end_date"],
        100 * bt["margin_fx_tactical"] / bt["margin_fx_tactical"].iloc[0],
        label="FX táctico conservador",
        linewidth=3.8,
        color="#6409DB"
    )

    plt.title("BACKTEST 8 años – FX FORWARD TÁCTICO CONSERVADOR", fontsize=15, fontweight="bold")
    plt.xlabel("Año", fontsize=12)
    plt.ylabel("Índice de margen base 100", fontsize=12)
    plt.legend(frameon=True, fontsize=11)
    plt.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.show()


def plot_fx_controls(bt: pd.DataFrame) -> None:
    plt.figure(figsize=(13, 7))

    plt.plot(
        bt["month_end_date"],
        bt["fx_signal_gradual"],
        label="Señal FX gradual",
        linewidth=3.2,
        color="#FF7F0E"
    )
    plt.plot(
        bt["month_end_date"],
        bt["hr_fx_raw"],
        label="HR FX raw",
        linewidth=3.2,
        color="#2CA02C"
    )
    plt.plot(
        bt["month_end_date"],
        bt["hr_fx_tactical"],
        label="HR FX táctico",
        linewidth=3.6,
        color="#D62728"
    )
    plt.plot(
        bt["month_end_date"],
        bt["fx_pass_raw"],
        label="Pass-through raw",
        linewidth=3.2,
        color="#9467BD"
    )
    plt.plot(
        bt["month_end_date"],
        bt["fx_pass_tactical"],
        label="Pass-through táctico",
        linewidth=3.6,
        color="#111111"
    )

    plt.title("Controles de cobertura FX", fontsize=15, fontweight="bold")
    plt.xlabel("Año", fontsize=12)
    plt.ylabel("Nivel", fontsize=12)
    plt.legend(frameon=True, fontsize=10)
    plt.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.show()


# =========================================================
# MAIN
# =========================================================
def run(cfg: Config):
    raw = load_data(cfg)
    monthly = build_monthly_dataset(raw, cfg)
    bt, corr = build_backtest(monthly, cfg)

    summary = pd.DataFrame([summarize_strategy(bt, cfg)])
    summary["Diesel-FX Correlation"] = corr

    print("\n" + "=" * 120)
    print("BACKTEST 8 años – FX FORWARD TÁCTICO CONSERVADOR")
    print("=" * 120)
    print(summary.round(4).to_string(index=False))

    plot_margin_index(bt)
    plot_fx_controls(bt)

    base = Path(cfg.base_path)
    bt.to_csv(base / "backtest_iteration4_detail.csv", index=False)
    summary.to_csv(base / "backtest_iteration4_summary.csv", index=False)

    print("\nArchivos guardados en:")
    print(base / "backtest_iteration4_detail.csv")
    print(base / "backtest_iteration4_summary.csv")

    return bt, summary


if __name__ == "__main__":
    cfg = Config()
    bt, summary = run(cfg)