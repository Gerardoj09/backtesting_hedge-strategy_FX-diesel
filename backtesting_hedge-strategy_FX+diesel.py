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

    # Ventana para hedge ratio dinámico
    beta_window_months: int = 6

    # Collar: % alrededor del precio spot del inicio del mes
    # cap protege subidas, floor cede parte de bajas
    fx_cap_pct: float = 0.06
    fx_floor_pct: float = 0.06

    diesel_cap_pct: float = 0.08
    diesel_floor_pct: float = 0.08

    # límites del hedge ratio dinámico
    min_hedge_ratio: float = 0.10
    max_hedge_ratio: float = 0.90

    # costos de transacción
    fx_cost_bps: float = 6.0
    diesel_cost_bps: float = 8.0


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

    # precio promedio diario nacional
    diesel_daily = (
        diesel.groupby("fecha", as_index=False)["precio_diesel"]
        .mean()
        .rename(columns={"fecha": "date", "precio_diesel": "diesel_price"})
    )

    diesel_daily = (
        diesel_daily
        .drop_duplicates(subset=["date"])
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
    fx = (
        fx.sort_values("date")
          .drop_duplicates(subset=["date"], keep="last")
          .reset_index(drop=True)
    )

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
def build_monthly_dataset(df: pd.DataFrame) -> pd.DataFrame:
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
    )

    monthly = monthly.sort_values("month_end_date").reset_index(drop=True)

    monthly["diesel_return"] = monthly["diesel_close"].pct_change()
    monthly["fx_return"] = monthly["fx_close"].pct_change()

    return monthly.dropna().reset_index(drop=True)


# =========================================================
# HEDGE RATIO DINÁMICO DE MÍNIMA VARIANZA
# h* = cov(spot, hedge) / var(hedge)
# =========================================================
def rolling_min_variance_hedge_ratio(
    spot_ret: pd.Series,
    hedge_ret: pd.Series,
    window: int,
    min_hr: float,
    max_hr: float
) -> pd.Series:
    cov = spot_ret.rolling(window).cov(hedge_ret)
    var = hedge_ret.rolling(window).var()

    hr = cov / var
    hr = hr.replace([np.inf, -np.inf], np.nan)

    # usar valor neutral inicial si aún no hay historia suficiente
    hr = hr.fillna(0.5)

    # magnitud útil para cobertura
    hr = hr.abs().clip(lower=min_hr, upper=max_hr)

    return hr


# =========================================================
# ZERO-COST COLLAR PAYOFFS
# buyer of collar on input cost:
# - si spot > cap: protege la subida
# - si spot < floor: cede parte de la baja
# - entre ambos: no hay payoff
# =========================================================
def collar_payoff_for_cost(
    spot_end: pd.Series,
    spot_start: pd.Series,
    quantity: pd.Series,
    hedge_ratio: pd.Series,
    cap_pct: float,
    floor_pct: float
) -> pd.Series:
    cap = spot_start * (1 + cap_pct)
    floor = spot_start * (1 - floor_pct)

    call_payoff = np.maximum(spot_end - cap, 0.0)
    put_short_payoff = -np.maximum(floor - spot_end, 0.0)

    return hedge_ratio * quantity * (call_payoff + put_short_payoff)


def transaction_cost(notional: pd.Series, bps: float) -> pd.Series:
    return notional * (bps / 10_000.0)


# =========================================================
# BACKTEST
# =========================================================
def build_backtest(monthly: pd.DataFrame, cfg: Config) -> Tuple[pd.DataFrame, float]:
    bt = monthly.copy()

    bt["liters"] = cfg.liters_per_month
    bt["km"] = cfg.km_per_month
    bt["revenue"] = bt["km"] * cfg.revenue_per_km
    bt["other_costs"] = bt["km"] * cfg.other_cost_per_km

    # costo base
    bt["diesel_cost_spot"] = bt["liters"] * bt["diesel_close"]
    bt["total_cost_unhedged"] = bt["diesel_cost_spot"] + bt["other_costs"]
    bt["margin_unhedged"] = bt["revenue"] - bt["total_cost_unhedged"]
    bt["real_cost_per_liter_spot"] = bt["diesel_cost_spot"] / bt["liters"]

    # =====================================================
    # Hedge ratio dinámico
    # 1) diesel standalone: hedge_ret = diesel_return
    # 2) fx standalone: hedge_ret = fx_return
    # 3) combined: reducimos cobertura si hay natural hedge
    # =====================================================
    bt["hr_diesel"] = rolling_min_variance_hedge_ratio(
        bt["diesel_return"], bt["diesel_return"],
        cfg.beta_window_months, cfg.min_hedge_ratio, cfg.max_hedge_ratio
    )

    bt["hr_fx"] = rolling_min_variance_hedge_ratio(
        bt["diesel_return"], bt["fx_return"],
        cfg.beta_window_months, cfg.min_hedge_ratio, cfg.max_hedge_ratio
    )

    corr = bt[["diesel_return", "fx_return"]].corr().iloc[0, 1]

    # si hay compensación natural, reducimos cobertura conjunta
    natural_hedge_factor = 1.0
    if corr < 0:
        natural_hedge_factor = 1 - min(abs(corr), 0.50)
    elif corr > 0:
        natural_hedge_factor = 1 + min(abs(corr), 0.25)

    bt["hr_diesel_combined"] = (bt["hr_diesel"] * natural_hedge_factor).clip(
        lower=cfg.min_hedge_ratio, upper=cfg.max_hedge_ratio
    )
    bt["hr_fx_combined"] = (bt["hr_fx"] * natural_hedge_factor).clip(
        lower=cfg.min_hedge_ratio, upper=cfg.max_hedge_ratio
    )

    # =====================================================
    # 1) FX Collar
    # quantity = USD exposure aproximada del costo diésel
    # =====================================================
    bt["fx_quantity_usd_fx_only"] = bt["diesel_cost_spot"] / bt["fx_close"]
    bt["fx_collar_pnl_fx_only"] = collar_payoff_for_cost(
        spot_end=bt["fx_close"],
        spot_start=bt["fx_open"],
        quantity=bt["fx_quantity_usd_fx_only"],
        hedge_ratio=bt["hr_fx"],
        cap_pct=cfg.fx_cap_pct,
        floor_pct=cfg.fx_floor_pct
    )

    bt["fx_notional_fx_only"] = bt["hr_fx"] * bt["fx_quantity_usd_fx_only"] * bt["fx_open"]
    bt["fx_tc_fx_only"] = transaction_cost(bt["fx_notional_fx_only"], cfg.fx_cost_bps)

    bt["total_cost_fx_only"] = (
        bt["diesel_cost_spot"]
        + bt["other_costs"]
        - bt["fx_collar_pnl_fx_only"]
        + bt["fx_tc_fx_only"]
    )
    bt["margin_fx_only"] = bt["revenue"] - bt["total_cost_fx_only"]
    bt["real_cost_per_liter_fx_only"] = (
        bt["diesel_cost_spot"] - bt["fx_collar_pnl_fx_only"] + bt["fx_tc_fx_only"]
    ) / bt["liters"]

    # =====================================================
    # 2) Diesel Collar
    # quantity = litros
    # =====================================================
    bt["diesel_collar_pnl_diesel_only"] = collar_payoff_for_cost(
        spot_end=bt["diesel_close"],
        spot_start=bt["diesel_open"],
        quantity=bt["liters"],
        hedge_ratio=bt["hr_diesel"],
        cap_pct=cfg.diesel_cap_pct,
        floor_pct=cfg.diesel_floor_pct
    )

    bt["diesel_notional_diesel_only"] = bt["hr_diesel"] * bt["liters"] * bt["diesel_open"]
    bt["diesel_tc_diesel_only"] = transaction_cost(bt["diesel_notional_diesel_only"], cfg.diesel_cost_bps)

    bt["total_cost_diesel_only"] = (
        bt["diesel_cost_spot"]
        + bt["other_costs"]
        - bt["diesel_collar_pnl_diesel_only"]
        + bt["diesel_tc_diesel_only"]
    )
    bt["margin_diesel_only"] = bt["revenue"] - bt["total_cost_diesel_only"]
    bt["real_cost_per_liter_diesel_only"] = (
        bt["diesel_cost_spot"] - bt["diesel_collar_pnl_diesel_only"] + bt["diesel_tc_diesel_only"]
    ) / bt["liters"]

    # =====================================================
    # 3) Combined Collar with dynamic hedge ratio
    # =====================================================
    bt["fx_quantity_usd_combined"] = bt["diesel_cost_spot"] / bt["fx_close"]

    bt["fx_collar_pnl_combined"] = collar_payoff_for_cost(
        spot_end=bt["fx_close"],
        spot_start=bt["fx_open"],
        quantity=bt["fx_quantity_usd_combined"],
        hedge_ratio=bt["hr_fx_combined"],
        cap_pct=cfg.fx_cap_pct,
        floor_pct=cfg.fx_floor_pct
    )

    bt["diesel_collar_pnl_combined"] = collar_payoff_for_cost(
        spot_end=bt["diesel_close"],
        spot_start=bt["diesel_open"],
        quantity=bt["liters"],
        hedge_ratio=bt["hr_diesel_combined"],
        cap_pct=cfg.diesel_cap_pct,
        floor_pct=cfg.diesel_floor_pct
    )

    bt["fx_notional_combined"] = bt["hr_fx_combined"] * bt["fx_quantity_usd_combined"] * bt["fx_open"]
    bt["diesel_notional_combined"] = bt["hr_diesel_combined"] * bt["liters"] * bt["diesel_open"]

    bt["fx_tc_combined"] = transaction_cost(bt["fx_notional_combined"], cfg.fx_cost_bps)
    bt["diesel_tc_combined"] = transaction_cost(bt["diesel_notional_combined"], cfg.diesel_cost_bps)

    bt["total_cost_combined"] = (
        bt["diesel_cost_spot"]
        + bt["other_costs"]
        - bt["fx_collar_pnl_combined"]
        - bt["diesel_collar_pnl_combined"]
        + bt["fx_tc_combined"]
        + bt["diesel_tc_combined"]
    )
    bt["margin_combined"] = bt["revenue"] - bt["total_cost_combined"]
    bt["real_cost_per_liter_combined"] = (
        bt["diesel_cost_spot"]
        - bt["fx_collar_pnl_combined"]
        - bt["diesel_collar_pnl_combined"]
        + bt["fx_tc_combined"]
        + bt["diesel_tc_combined"]
    ) / bt["liters"]

    # cambios
    bt["cost_change_unhedged"] = bt["total_cost_unhedged"].diff()
    bt["cost_change_fx_only"] = bt["total_cost_fx_only"].diff()
    bt["cost_change_diesel_only"] = bt["total_cost_diesel_only"].diff()
    bt["cost_change_combined"] = bt["total_cost_combined"].diff()

    bt = bt.dropna().reset_index(drop=True)

    return bt, corr


# =========================================================
# MÉTRICAS
# =========================================================
def variance_reduction(unhedged: pd.Series, hedged: pd.Series) -> float:
    var_u = np.var(unhedged, ddof=1)
    var_h = np.var(hedged, ddof=1)
    return 1 - (var_h / var_u) if var_u != 0 else np.nan


def historical_var(series: pd.Series, confidence: float) -> float:
    return np.quantile(series.dropna(), confidence)


def compute_drawdown(series: pd.Series) -> Tuple[pd.Series, float]:
    cumulative = series.cumsum()
    running_max = cumulative.cummax()
    drawdown = cumulative - running_max
    return drawdown, drawdown.min()


def summarize_strategy(bt: pd.DataFrame, strategy: str) -> Dict[str, float]:
    if strategy == "FX":
        cost_col = "total_cost_fx_only"
        margin_col = "margin_fx_only"
        cost_change_col = "cost_change_fx_only"
        real_cost_col = "real_cost_per_liter_fx_only"
        hr_col = "hr_fx"
    elif strategy == "Diesel":
        cost_col = "total_cost_diesel_only"
        margin_col = "margin_diesel_only"
        cost_change_col = "cost_change_diesel_only"
        real_cost_col = "real_cost_per_liter_diesel_only"
        hr_col = "hr_diesel"
    elif strategy == "Combined":
        cost_col = "total_cost_combined"
        margin_col = "margin_combined"
        cost_change_col = "cost_change_combined"
        real_cost_col = "real_cost_per_liter_combined"
        hr_col = "hr_diesel_combined"
    else:
        raise ValueError("Estrategia no reconocida.")

    _, max_dd = compute_drawdown(bt[margin_col].diff().fillna(0))

    return {
        "Strategy": strategy,
        "Avg Hedge Ratio": bt[hr_col].mean(),
        "Variance Reduction Cost": variance_reduction(bt["total_cost_unhedged"], bt[cost_col]),
        "VaR 95% Unhedged": historical_var(bt["cost_change_unhedged"], 0.95),
        "VaR 99% Unhedged": historical_var(bt["cost_change_unhedged"], 0.99),
        "VaR 95% Hedged": historical_var(bt[cost_change_col], 0.95),
        "VaR 99% Hedged": historical_var(bt[cost_change_col], 0.99),
        "Real Cost per Liter Spot": bt["real_cost_per_liter_spot"].mean(),
        "Real Cost per Liter Hedged": bt[real_cost_col].mean(),
        "Max Drawdown Hedged": max_dd,
    }


# =========================================================
# VISUAL REY
# =========================================================
def plot_equity_curve(bt: pd.DataFrame) -> None:
    plt.figure(figsize=(13, 7))
    plt.plot(bt["month_end_date"], bt["total_cost_unhedged"].cumsum(), label="Sin cobertura", linewidth=2.5)
    plt.plot(bt["month_end_date"], bt["total_cost_fx_only"].cumsum(), label="Collar FX", linewidth=2.0)
    plt.plot(bt["month_end_date"], bt["total_cost_diesel_only"].cumsum(), label="Collar diésel", linewidth=2.0)
    plt.plot(bt["month_end_date"], bt["total_cost_combined"].cumsum(), label="Collar combinado dinámico", linewidth=2.3)
    plt.title("Backtesting mensual – Comparación de estrategias con Zero-Cost Collar")
    plt.xlabel("Fecha")
    plt.ylabel("Costo acumulado (MXN)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# =========================================================
# MAIN
# =========================================================
def run(cfg: Config):
    raw = load_data(cfg)
    monthly = build_monthly_dataset(raw)
    bt, corr = build_backtest(monthly, cfg)

    summary = pd.DataFrame([
        summarize_strategy(bt, "FX"),
        summarize_strategy(bt, "Diesel"),
        summarize_strategy(bt, "Combined"),
    ])

    summary["Diesel-FX Correlation"] = corr

    print("\n" + "=" * 90)
    print("BACKTEST – ZERO-COST COLLAR CON HEDGE RATIO DINÁMICO")
    print("=" * 90)
    print(summary.round(4).to_string(index=False))

    plot_equity_curve(bt)

    base = Path(cfg.base_path)
    bt.to_csv(base / "backtest_zero_cost_collar_detail.csv", index=False)
    summary.to_csv(base / "backtest_zero_cost_collar_summary.csv", index=False)

    print("\nArchivos guardados en:")
    print(base / "backtest_zero_cost_collar_detail.csv")
    print(base / "backtest_zero_cost_collar_summary.csv")

    return bt, summary


if __name__ == "__main__":
    cfg = Config()
    bt, summary = run(cfg)