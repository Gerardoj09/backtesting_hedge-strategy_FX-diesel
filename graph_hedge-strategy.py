import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =========================================================
# CONFIGURACIÓN
# =========================================================
base_path = Path(r"D:\MAF-O\Proyecto de Finanzas\Historico_precios_petroliferos")
input_file = base_path / "backtest_zero_cost_collar_detail.csv"
output_file = base_path / "backtest_zero_cost_collar_summary.png"

# =========================================================
# CARGA DE DATOS
# =========================================================
df = pd.read_csv(input_file)

# Ajusta esta columna si en tu archivo tiene otro nombre
date_col = "month_end_date"

# Convertir fecha
df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
df = df.dropna(subset=[date_col]).copy()
df = df.sort_values(date_col).reset_index(drop=True)

# =========================================================
# COLUMNAS DE MÁRGENES
# Estas son las columnas esperadas del backtest ajustado
# =========================================================
col_unhedged = "margin_unhedged"
col_fx = "margin_fx_only"
col_diesel = "margin_diesel_only"
col_combined = "margin_combined"

required_cols = [col_unhedged, col_fx, col_diesel, col_combined]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise KeyError(f"Faltan estas columnas en el archivo: {missing}")

# =========================================================
# NORMALIZACIÓN A ÍNDICE BASE 100
# =========================================================
def to_base_100(series: pd.Series) -> pd.Series:
    first_value = series.iloc[0]
    if first_value == 0:
        raise ValueError(f"La serie {series.name} inicia en 0 y no puede normalizarse a base 100.")
    return (series / first_value) * 100

plot_df = pd.DataFrame({
    "Fecha": df[date_col],
    "Sin cobertura": to_base_100(df[col_unhedged]),
    "Cobertura FX": to_base_100(df[col_fx]),
    "Cobertura diésel": to_base_100(df[col_diesel]),
    "Cobertura combinada": to_base_100(df[col_combined]),
})

# =========================================================
# ESTILO DE LA GRÁFICA
# Colores similares a la referencia, pero más contrastantes
# =========================================================
colors = {
    "Sin cobertura": "#1f77b4",        # azul intenso
    "Cobertura FX": "#0eff72",         # verde intenso
    "Cobertura diésel": "#8F00FF",     # violeta intenso
    "Cobertura combinada": "#d62728",  # rojo intenso
}

plt.figure(figsize=(12, 6))
plt.plot(plot_df["Fecha"], plot_df["Sin cobertura"],
         label="Sin cobertura", color=colors["Sin cobertura"], linewidth=2.2)
plt.plot(plot_df["Fecha"], plot_df["Cobertura FX"],
         label="Cobertura FX", color=colors["Cobertura FX"], linewidth=2.2)
plt.plot(plot_df["Fecha"], plot_df["Cobertura diésel"],
         label="Cobertura diésel", color=colors["Cobertura diésel"], linewidth=2.2)
plt.plot(plot_df["Fecha"], plot_df["Cobertura combinada"],
         label="Cobertura combinada", color=colors["Cobertura combinada"], linewidth=2.2)

plt.title("Backtesting simulado (8 años) – Comparación de estrategias de cobertura",
          fontsize=13, fontweight="bold")
plt.xlabel("Fecha", fontsize=11)
plt.ylabel("Índice de margen (base 100)", fontsize=11)

plt.grid(True, linestyle="--", alpha=0.40)
plt.legend(frameon=True, fontsize=10)
plt.tight_layout()

# Guardar y mostrar
plt.savefig(output_file, dpi=300, bbox_inches="tight")
plt.show()

print(f"Gráfica guardada en:\n{output_file}")