import pandas as pd

archivo = r"D:\MAF-O\Proyecto de Finanzas\Historico_precios_USD-MXN\historico_precios_USD-MXN_2017-2026.xlsx"

# Leer archivo
df = pd.read_excel(archivo)

# Descripción estadística
print("Descripción estadística:")
print(df.describe(include="all"))
print("\n")

# Conteo de registros por año, si existe la columna
if "anio" in df.columns:
    print("Conteo de rows por año:")
    print(df["anio"].value_counts().sort_index())
    print("\n")