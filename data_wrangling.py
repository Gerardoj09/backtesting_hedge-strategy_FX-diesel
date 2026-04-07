import pandas as pd
import os

# Ruta del archivo CSV
archivo = r"D:\MAF-O\Proyecto de Finanzas\Historico_precios_petroliferos\diesel_tractocamiones_limpio.csv"

# Leer archivo
df = pd.read_csv(archivo)

# Mostrar primeras filas
print("Primeras 5 filas:")
print(df.head())
print("\n")

# Contar total de rows y columns
print("Dimensiones del dataset:")
print(f"Rows totales: {df.shape[0]}")
print(f"Columnas totales: {df.shape[1]}")
print("\n")

# Información general
print("Información general del dataset:")
print(df.info())
print("\n")

# Descripción estadística
print("Descripción estadística:")
print(df.describe(include="all"))
print("\n")

# Conteo de valores nulos
print("Valores nulos por columna:")
print(df.isnull().sum())
print("\n")

# Conteo de registros por año, si existe la columna
if "anio" in df.columns:
    print("Conteo de rows por año:")
    print(df["anio"].value_counts().sort_index())
    print("\n")