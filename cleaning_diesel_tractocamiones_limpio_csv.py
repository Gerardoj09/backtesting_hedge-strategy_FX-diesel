import pandas as pd

archivo = r"D:\MAF-O\Proyecto de Finanzas\Historico_precios_petroliferos\historico_precios_2017-2025.csv"
salida = r"D:\MAF-O\Proyecto de Finanzas\Historico_precios_petroliferos\diesel_tractocamiones_limpio.csv"

# Leer archivo
df = pd.read_csv(archivo)

# Convertir fecha
df["fecha"] = pd.to_datetime(df["fecha"], dayfirst=True, errors="coerce")

# Seleccionar solo columnas útiles para el análisis
df = df[[
    "numero_permiso",
    "fecha",
    "anio",
    "diesel_automotriz"
]]

# Renombrar columna para que sea más clara en el análisis
df = df.rename(columns={"diesel_automotriz": "precio_diesel"})

# Eliminar fechas inválidas
df = df[df["fecha"].notna()]

# Eliminar rows sin precio de diésel
df = df[df["precio_diesel"].notna()]

# Eliminar precios no válidos
df = df[(df["precio_diesel"] >= 5) & (df["precio_diesel"] <= 40)]

# Eliminar duplicados por permiso y fecha
df = df.drop_duplicates(subset=["numero_permiso", "fecha"])

# Ordenar la base
df = df.sort_values(by=["numero_permiso", "fecha"]).reset_index(drop=True)

# Guardar base limpia
df.to_csv(salida, index=False, encoding="utf-8-sig")

# Resumen rápido
print("===== BASE LIMPIA =====")
print(f"Rows finales: {df.shape[0]}")
print(f"Columnas finales: {df.shape[1]}")
print(f"Permisos únicos: {df['numero_permiso'].nunique()}")
print(f"Rango de fechas: {df['fecha'].min()} a {df['fecha'].max()}")
print("\nPrimeras filas:")
print(df.head())
print("\nNulos:")
print(df.isnull().sum())
