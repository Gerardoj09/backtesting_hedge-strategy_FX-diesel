import pandas as pd
import glob
import os

# Carpeta donde están tus CSV
carpeta = r"D:\MAF-O\Proyecto de Finanzas\Historico_precios_petroliferos"

# Buscar todos los archivos CSV en la carpeta
archivos = glob.glob(os.path.join(carpeta, "*.csv"))

# Leer y unir todos los CSV
dfs = [pd.read_csv(archivo) for archivo in archivos]
df_final = pd.concat(dfs, ignore_index=True)

# Guardar resultado
salida = os.path.join(carpeta, "historico_precios_2017-2025.csv")
df_final.to_csv(salida, index=False, encoding="utf-8-sig")

print(f"Archivo generado: {salida}")
print(df_final.head())
print(df_final.tail())