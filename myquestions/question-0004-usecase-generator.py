import pandas as pd
import numpy as np

def generar_caso_de_uso_normalizar_expresion():
    # 1. Generar datos aleatorios
    n_samples = np.random.randint(5, 15)
    n_genes = np.random.randint(5, 15)
    
    # Conteos de ARN-Seq (enteros no negativos)
    data = np.random.randint(0, 100, size=(n_samples, n_genes))
    gene_names = [f"Gene_{i}" for i in range(n_genes)]
    sample_names = [f"Sample_{i}" for i in range(n_samples)]
    
    df = pd.DataFrame(data, index=sample_names, columns=gene_names)
    
    # Threshold aleatorio
    threshold = np.random.uniform(5, 30)
    
    input_data = {
        "df": df,
        "threshold": threshold
    }
    
    # 2. Calcular el output esperado siguiendo la lógica del problema
    
    # Paso 1: Filtrar genes por expresión mínima
    # Mantener solo aquellos genes cuyo promedio de conteos sea mayor estricto que threshold
    means = df.mean()
    genes_to_keep = means[means > threshold].index
    df_filtered = df[genes_to_keep].copy()
    
    if df_filtered.empty:
        # Si se filtran todos, devolvemos un dataframe vacío
        expected_output = pd.DataFrame()
    else:
        # Paso 2: Transformación logarítmica (log2)
        # log2(x + 1)
        df_log = np.log2(df_filtered + 1)
        
        # Paso 3: Calcular Z-score de cada gen
        # (x - mean) / std
        # Usamos ddof=0 para desviación estándar poblacional o ddof=1 para muestra?
        # Z-score standard suele ser con ddof=0 en muchas librerías de ML (como StandardScaler de sklearn),
        # pero pandas std() usa ddof=1 por defecto.
        # "StandardScaler de sklearn" mencionado en el prompt anterior (aunque este es un problema distinto) usa ddof=0.
        # Asumiremos la definición estándar de Z-score (poblacional) o usaremos una implementación manual consistente.
        # Para evitar ambigüedades con librerías, calculamos manualmente.
        
        # Nota: Si la std es 0 (todos los valores iguales), z-score será NaN o inf.
        # En datos reales de genes es raro, pero posible en random.
        
        mean_log = df_log.mean(axis=0)
        std_log = df_log.std(axis=0, ddof=1) # Usamos ddof=1 para ser consistentes con pandas por defecto
        
        # Evitar división por cero si std es 0
        expected_output = (df_log - mean_log) / std_log
        
        # Si alguna columna tiene std 0, el resultado será NaN. 
        # Podemos decidir llenar con 0 o dejar NaN. Dejamos como está el cálculo.
    
    return input_data, expected_output

# Bloque simple para probar si se ejecuta el script directamente
if __name__ == "__main__":
    inp, out = generar_caso_de_uso_normalizar_expresion()
    print(f'\nInput DataFrame:\n{inp["df"]}')
    print(f'\nThreshold: {inp["threshold"]}')
    print(f'\nExpected Output:\n{out}')
