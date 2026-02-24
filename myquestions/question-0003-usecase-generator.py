import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generar_features_ventas(df, fecha_col, venta_col, ventanas):
    """
    Genera features de lag y media móvil para series temporales.
    """
    # Asegurar orden cronológico
    df = df.sort_values(by=fecha_col).copy()
    
    # Generar columnas de lag
    max_window = 0
    if ventanas:
        max_window = max(ventanas)
        for ventana in ventanas:
            df[f'lag_{ventana}'] = df[venta_col].shift(ventana)
            
    # Calcular media móvil usando la ventana más grande (sobre datos pasados, shift(1))
    # "excluyendo el día actual" generalmente implica shift(1) antes del rolling o rolling cerrado a la izquierda pero pandas rolling incluye el actual por defecto.
    # Dado el requerimiento "información sobre el comportamiento pasado", usaremos shift(1) para que la media de t incluya t-1, t-2...
    if max_window > 0:
        df[f'rolling_mean_{max_window}'] = df[venta_col].shift(1).rolling(window=max_window).mean()
    
    # Eliminar filas con NaNs generados
    df = df.dropna()
    
    return df

def generar_caso_de_uso_generar_features_ventas():
    """
    Genera un caso de uso aleatorio (input y output esperado) para la función generar_features_ventas.
    Returns:
        tuple: (input_dict, output_df)
    """
    # 1. Generar parámetros aleatorios
    num_days = random.randint(20, 50)
    base_date = datetime.now() - timedelta(days=num_days)
    dates = [base_date + timedelta(days=i) for i in range(num_days)]
    
    # Nombre de columnas aleatorios
    fecha_col_name = random.choice(['fecha', 'date', 'timestamp', 'dia'])
    venta_col_name = random.choice(['ventas', 'sales', 'cantidad', 'amount'])
    
    # Generar datos de ventas aleatorios
    sales_data = np.random.randint(10, 100, size=num_days)
    
    # Crear DataFrame desordenado
    data = {
        fecha_col_name: dates,
        venta_col_name: sales_data
    }
    df = pd.DataFrame(data)
    
    # Random shuffle para probar la ordenación
    df = df.sample(frac=1).reset_index(drop=True)
    
    # Definir ventanas
    possible_windows = [1, 2, 3, 5, 7]
    num_windows = random.randint(1, 3)
    ventanas = sorted(random.sample(possible_windows, num_windows))
    
    # Construir input
    input_args = {
        'df': df.copy(), # Copia para no modificar el original en el input
        'fecha_col': fecha_col_name,
        'venta_col': venta_col_name,
        'ventanas': ventanas
    }
    
    # Calcular output esperado usando la implementación de referencia
    expected_output = generar_features_ventas(df.copy(), fecha_col_name, venta_col_name, ventanas)
    
    return input_args, expected_output

# Bloque simple para probar si se ejecuta el script directamente
if __name__ == "__main__":
    inp, out = generar_caso_de_uso_generar_features_ventas()
    print("Input keys:", inp.keys())
    print("Input DF head:\n", inp['df'].head())
    print("Ventanas:", inp['ventanas'])
    print("-" * 20)
    print("Output DF head:\n", out.head())
    print("Output DF shape:", out.shape)
