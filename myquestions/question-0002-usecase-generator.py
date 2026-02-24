import pandas as pd
import numpy as np
import random

def generar_caso_de_uso_calcular_energia_tiempos():
    # Generar dimensiones aleatorias para el DataFrame
    num_filas = random.randint(20, 100)
    num_columnas = random.randint(2, 5)  # Canales de EEG
    
    # Crear nombres de columnas típicos de EEG
    columnas = [f'EEG_{i+1}' for i in range(num_columnas)]
    
    # Generar datos aleatorios simulando señal EEG (valores flotantes)
    datos = np.random.randn(num_filas, num_columnas)
    df = pd.DataFrame(datos, columns=columnas)
    
    # Generar tamaño de ventana aleatorio (debe ser menor que num_filas)
    ventana = random.randint(3, min(10, num_filas // 2))
    
    # Crear el diccionario de input
    input_data = {
        'df': df,
        'ventana': ventana
    }
    
    # Calcular el output esperado según la lógica descrita:
    # 1. Energía = suma de cuadrados en una ventana deslizante
    # 2. center=True, rellenar NaN con 0
    
    # La energía se puede calcular elevando al cuadrado primero y luego sumando en la ventana
    output = df.pow(2).rolling(window=ventana, center=True).sum().fillna(0)
    
    return input_data, output

# Bloque simple para probar si se ejecuta el script directamente
if __name__ == "__main__":
    inp, out = generar_caso_de_uso_calcular_energia_tiempos()
    print(f'\nInput: \n{inp['df']}')
    print(f'Ventana: {inp['ventana']}')
    print(f'\nOutput:\n {out}')