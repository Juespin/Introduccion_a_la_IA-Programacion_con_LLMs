import numpy as np

def generar_caso_de_uso_evaluar_clasificacion():
    """
    Genera un caso de uso aleatorio para la función evaluar_clasificacion.
    
    Retorna:
        tuple: (input, output)
            input (dict): Diccionario con 'y_true' y 'y_pred'
            output (dict): Diccionario con los resultados esperados ('matriz_confusion', 'precision', 'recall', 'f1_score')
    """
    # 1. Generar tamaño aleatorio para los datos (entre 10 y 100 muestras)
    n_samples = np.random.randint(10, 101)
    
    # 2. Generar etiquetas reales y predichas aleatorias (0 o 1)
    # Usamos probabilidades variadas para asegurar casos con 0s o 1s dominantes a veces
    p_true = np.random.uniform(0.1, 0.9)
    p_pred = np.random.uniform(0.1, 0.9)
    
    y_true = np.random.choice([0, 1], size=n_samples, p=[1-p_true, p_true])
    y_pred = np.random.choice([0, 1], size=n_samples, p=[1-p_pred, p_pred])
    
    # 3. Calcular métricas esperadas (Ground Truth)
    # Verdaderos Positivos (TP): y_true=1 y y_pred=1
    TP = np.sum((y_true == 1) & (y_pred == 1))
    
    # Falsos Positivos (FP): y_true=0 y y_pred=1
    FP = np.sum((y_true == 0) & (y_pred == 1))
    
    # Verdaderos Negativos (TN): y_true=0 y y_pred=0
    TN = np.sum((y_true == 0) & (y_pred == 0))
    
    # Falsos Negativos (FN): y_true=1 y y_pred=0
    FN = np.sum((y_true == 1) & (y_pred == 0))
    
    # Cálculos con manejo de división por cero
    # Precision = TP / (TP + FP)
    denom_precision = TP + FP
    precision = TP / denom_precision if denom_precision > 0 else 0.0
    
    # Recall = TP / (TP + FN)
    denom_recall = TP + FN
    recall = TP / denom_recall if denom_recall > 0 else 0.0
    
    # F1-Score = 2 * (Precision * Recall) / (Precision + Recall)
    denom_f1 = precision + recall
    f1_score = 2 * (precision * recall) / denom_f1 if denom_f1 > 0 else 0.0
    
    # Construir inputs y outputs
    input_data = {
        'y_true': y_true.tolist(), # Convertir a lista para serialización fácil si es necesario
        'y_pred': y_pred.tolist()
    }
    
    output_data = {
        'matriz_confusion': [[int(TN), int(FP)], [int(FN), int(TP)]],
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1_score)
    }
    
    return input_data, output_data

if __name__ == "__main__":
    # Ejemplo de ejecución
    inp, out = generar_caso_de_uso_evaluar_clasificacion()
    print("Input generado:")
    print(f"y_true: {inp['y_true']}")
    print(f"y_pred: {inp['y_pred']}")
    print("\nOutput esperado:")
    for element in out:
        print(f"{element}: {out[element]}")
