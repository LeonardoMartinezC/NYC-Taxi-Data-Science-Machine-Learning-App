import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle
import os

def preprocesar_datos(ruta_csv):
    """
    Carga el dataset de viajes de taxi y realiza la ingeniería de características.
    Todo en español.
    """
    if not os.path.exists(ruta_csv):
        raise FileNotFoundError(f"No se encontró el archivo en: {ruta_csv}")
        
    df = pd.read_csv(ruta_csv)
    
    # Convertir fechas a formato datetime
    df['fecha_recogida'] = pd.to_datetime(df['fecha_recogida'], format='%m/%d/%Y %I:%M:%S %p')
    df['fecha_devolucion'] = pd.to_datetime(df['fecha_devolucion'], format='%m/%d/%Y %I:%M:%S %p')
    
    # Extraer nuevas características temporales
    df['hora_recogida'] = df['fecha_recogida'].dt.hour
    df['dia_semana_recogida'] = df['fecha_recogida'].dt.dayofweek # L=0, D=6
    df['mes_recogida'] = df['fecha_recogida'].dt.month
    
    # Calcular duración del viaje en minutos
    df['duracion_viaje_minutos'] = (df['fecha_devolucion'] - df['fecha_recogida']).dt.total_seconds() / 60.0
    
    # Filtrar valores extremos o erróneos para mejorar el modelo
    # Duraciones entre 1 minuto y 2 horas, distancia > 0, monto_total > 0
    df_filtrado = df[
        (df['duracion_viaje_minutos'] >= 1.0) & 
        (df['duracion_viaje_minutos'] <= 120.0) & 
        (df['distancia_viaje'] > 0.0) & 
        (df['monto_total'] > 0.0)
    ].copy()
    
    # Agregar velocidad promedio estimada (millas por hora)
    df_filtrado['velocidad_estimada_mph'] = df_filtrado['distancia_viaje'] / (df_filtrado['duracion_viaje_minutos'] / 60.0)
    
    return df_filtrado

def entrenar_modelo_tarifa(df, ruta_guardado_modelo="data/modelo_tarifa.pkl"):
    """
    Entrena un regresor Random Forest para predecir el 'monto_tarifa' del viaje.
    Retorna el modelo, las métricas de evaluación y la importancia de las características.
    """
    # Características a utilizar para la predicción
    columnas_caracteristicas = [
        'distancia_viaje', 
        'cantidad_pasajeros', 
        'hora_recogida', 
        'dia_semana_recogida', 
        'duracion_viaje_minutos', 
        'id_tarifa', 
        'tipo_pago'
    ]
    
    X = df[columnas_caracteristicas]
    y = df['monto_tarifa']
    
    # División de datos (entrenamiento y prueba)
    X_entreno, X_prueba, y_entreno, y_prueba = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Inicializar y entrenar el modelo Random Forest
    modelo = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    modelo.fit(X_entreno, y_entreno)
    
    # Predicciones
    predicciones = modelo.predict(X_prueba)
    
    # Calcular métricas de evaluación
    mae = mean_absolute_error(y_prueba, predicciones)
    mse = mean_squared_error(y_prueba, predicciones)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_prueba, predicciones)
    
    metricas = {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 3)
    }
    
    # Importancia de las variables
    importancia_valores = modelo.feature_importances_
    nombres_variables_es = [
        'Distancia de Viaje', 
        'Cantidad de Pasajeros', 
        'Hora del Día', 
        'Día de la Semana', 
        'Duración del Viaje (min)', 
        'Código de Tarifa', 
        'Tipo de Pago'
    ]
    
    importancia_df = pd.DataFrame({
        'Variable': nombres_variables_es,
        'Importancia': importancia_valores
    }).sort_values(by='Importancia', ascending=False)
    
    # Asegurar que existe la ruta de guardado
    os.makedirs(os.path.dirname(ruta_guardado_modelo), exist_ok=True)
    
    # Guardar modelo entrenado
    with open(ruta_guardado_modelo, 'wb') as f:
        pickle.dump(modelo, f)
        
    print(f"Modelo de tarifa entrenado y guardado exitosamente en: '{ruta_guardado_modelo}'")
    print(f"Métricas obtenidas: R2={r2:.3f}, MAE={mae:.2f}, RMSE={rmse:.2f}")
    
    return modelo, metricas, importancia_df

def predecir_tarifa(modelo, distancia, pasajeros, hora, dia_semana, duracion, id_tarifa, tipo_pago):
    """
    Realiza una predicción individual utilizando el modelo cargado.
    """
    # Construir el vector de entrada con las columnas en el orden exacto que fueron entrenadas
    vector_entrada = pd.DataFrame([[
        distancia, 
        pasajeros, 
        hora, 
        dia_semana, 
        duracion, 
        id_tarifa, 
        tipo_pago
    ]], columns=[
        'distancia_viaje', 
        'cantidad_pasajeros', 
        'hora_recogida', 
        'dia_semana_recogida', 
        'duracion_viaje_minutos', 
        'id_tarifa', 
        'tipo_pago'
    ])
    
    prediccion = modelo.predict(vector_entrada)[0]
    return round(float(prediccion), 2)

if __name__ == "__main__":
    # Prueba del script
    df_procesado = preprocesar_datos("data/viajes_taxi.csv")
    entrenar_modelo_tarifa(df_procesado)
