import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generar_datos_taxi(numero_filas=2000, ruta_salida="data/viajes_taxi.csv"):
    """
    Genera un conjunto de datos ficticio de viajes de taxi en Nueva York,
    basado en las características y distribuciones reales de la muestra del usuario,
    con nombres de variables en español.
    """
    print(f"Iniciando la generación de {numero_filas} registros de viajes de taxi...")
    np.random.seed(42)

    # Crear directorio si no existe
    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)

    # 1. Definir los dos registros iniciales proporcionados por el usuario
    registros_usuario = [
        {
            "id_viaje": 24870114,
            "id_proveedor": 2,
            "fecha_recogida": "03/25/2017 08:55:43 AM",
            "fecha_devolucion": "03/25/2017 09:09:47 AM",
            "cantidad_pasajeros": 6,
            "distancia_viaje": 3.34,
            "id_tarifa": 1,
            "bandera_almacenar_reenviar": "N",
            "id_zona_recogida": 100,
            "id_zona_devolucion": 231,
            "tipo_pago": 1,
            "monto_tarifa": 13.0,
            "cargo_extra": 0.0,
            "impuesto_mta": 0.5,
            "monto_propina": 2.76,
            "monto_peajes": 0.0,
            "recargo_mejora": 0.3,
            "monto_total": 16.56
        },
        {
            "id_viaje": 35634249,
            "id_proveedor": 1,
            "fecha_recogida": "04/11/2017 02:53:28 PM",
            "fecha_devolucion": "04/11/2017 03:19:58 PM",
            "cantidad_pasajeros": 1,
            "distancia_viaje": 1.80,
            "id_tarifa": 1,
            "bandera_almacenar_reenviar": "N",
            "id_zona_recogida": 186,
            "id_zona_devolucion": 43,
            "tipo_pago": 1,
            "monto_tarifa": 16.0,
            "cargo_extra": 0.0,
            "impuesto_mta": 0.5,
            "monto_propina": 4.00,
            "monto_peajes": 0.0,
            "recargo_mejora": 0.3,
            "monto_total": 20.80
        }
    ]

    # Lista para almacenar todos los registros
    viajes = list(registros_usuario)

    # Fechas de inicio y fin para la generación
    fecha_inicio = datetime(2017, 3, 1)
    fecha_fin = datetime(2017, 4, 30)
    rango_segundos = int((fecha_fin - fecha_inicio).total_seconds())

    # Generar el resto de registros
    for i in range(numero_filas - len(registros_usuario)):
        # ID de viaje secuencial o aleatorio único
        id_viaje = int(np.random.randint(10000000, 99999999))
        
        # ID Proveedor: 1 o 2 (más común el 2)
        id_proveedor = int(np.random.choice([1, 2], p=[0.4, 0.6]))
        
        # Generar fecha de recogida aleatoria
        segundos_aleatorios = np.random.randint(0, rango_segundos)
        pickup_dt = fecha_inicio + timedelta(seconds=segundos_aleatorios)
        
        # Distancia del viaje: distribución log-normal (común para distancias urbanas de taxi)
        distancia_viaje = round(float(np.random.lognormal(mean=0.8, sigma=0.6)), 2)
        distancia_viaje = max(0.1, min(distancia_viaje, 35.0)) # Limitar entre 0.1 y 35 millas
        
        # Duración del viaje en minutos (correlacionada con la distancia)
        # Aproximadamente 3 a 5 minutos por milla + ruido
        duracion_minutos = int(distancia_viaje * np.random.uniform(3, 5) + np.random.uniform(2, 10))
        duracion_minutos = max(1, min(duracion_minutos, 120))
        
        # Calcular fecha de devolución
        dropoff_dt = pickup_dt + timedelta(minutes=duracion_minutos)
        
        # Formatear fechas en el formato original: MM/DD/YYYY HH:MM:SS AM/PM
        fecha_recogida = pickup_dt.strftime("%m/%d/%Y %I:%M:%S %p")
        fecha_devolucion = dropoff_dt.strftime("%m/%d/%Y %I:%M:%S %p")
        
        # Cantidad de pasajeros: 1 es el más común (70%), el resto distribuido hasta 6
        cantidad_pasajeros = int(np.random.choice([1, 2, 3, 4, 5, 6], p=[0.70, 0.15, 0.05, 0.03, 0.04, 0.03]))
        
        # ID Tarifa: 1 (Estándar: 95%), 2 (JFK: 3%), 3 (Newark: 1%), 5 (Negociada: 1%)
        id_tarifa = int(np.random.choice([1, 2, 3, 5], p=[0.95, 0.03, 0.01, 0.01]))
        
        # Bandera de almacenar y reenviar
        bandera_almacenar_reenviar = np.random.choice(["N", "Y"], p=[0.99, 0.01])
        
        # Zonas de recogida y devolución (1 a 263)
        id_zona_recogida = int(np.random.randint(1, 264))
        id_zona_devolucion = int(np.random.randint(1, 264))
        
        # Tipo de pago: 1 (Tarjeta: 65%), 2 (Efectivo: 34%), 3 o 4 (1%)
        tipo_pago = int(np.random.choice([1, 2, 3, 4], p=[0.65, 0.34, 0.005, 0.005]))
        
        # Monto Tarifa: tarifa base $2.50 + $2.50 por milla + ruido
        if id_tarifa == 2: # JFK tarifa plana histórica ~$52.00
            monto_tarifa = 52.0
        else:
            monto_tarifa = round(2.50 + (distancia_viaje * 2.50) + np.random.normal(0, 1.5), 2)
            monto_tarifa = max(2.50, monto_tarifa)
            
        # Cargo extra (por hora pico o nocturna)
        # Si es hora pico (16:00 a 20:00) -> $1.00, nocturno (20:00 a 06:00) -> $0.50, de lo contrario 0.00
        hora = pickup_dt.hour
        if 16 <= hora < 20:
            cargo_extra = 1.0
        elif hora >= 20 or hora < 6:
            cargo_extra = 0.5
        else:
            cargo_extra = 0.0
            
        # Impuesto MTA: $0.50 fijo en casi todos los viajes
        impuesto_mta = 0.50 if np.random.rand() > 0.02 else 0.0
        
        # Peajes: mayormente 0, pero si va a JFK/aeropuertos puede tener peaje (ej. $5.76)
        if id_tarifa in [2, 3] or np.random.rand() < 0.05:
            monto_peajes = round(np.random.choice([0.0, 5.76, 6.12]), 2)
        else:
            monto_peajes = 0.0
            
        # Recargo de mejora: $0.30 fijo
        recargo_mejora = 0.30
        
        # Monto Propina: solo si se paga con tarjeta (tipo_pago = 1)
        # Típicamente entre 15% y 25% de la tarifa
        if tipo_pago == 1:
            porcentaje_propina = np.random.choice([0.15, 0.18, 0.20, 0.25], p=[0.2, 0.4, 0.3, 0.1])
            monto_propina = round(monto_tarifa * porcentaje_propina, 2)
        else:
            monto_propina = 0.0
            
        # Monto Total: suma de todos los conceptos
        monto_total = round(monto_tarifa + cargo_extra + impuesto_mta + monto_propina + monto_peajes + recargo_mejora, 2)
        
        # Agregar registro
        viajes.append({
            "id_viaje": id_viaje,
            "id_proveedor": id_proveedor,
            "fecha_recogida": fecha_recogida,
            "fecha_devolucion": fecha_devolucion,
            "cantidad_pasajeros": cantidad_pasajeros,
            "distancia_viaje": distancia_viaje,
            "id_tarifa": id_tarifa,
            "bandera_almacenar_reenviar": bandera_almacenar_reenviar,
            "id_zona_recogida": id_zona_recogida,
            "id_zona_devolucion": id_zona_devolucion,
            "tipo_pago": tipo_pago,
            "monto_tarifa": monto_tarifa,
            "cargo_extra": cargo_extra,
            "impuesto_mta": impuesto_mta,
            "monto_propina": monto_propina,
            "monto_peajes": monto_peajes,
            "recargo_mejora": recargo_mejora,
            "monto_total": monto_total
        })

    # Guardar como CSV usando pandas
    df = pd.DataFrame(viajes)
    df.to_csv(ruta_salida, index=False)
    print(f"¡Dataset guardado exitosamente en: '{ruta_salida}'!")
    print(f"Dimensiones del archivo: {df.shape[0]} filas por {df.shape[1]} columnas.")

if __name__ == "__main__":
    generar_datos_taxi(numero_filas=2500)
