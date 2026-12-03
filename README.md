# 🚕 NYC Taxi Data Science & Machine Learning App

Este proyecto es una plataforma completa de Ciencia de Datos y Machine Learning desarrollada en **Python** y **Streamlit** para analizar los viajes de los taxis amarillos de Nueva York (*NYC Yellow Taxi*) y estimar el costo de las tarifas en tiempo real mediante modelos predictivos.


---

## 🚀 Características Clave

1. **Panel de Control Interactivo (EDA):** Visualizaciones dinámicas que exploran las distribuciones de tiempos de viaje, relaciones de costos por distancia, correlación de variables numéricas y mapas de calor con las horas y días de mayor demanda de transporte.
2. **Predictor de Tarifas en Tiempo Real:** Un modelo de Inteligencia Artificial entrena de forma automática un regresor de **Bosques Aleatorios (Random Forest)** que predice con precisión el costo base de cualquier viaje, desglosando cargos extras (nocturnos/pico), impuestos, peajes y estimación de propinas.
3. **Explorador de Datos Avanzado:** Permite realizar filtros interactivos sobre el conjunto de datos de viajes (por método de pago, número de pasajeros y rango de distancias) y exportar los datos filtrados directamente a un archivo CSV.
4. **Traducción e Integridad en Español:** Toda la lógica, variables, interfaces y comentarios se estructuraron completamente en español.

---

## 📂 Estructura del Proyecto

```
ProyectoCD/
├── data/
│   ├── viajes_taxi.csv         # Dataset de viajes en Nueva York
│   └── modelo_tarifa.pkl       # Modelo de Machine Learning entrenado (Serializado)
├── src/
│   ├── __init__.py
│   ├── data_generator.py       # Generador de datos sintéticos representativos
│   ├── model.py                # Pipeline de Machine Learning (entrenamiento y predicción)
│   └── utils.py                # Generación de gráficos interactivos (Plotly)
├── app.py                      # Interfaz gráfica principal en Streamlit
├── requirements.txt            # Dependencias del proyecto
└── README.md                   # Documentación oficial del proyecto
```

---

## 📊 Diccionario de Datos

Las variables originales del dataset de taxis de Nueva York se tradujeron y adaptaron al español para mejorar la legibilidad en el entorno de habla hispana:

| Columna Original | Variable en Español | Tipo | Descripción |
| :--- | :--- | :--- | :--- |
| `VendorID` | `id_proveedor` | Categoría | Código del proveedor de servicios de taxi (1 o 2). |
| `tpep_pickup_datetime` | `fecha_recogida` | Datetime | Fecha y hora en la que se inició el viaje. |
| `tpep_dropoff_datetime` | `fecha_devolucion` | Datetime | Fecha y hora en la que finalizó el viaje. |
| `passenger_count` | `cantidad_pasajeros` | Entero | Número de pasajeros reportados en el viaje. |
| `trip_distance` | `distancia_viaje` | Float | Distancia recorrida durante el viaje en millas. |
| `RatecodeID` | `id_tarifa` | Categoría | Código de la tarifa final aplicada (1 = Estándar, 2 = JFK, etc.). |
| `store_and_fwd_flag` | `bandera_almacenar_reenviar`| Booleano | Indica si el registro se guardó en memoria antes de enviarse. |
| `PULocationID` | `id_zona_recogida` | Entero | Zona de inicio del recorrido (Taxis Zone ID). |
| `DOLocationID` | `id_zona_devolucion` | Entero | Zona de finalización del recorrido (Taxis Zone ID). |
| `payment_type` | `tipo_pago` | Categoría | Forma de pago utilizada (1 = Tarjeta de Crédito, 2 = Efectivo). |
| `fare_amount` | `monto_tarifa` | Float | Costo del viaje calculado según tiempo y distancia. |
| `extra` | `cargo_extra` | Float | Cargos adicionales (p. ej. $0.50 nocturno o $1.00 pico). |
| `mta_tax` | `impuesto_mta` | Float | Impuesto estatal MTA de $0.50. |
| `tip_amount` | `monto_propina` | Float | Monto de la propina dada (solo registrado para tarjetas). |
| `tolls_amount` | `monto_peajes` | Float | Peajes pagados durante el recorrido. |
| `improvement_surcharge`| `recargo_mejora` | Float | Recargo de mejora de $0.30 cobrado en el viaje. |
| `total_amount` | `monto_total` | Float | La suma total cobrada al pasajero (tarifa + cargos + propinas). |

---

## 🛠️ Instalación y Configuración Local

Sigue estos pasos para clonar el repositorio y ejecutar la aplicación en tu computadora local:

### Prerrequisitos
- Tener instalado **Python 3.9 o superior**.

### 1. Clonar el repositorio
```bash
git clone https://github.com/LeonardoMartinezC/NYC-Taxi-Data-Science-Machine-Learning-App.git
cd NYC-Taxi-Data-Science-Machine-Learning-App
```

### 2. Crear y activar un entorno virtual (Recomendado)
En Windows:
```bash
python -m venv venv
venv\Scripts\activate
```
En macOS/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar las dependencias
```bash
pip install -r requirements.txt
```

### 4. Generar el Dataset inicial
Genera el conjunto de datos de viajes ejecutando:
```bash
python src/data_generator.py
```
*Esto creará la carpeta `data/` y el archivo `viajes_taxi.csv` con 2,500 registros listos para el análisis.*

### 5. Iniciar la aplicación Streamlit
```bash
streamlit run app.py
```
*Se abrirá automáticamente una pestaña en tu navegador web en la dirección local http://localhost:8501.*

---

## 🤖 El Modelo de Machine Learning

El predictor del proyecto utiliza un algoritmo de regresión de **Bosques Aleatorios (Random Forest Regressor)**.

### Métricas de Evaluación
Evaluado sobre el conjunto de pruebas del dataset generado, el modelo obtiene el siguiente desempeño:
- **R² Score:** `96.1%` (El modelo explica el 96.1% de la variabilidad del precio del viaje).
- **Error Absoluto Medio (MAE):** `$1.25` (En promedio, la predicción del costo se desvía solo $1.25 del valor real).
- **Raíz del Error Cuadrático Medio (RMSE):** `$1.58`.

### Variables de Mayor Importancia
El análisis de importancia muestra que los factores principales que determinan el costo de la tarifa son:
1. **Duración del Viaje (minutos)**
2. **Distancia del Viaje (millas)**
3. **Código de Tarifa** (Ej. tarifas planas a aeropuertos)

---

## 🎨 Tecnologías Utilizadas

- **Python** (Lenguaje principal)
- **Streamlit** (Creación del Dashboard Web)
- **Pandas y NumPy** (Procesamiento y análisis de datos)
- **Scikit-Learn** (Construcción del modelo predictivo)
- **Plotly Express** (Visualizaciones interactivas de alta calidad)

---

## 📜 Licencia

Este proyecto se distribuye bajo la licencia MIT. Consulta [LICENSE](LICENSE) para conocer los términos.
