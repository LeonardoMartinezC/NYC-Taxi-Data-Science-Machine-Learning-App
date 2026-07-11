import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle
import plotly.express as px
from datetime import datetime

# Configuración de la página de Streamlit
st.set_page_config(
    page_title="NYC Taxi Analytics & Predictor",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilo CSS personalizado para apariencia Premium
st.markdown("""
<style>
    /* Importar fuente moderna */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
    
    /* Configurar tipografía global */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Título principal con gradiente */
    .titulo-gradiente {
        background: linear-gradient(90deg, #FFD700 0%, #FF8C00 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.8rem;
        margin-bottom: 0.2rem;
    }
    
    /* Subtítulo */
    .subtitulo {
        color: #A0AEC0;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Tarjetas de métricas personalizadas (Glassmorphism) */
    .tarjeta-metrica {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 16px;
        padding: 24px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
        text-align: center;
    }
    .tarjeta-metrica:hover {
        transform: translateY(-5px);
        border-color: rgba(255, 215, 0, 0.4);
        box-shadow: 0 12px 40px 0 rgba(255, 215, 0, 0.1);
    }
    .metrica-titulo {
        color: #A0AEC0;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 8px;
        font-weight: 600;
    }
    .metrica-valor {
        color: #FFFFFF;
        font-size: 2.2rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .metrica-unidad {
        font-size: 1.2rem;
        font-weight: 500;
        color: #FFD700;
    }
    .metrica-subtext {
        font-size: 0.8rem;
        color: #00CC96;
        margin-top: 6px;
    }

    /* Caja de resultado de predicción */
    .caja-prediccion {
        background: linear-gradient(135deg, rgba(255, 215, 0, 0.1) 0%, rgba(255, 140, 0, 0.15) 100%);
        border-radius: 16px;
        padding: 30px;
        border: 2px solid rgba(255, 215, 0, 0.3);
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
    }
    .prediccion-valor {
        font-size: 3.5rem;
        font-weight: 800;
        color: #FFD700;
        margin: 15px 0;
        text-shadow: 0 0 15px rgba(255, 215, 0, 0.5);
    }
</style>
""", unsafe_allow_html=True)

# Rutas de archivos
RUTA_DATOS = "data/viajes_taxi.csv"
RUTA_MODELO = "data/modelo_tarifa.pkl"

# Importar funciones locales de utilidad y modelado
from src.utils import (
    cargar_datos_procesados, obtener_metricas_clave,
    graficar_distribución_duracion, graficar_distancia_vs_tarifa,
    graficar_actividad_por_hora_dia, graficar_top_zonas,
    graficar_propinas_por_metodo_pago, graficar_matriz_correlacion
)
from src.model import entrenar_modelo_tarifa, predecir_tarifa

# Asegurar que el dataset existe. Si no, notificar al usuario.
if not os.path.exists(RUTA_DATOS):
    st.error("⚠️ El archivo de datos 'data/viajes_taxi.csv' no existe. Por favor ejecuta el generador primero o contacta al soporte.")
    st.stop()

# Cargar los datos usando la función con caché
df = cargar_datos_procesados(RUTA_DATOS)

# Sidebar - Navegación y Configuración del Proyecto
st.sidebar.markdown("""
<div style="text-align: center; padding: 10px 0;">
    <h1 style="color: #FFD700; font-size: 2rem; margin-bottom: 0;">🚕 TaxiNYC</h1>
    <p style="color: #A0AEC0; font-size: 0.85rem; margin-top: 5px;">Data Science Dashboard & ML</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Navegación")
opcion_pagina = st.sidebar.radio(
    "Ir a:",
    ["📊 Dashboard y Análisis (EDA)", "🤖 Predictor de Tarifas (ML)", "🔍 Explorador de Datos"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
### Información del Proyecto
- **Dataset:** NYC Yellow Taxi (Marzo/Abril 2017)
- **Registros:** 2,500 viajes simulados
- **Desarrollador:** AI Partner
- **Framework:** Streamlit + Scikit-Learn
""")

# --- PÁGINA 1: DASHBOARD Y ANÁLISIS (EDA) ---
if opcion_pagina == "📊 Dashboard y Análisis (EDA)":
    st.markdown('<h1 class="titulo-gradiente">Panel de Análisis de Viajes de Taxi</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitulo">Visualización interactiva y análisis estadístico de los viajes de taxi en la ciudad de Nueva York.</p>', unsafe_allow_html=True)
    
    # Calcular métricas clave
    metricas = obtener_metricas_clave(df)
    
    # Renderizar tarjetas de métricas en columnas
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="tarjeta-metrica">
            <div class="metrica-titulo">Total Viajes</div>
            <div class="metrica-valor">{metricas['total_viajes']:,}</div>
            <div class="metrica-subtext">Base de datos de muestra</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown(f"""
        <div class="tarjeta-metrica">
            <div class="metrica-titulo">Distancia Promedio</div>
            <div class="metrica-valor">{metricas['distancia_promedio']:.2f} <span class="metrica-unit">mi</span></div>
            <div class="metrica-subtext">Por viaje realizado</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown(f"""
        <div class="tarjeta-metrica">
            <div class="metrica-titulo">Tarifa Promedio</div>
            <div class="metrica-valor"><span class="metrica-unit">$</span>{metricas['tarifa_promedio']:.2f}</div>
            <div class="metrica-subtext">Excluyendo propinas/extras</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col4:
        st.markdown(f"""
        <div class="tarjeta-metrica">
            <div class="metrica-titulo">Propina Promedio</div>
            <div class="metrica-valor"><span class="metrica-unit">$</span>{metricas['propina_promedio']:.2f}</div>
            <div class="metrica-subtext">Solo pagos con tarjeta</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Contenedor de gráficos interactivos
    tab1, tab2, tab3 = st.tabs(["📈 Distribuciones y Tarifas", "📅 Temporalidad y Tráfico", "🧩 Correlaciones & Propinas"])
    
    with tab1:
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.plotly_chart(graficar_distancia_vs_tarifa(df), use_container_width=True)
        with col_g2:
            st.plotly_chart(graficar_distribución_duracion(df), use_container_width=True)
            
    with tab2:
        st.plotly_chart(graficar_actividad_por_hora_dia(df), use_container_width=True)
        
        col_z1, col_z2 = st.columns(2)
        with col_z1:
            st.plotly_chart(graficar_top_zonas(df, tipo="recogida"), use_container_width=True)
        with col_z2:
            st.plotly_chart(graficar_top_zonas(df, tipo="devolucion"), use_container_width=True)
            
    with tab3:
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.plotly_chart(graficar_matriz_correlacion(df), use_container_width=True)
        with col_c2:
            st.plotly_chart(graficar_propinas_por_metodo_pago(df), use_container_width=True)

# --- PÁGINA 2: PREDICTOR DE TARIFAS (ML) ---
elif opcion_pagina == "🤖 Predictor de Tarifas (ML)":
    st.markdown('<h1 class="titulo-gradiente">Predictor de Tarifas con Machine Learning</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitulo">Estima el costo de un viaje de taxi en tiempo real utilizando un modelo de Random Forest.</p>', unsafe_allow_html=True)
    
    # Cargar o entrenar el modelo
    modelo = None
    metricas_modelo = None
    importancia_variables = None
    
    if os.path.exists(RUTA_MODELO):
        try:
            with open(RUTA_MODELO, 'rb') as f:
                modelo = pickle.load(f)
            # Para las métricas e importancia, las calculamos rápido o usamos valores de entrenamiento
            # Si queremos mostrar la importancia, entrenamos/cargamos de nuevo. Para que sea rápido,
            # lo volvemos a entrenar solo si no está precalculado o lo hacemos dinámico.
            # Vamos a llamar a entrenar_modelo_tarifa si el usuario quiere reentrenar o directamente
            # para extraer métricas e importancias.
            _, metricas_modelo, importancia_variables = entrenar_modelo_tarifa(df, RUTA_MODELO)
        except Exception as e:
            st.warning(f"Error al cargar el modelo pre-entrenado: {e}. Reentrenando...")
            modelo, metricas_modelo, importancia_variables = entrenar_modelo_tarifa(df, RUTA_MODELO)
    else:
        with st.spinner("Modelando los datos de taxi y entrenando el regresor (Random Forest)..."):
            modelo, metricas_modelo, importancia_variables = entrenar_modelo_tarifa(df, RUTA_MODELO)
            st.success("¡Modelo entrenado exitosamente!")
            
    col_input, col_pred = st.columns([2, 1.5])
    
    with col_input:
        st.subheader("Configura los detalles del viaje")
        
        col_in1, col_in2 = st.columns(2)
        with col_in1:
            distancia = st.slider("Distancia del Viaje (millas)", min_value=0.1, max_value=30.0, value=2.5, step=0.1)
            pasajeros = st.selectbox("Número de Pasajeros", [1, 2, 3, 4, 5, 6], index=0)
            tipo_pago = st.selectbox("Método de Pago", ["Tarjeta de Crédito", "Efectivo", "Sin Cargo", "Disputa"], index=0)
            
        with col_in2:
            duracion = st.slider("Duración Estimada (minutos)", min_value=1, max_value=120, value=15, step=1)
            hora_dia = st.slider("Hora del Día (Recogida)", min_value=0, max_value=23, value=12, step=1)
            dia_semana = st.selectbox(
                "Día de la Semana", 
                ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"],
                index=0
            )
            
        id_tarifa_opcion = st.selectbox("Código de Tarifa", ["Estándar", "JFK (Plana)", "Newark", "Negociada"], index=0)
        
        # Mapear entradas de texto a valores numéricos requeridos por el modelo
        mapeo_dias = {"Lunes": 0, "Martes": 1, "Miércoles": 2, "Jueves": 3, "Viernes": 4, "Sábado": 5, "Domingo": 6}
        mapeo_pagos = {"Tarjeta de Crédito": 1, "Efectivo": 2, "Sin Cargo": 3, "Disputa": 4}
        mapeo_tarifas = {"Estándar": 1, "JFK (Plana)": 2, "Newark": 3, "Negociada": 5}
        
        dia_num = mapeo_dias[dia_semana]
        pago_num = mapeo_pagos[tipo_pago]
        tarifa_num = mapeo_tarifas[id_tarifa_opcion]
        
    with col_pred:
        st.subheader("Estimación de Tarifa")
        
        # Realizar la predicción
        tarifa_estimada = predecir_tarifa(
            modelo, 
            distancia, 
            pasajeros, 
            hora_dia, 
            dia_num, 
            duracion, 
            tarifa_num, 
            pago_num
        )
        
        # Mostrar resultado en caja personalizada
        st.markdown(f"""
        <div class="caja-prediccion">
            <h4 style="margin: 0; color: #FFFFFF;">Tarifa Estimada del Viaje</h4>
            <div class="prediccion-valor">${tarifa_estimada:.2f}</div>
            <p style="margin: 0; color: #A0AEC0; font-size: 0.9rem;">
                Basado en un modelo Random Forest (R² = {metricas_modelo['R2']:.2f})
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Extras sugeridos (Recargo nocturno/pico, peajes, etc.)
        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("Desglose Estimado de Costos Totales"):
            # Estimar propina si es tarjeta de crédito
            propina_est = round(tarifa_estimada * 0.18, 2) if pago_num == 1 else 0.0
            
            # Recargo extra
            recargo_est = 0.0
            if 16 <= hora_dia < 20:
                recargo_est = 1.0  # Hora pico
                st.info("🕒 Cargo extra de hora pico de $1.00 aplicado (16:00 - 20:00).")
            elif hora_dia >= 20 or hora_dia < 6:
                recargo_est = 0.5  # Nocturno
                st.info("🌙 Cargo extra nocturno de $0.50 aplicado (20:00 - 06:00).")
                
            impuesto_mta = 0.50
            recargo_mejora = 0.30
            peaje_est = 5.76 if tarifa_num == 2 else 0.0
            
            total_est = round(tarifa_estimada + recargo_est + impuesto_mta + propina_est + peaje_est + recargo_mejora, 2)
            
            st.write(f"💵 **Tarifa Base Estimada:** ${tarifa_estimada:.2f}")
            st.write(f"⚡ **Cargo Extra:** ${recargo_est:.2f}")
            st.write(f"🏛️ **Impuesto MTA:** ${impuesto_mta:.2f}")
            st.write(f"🛠️ **Recargo de Mejora:** ${recargo_mejora:.2f}")
            if peaje_est > 0:
                st.write(f"🌉 **Peajes:** ${peaje_est:.2f}")
            st.write(f"💰 **Propina Estimada (18% Tarjeta):** ${propina_est:.2f}")
            st.write("---")
            st.write(f"🏆 **Costo Total Estimado:** **${total_est:.2f}**")
            
    # Sección inferior: Métricas del modelo e importancia de variables
    st.markdown("---")
    col_met1, col_met2 = st.columns(2)
    
    with col_met1:
        st.subheader("Métricas de Rendimiento del Modelo")
        st.write("El modelo se evalúa dividiendo los datos en un conjunto de entrenamiento (80%) y uno de prueba (20%).")
        
        # Tabla de métricas
        df_metricas = pd.DataFrame({
            "Métrica": ["R² Score (Coeficiente de Determinación)", "MAE (Error Absoluto Medio)", "RMSE (Raíz del Error Cuadrático Medio)"],
            "Valor": [f"{metricas_modelo['R2'] * 100:.1f}%", f"${metricas_modelo['MAE']:.2f}", f"${metricas_modelo['RMSE']:.2f}"],
            "Interpretación": [
                "Porcentaje de variabilidad de la tarifa explicado por el modelo.",
                "Desviación promedio absoluta entre el costo real y la predicción.",
                "Penaliza los errores más grandes (desviación típica)."
            ]
        })
        st.dataframe(df_metricas, use_container_width=True, hide_index=True)
        
    with col_met2:
        st.subheader("Importancia de las Variables")
        # Mostrar gráfico de barras de importancia de variables con plotly
        fig_imp = px.bar(
            importancia_variables,
            x='Importancia',
            y='Variable',
            orientation='h',
            title='Impacto de las Variables en la Predicción',
            color_discrete_sequence=['#FFD700'],
            labels={'Importancia': 'Peso/Importancia', 'Variable': 'Característica'}
        )
        fig_imp.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Outfit, Inter, sans-serif"),
            title_font=dict(size=16, color="#FFD700"),
            yaxis={'categoryorder': 'total ascending'}
        )
        st.plotly_chart(fig_imp, use_container_width=True)

# --- PÁGINA 3: EXPLORADOR DE DATOS ---
elif opcion_pagina == "🔍 Explorador de Datos":
    st.markdown('<h1 class="titulo-gradiente">Explorador de Datos del Proyecto</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitulo">Consulta, filtra y descarga la base de datos de viajes utilizada en el proyecto.</p>', unsafe_allow_html=True)
    
    # Filtros interactivos en la parte superior
    st.subheader("Filtros Interactivos")
    col_f1, col_f2, col_f3 = st.columns(3)
    
    with col_f1:
        filtro_pasajeros = st.multiselect("Cantidad de Pasajeros", options=sorted(df["cantidad_pasajeros"].unique()), default=sorted(df["cantidad_pasajeros"].unique()))
    with col_f2:
        filtro_pago = st.multiselect(
            "Método de Pago", 
            options=[1, 2, 3, 4], 
            format_func=lambda x: {1: "Tarjeta de Crédito", 2: "Efectivo", 3: "Sin Cargo", 4: "Disputa"}[x],
            default=[1, 2]
        )
    with col_f3:
        rango_distancia = st.slider("Rango de Distancia (millas)", min_value=float(df["distancia_viaje"].min()), max_value=float(df["distancia_viaje"].max()), value=(0.1, 20.0))
        
    # Aplicar filtros al dataframe
    df_filtrado = df[
        (df["cantidad_pasajeros"].isin(filtro_pasajeros)) &
        (df["tipo_pago"].isin(filtro_pago)) &
        (df["distancia_viaje"] >= rango_distancia[0]) &
        (df["distancia_viaje"] <= rango_distancia[1])
    ]
    
    # Mostrar tabla de datos filtrados
    st.markdown(f"**Registros encontrados:** {len(df_filtrado):,} viajes.")
    st.dataframe(df_filtrado, use_container_width=True)
    
    # Botón de descarga
    csv_descarga = df_filtrado.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Descargar datos filtrados (CSV)",
        data=csv_descarga,
        file_name="viajes_taxi_filtrados.csv",
        mime="text/csv"
    )
