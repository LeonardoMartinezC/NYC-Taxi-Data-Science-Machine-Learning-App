import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import os

@st.cache_data
def cargar_datos_procesados(ruta_csv):
    """
    Carga y preprocesa los datos para su visualización.
    """
    from src.model import preprocesar_datos
    return preprocesar_datos(ruta_csv)

def obtener_metricas_clave(df):
    """
    Calcula métricas clave para las tarjetas informativas.
    """
    metricas = {
        "total_viajes": len(df),
        "distancia_promedio": df["distancia_viaje"].mean(),
        "tarifa_promedio": df["monto_tarifa"].mean(),
        "propina_promedio": df["monto_propina"].mean(),
        "total_recaudado": df["monto_total"].sum(),
        "duracion_promedio": df["duracion_viaje_minutos"].mean()
    }
    return metricas

def graficar_distribución_duracion(df):
    """
    Grafica la distribución de la duración del viaje.
    """
    fig = px.histogram(
        df, 
        x="duracion_viaje_minutos", 
        nbins=50,
        title="Distribución de la Duración de los Viajes",
        labels={"duracion_viaje_minutos": "Duración (minutos)", "count": "Frecuencia"},
        color_discrete_sequence=["#00CC96"],
        marginal="box"
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Outfit, Inter, sans-serif"),
        title_font=dict(size=18, color="#00CC96")
    )
    return fig

def graficar_distancia_vs_tarifa(df):
    """
    Grafica una dispersión de distancia de viaje vs tarifa cobrada.
    """
    fig = px.scatter(
        df, 
        x="distancia_viaje", 
        y="monto_tarifa", 
        color="tipo_pago",
        hover_data=["cantidad_pasajeros", "duracion_viaje_minutos"],
        title="Relación entre Distancia del Viaje y Tarifa",
        labels={
            "distancia_viaje": "Distancia (millas)", 
            "monto_tarifa": "Tarifa ($)", 
            "tipo_pago": "Método de Pago"
        },
        color_continuous_scale=px.colors.sequential.Viridis,
        opacity=0.6
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Outfit, Inter, sans-serif"),
        title_font=dict(size=18, color="#636EFA")
    )
    # Reemplazar números de tipo de pago con etiquetas amigables en la visualización
    # 1: Tarjeta, 2: Efectivo, etc.
    return fig

def graficar_actividad_por_hora_dia(df):
    """
    Crea un mapa de calor que muestra la cantidad de viajes por hora del día y día de la semana.
    """
    dias_semana_nombres = {
        0: 'Lunes', 1: 'Martes', 2: 'Miércoles', 
        3: 'Jueves', 4: 'Viernes', 5: 'Sábado', 6: 'Domingo'
    }
    
    # Agrupar y pivotar los datos
    df_agrupado = df.groupby(['dia_semana_recogida', 'hora_recogida']).size().reset_index(name='cantidad_viajes')
    df_agrupado['dia_semana_nombre'] = df_agrupado['dia_semana_recogida'].map(dias_semana_nombres)
    
    pivot_df = df_agrupado.pivot(
        index='dia_semana_nombre', 
        columns='hora_recogida', 
        values='cantidad_viajes'
    ).reindex(['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo'])
    
    fig = px.imshow(
        pivot_df, 
        labels=dict(x="Hora del Día", y="Día de la Semana", color="Viajes"),
        x=list(range(24)),
        y=['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo'],
        title="Frecuencia de Viajes por Hora y Día de la Semana",
        color_continuous_scale="Plasma"
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Outfit, Inter, sans-serif"),
        title_font=dict(size=18, color="#FF6692")
    )
    return fig

def graficar_top_zonas(df, tipo="recogida"):
    """
    Muestra las zonas más activas de recogida o devolución.
    """
    columna = "id_zona_recogida" if tipo == "recogida" else "id_zona_devolucion"
    titulo = "Top 10 Zonas de Recogida (PULocationID)" if tipo == "recogida" else "Top 10 Zonas de Devolución (DOLocationID)"
    color = "#AB63FA" if tipo == "recogida" else "#FFA15A"
    
    top_zonas = df[columna].value_counts().head(10).reset_index()
    top_zonas.columns = ['ID Zona', 'Cantidad de Viajes']
    top_zonas['ID Zona'] = top_zonas['ID Zona'].astype(str)
    
    fig = px.bar(
        top_zonas, 
        x='ID Zona', 
        y='Cantidad de Viajes',
        title=titulo,
        labels={'ID Zona': 'ID de la Zona', 'Cantidad de Viajes': 'Número de Viajes'},
        color_discrete_sequence=[color]
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Outfit, Inter, sans-serif"),
        title_font=dict(size=18, color=color)
    )
    return fig

def graficar_propinas_por_metodo_pago(df):
    """
    Compara las propinas según el tipo de pago.
    """
    # Mapear tipos de pago a nombres descriptivos
    mapeo_pagos = {1: "Tarjeta", 2: "Efectivo", 3: "Sin Cargo", 4: "Disputa"}
    df_pago = df.copy()
    df_pago['metodo_pago'] = df_pago['tipo_pago'].map(mapeo_pagos).fillna("Otro")
    
    fig = px.box(
        df_pago, 
        x="metodo_pago", 
        y="monto_propina", 
        color="metodo_pago",
        title="Distribución de Propinas por Método de Pago",
        labels={"metodo_pago": "Método de Pago", "monto_propina": "Propina ($)"},
        color_discrete_map={"Tarjeta": "#636EFA", "Efectivo": "#EF553B", "Sin Cargo": "#00CC96", "Disputa": "#AB63FA"}
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Outfit, Inter, sans-serif"),
        title_font=dict(size=18, color="#636EFA")
    )
    return fig

def graficar_matriz_correlacion(df):
    """
    Muestra la correlación de Pearson entre las principales variables numéricas.
    """
    columnas_numericas = [
        'distancia_viaje', 'cantidad_pasajeros', 'monto_tarifa', 
        'monto_propina', 'monto_peajes', 'monto_total', 'duracion_viaje_minutos'
    ]
    
    nombres_es = [
        'Distancia', 'Pasajeros', 'Tarifa', 
        'Propina', 'Peajes', 'Total', 'Duración (min)'
    ]
    
    matriz_corr = df[columnas_numericas].corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=matriz_corr.values,
        x=nombres_es,
        y=nombres_es,
        colorscale='RdBu_r',
        zmin=-1, zmax=1,
        text=np.round(matriz_corr.values, 2),
        texttemplate="%{text}",
        hoverongaps=False
    ))
    
    fig.update_layout(
        title="Matriz de Correlación de Variables Numéricas",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Outfit, Inter, sans-serif"),
        title_font=dict(size=18, color="#19D3F3")
    )
    return fig
