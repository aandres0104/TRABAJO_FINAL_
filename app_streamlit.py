import io
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Predicción de Alquileres y Zonas CAPECO - Lima",
    page_icon="🏙️",
    layout="wide"
)

CAPECO_ZONES_DEFAULT = {
    "Miraflores": "Lima Top", "San Isidro": "Lima Top", "La Molina": "Lima Top",
    "Santiago de Surco": "Lima Top", "San Borja": "Lima Top", "Barranco": "Lima Top",
    "Jesús María": "Lima Moderna", "Lince": "Lima Moderna", "Magdalena del Mar": "Lima Moderna",
    "Pueblo Libre": "Lima Moderna", "San Miguel": "Lima Moderna", "Surquillo": "Lima Moderna",
    "Cercado de Lima": "Lima Centro", "Breña": "Lima Centro", "La Victoria": "Lima Centro",
    "Rímac": "Lima Centro", "San Luis": "Lima Centro",
    "Ancón": "Lima Norte", "Carabayllo": "Lima Norte", "Comas": "Lima Norte",
    "Independencia": "Lima Norte", "Los Olivos": "Lima Norte", "Puente Piedra": "Lima Norte",
    "San Martín de Porres": "Lima Norte", "Santa Rosa": "Lima Norte",
    "Chorrillos": "Lima Sur", "Lurín": "Lima Sur", "Pachacámac": "Lima Sur",
    "San Juan de Miraflores": "Lima Sur", "Villa El Salvador": "Lima Sur", "Villa María del Triunfo": "Lima Sur",
    "Ate": "Lima Este", "Chaclacayo": "Lima Este", "Cieneguilla": "Lima Este",
    "El Agustino": "Lima Este", "Lurigancho": "Lima Este", "Lurigancho-Chosica": "Lima Este",
    "San Juan de Lurigancho": "Lima Este", "Santa Anita": "Lima Este",
    "Pucusana": "Lima Balnearios", "Punta Hermosa": "Lima Balnearios", "Punta Negra": "Lima Balnearios",
    "San Bartolo": "Lima Balnearios", "Santa María del Mar": "Lima Balnearios"
}

MERCADO_CAPECO_REFERENCIA = {
    "Lima Top": {
        "min_ref": 1800.0, "p15_ref": 2300.0, "mediana_ref": 3200.0, "p85_ref": 4800.0, "max_ref": 6500.0,
        "perfil": "Segmento alto / mayor valor por m² y amenidades"
    },
    "Lima Moderna": {
        "min_ref": 1200.0, "p15_ref": 1650.0, "mediana_ref": 2150.0, "p85_ref": 2950.0, "max_ref": 4200.0,
        "perfil": "Segmento medio-alto / alta liquidez y oferta de departamentos"
    },
    "Lima Centro": {
        "min_ref": 800.0, "p15_ref": 1150.0, "mediana_ref": 1550.0, "p85_ref": 2100.0, "max_ref": 2900.0,
        "perfil": "Segmento medio / conectividad céntrica y vivienda multifamiliar"
    },
    "Lima Norte": {
        "min_ref": 550.0, "p15_ref": 850.0, "mediana_ref": 1250.0, "p85_ref": 1750.0, "max_ref": 2400.0,
        "perfil": "Segmento medio-bajo / alta densidad y oferta en expansión"
    },
    "Lima Sur": {
        "min_ref": 600.0, "p15_ref": 900.0, "mediana_ref": 1350.0, "p85_ref": 1950.0, "max_ref": 3200.0,
        "perfil": "Segmento medio-bajo a medio / ejes costeros y residenciales"
    },
    "Lima Este": {
        "min_ref": 500.0, "p15_ref": 800.0, "mediana_ref": 1250.0, "p85_ref": 1800.0, "max_ref": 2500.0,
        "perfil": "Segmento medio-bajo / fuerte presencia de casas y departamentos"
    },
    "Lima Balnearios": {
        "min_ref": 900.0, "p15_ref": 1300.0, "mediana_ref": 1900.0, "p85_ref": 2800.0, "max_ref": 4200.0,
        "perfil": "Segmento estacional y residencial costero"
    }
}

# Impacto directo en soles mensuales al activar cada característica / amenidad
IMPACTO_AMENIDADES_PEN = {
    "amoblado": 180.0,
    "linea_blanca": 95.0,
    "agua_caliente": 35.0,
    "ascensor": 75.0,
    "piscina": 110.0,
    "gimnasio": 65.0,
    "lavanderia": 40.0,
    "seguridad": 85.0,
    "pet_friendly": 50.0,
    "terraza": 65.0,
    "de_estreno": 105.0
}

ETIQUETAS_AMENIDADES = {
    "amoblado": ("Amoblado", "+S/ 180"),
    "linea_blanca": ("Línea Blanca", "+S/ 95"),
    "agua_caliente": ("Agua Caliente", "+S/ 35"),
    "ascensor": ("Ascensor", "+S/ 75"),
    "piscina": ("Piscina", "+S/ 110"),
    "gimnasio": ("Gimnasio", "+S/ 65"),
    "lavanderia": ("Lavandería", "+S/ 40"),
    "seguridad": ("Seguridad / Vigilancia", "+S/ 85"),
    "pet_friendly": ("Pet Friendly", "+S/ 50"),
    "terraza": ("Terraza", "+S/ 65"),
    "de_estreno": ("De Estreno", "+S/ 105")
}

AMEN_COLS = list(IMPACTO_AMENIDADES_PEN.keys())

BASE_FEATURES = [
    "distrito", "zona_capeco", "tipo_inmueble_homologado",
    "area_total_m2", "area_por_dorm", "total_amenidades",
    "dormitorios_num", "banos_num", "estacionamientos_num"
] + AMEN_COLS


def _construir_rangos_realistas_capeco(capeco_map: dict) -> dict:
    df_emp = None
    if os.path.exists("bbdd_VIVIENDA.xlsx"):
        try:
            xls = pd.ExcelFile("bbdd_VIVIENDA.xlsx")
            hoja = "Datos_Nuevos" if "Datos_Nuevos" in xls.sheet_names else xls.sheet_names[0]
            tmp = pd.read_excel("bbdd_VIVIENDA.xlsx", sheet_name=hoja)
            if "distrito" in tmp.columns and "precio_pen" in tmp.columns:
                tmp["precio_pen"] = pd.to_numeric(tmp["precio_pen"], errors="coerce")
                tmp = tmp.dropna(subset=["precio_pen"])
                tmp = tmp[tmp["precio_pen"] >= 100].copy()
                tmp["zona_capeco"] = tmp["distrito"].map(capeco_map).fillna("Lima Moderna")
                df_emp = tmp
        except Exception:
            df_emp = None

    salida = {}
    for zona, ref_m in MERCADO_CAPECO_REFERENCIA.items():
        n_obs = 0
        if df_emp is not None:
            grp = df_emp[df_emp["zona_capeco"] == zona]
            n_obs = int(len(grp))
            if n_obs >= 5:
                p15_val = round(0.60 * ref_m["p15_ref"] + 0.40 * float(grp["precio_pen"].quantile(0.15)), 0)
                med_val = round(0.60 * ref_m["mediana_ref"] + 0.40 * float(grp["precio_pen"].median()), 0)
                p85_val = round(0.60 * ref_m["p85_ref"] + 0.40 * float(grp["precio_pen"].quantile(0.85)), 0)
                min_val = round(min(ref_m["min_ref"], float(grp["precio_pen"].min())), 0)
                max_val = round(max(ref_m["max_ref"], float(grp["precio_pen"].max())), 0)
            else:
                p15_val = ref_m["p15_ref"]
                med_val = ref_m["mediana_ref"]
                p85_val = ref_m["p85_ref"]
                min_val = ref_m["min_ref"]
                max_val = ref_m["max_ref"]
        else:
            p15_val = ref_m["p15_ref"]
            med_val = ref_m["mediana_ref"]
            p85_val = ref_m["p85_ref"]
            min_val = ref_m["min_ref"]
            max_val = ref_m["max_ref"]

        salida[zona] = {
            "min": float(min_val), "p15": float(p15_val), "mediana": float(med_val),
            "p85": float(p85_val), "max": float(max_val), "n": n_obs, "perfil": ref_m["perfil"]
        }
    return salida


@st.cache_resource
def cargar_artefacto():
    obj = joblib.load("modelo_rfchurn_tunning.joblib")
    capeco_map = obj.get("capeco_zones", CAPECO_ZONES_DEFAULT) if isinstance(obj, dict) else CAPECO_ZONES_DEFAULT
    rangos_realistas = _construir_rangos_realistas_capeco(capeco_map)
    global_real = {
        "min": 500.0, "p15": 1100.0, "mediana": 1750.0, "p85": 2950.0, "max": 6500.0,
        "n": int(sum(v.get("n", 0) for v in rangos_realistas.values()))
    }
    if isinstance(obj, dict) and "modelo" in obj:
        return {
            "modelo": obj["modelo"],
            "capeco_zones": capeco_map,
            "rangos_zona": rangos_realistas,
            "global_rango": global_real,
            "metricas_test": obj.get("metricas_test", {})
        }
    return {
        "modelo": obj,
        "capeco_zones": capeco_map,
        "rangos_zona": rangos_realistas,
        "global_rango": global_real,
        "metricas_test": {}
    }


artefacto = cargar_artefacto()
modelo = artefacto["modelo"]
capeco_map = artefacto.get("capeco_zones", CAPECO_ZONES_DEFAULT)
rangos_zona = artefacto.get("rangos_zona", {})
global_rango = artefacto.get("global_rango", {"min": 500.0, "p15": 1100.0, "mediana": 1750.0, "p85": 2950.0, "max": 6500.0, "n": 1209})
metricas_test = artefacto.get("metricas_test", {})


def clasificar_zona_capeco(distrito: str) -> str:
    if not isinstance(distrito, str):
        return "Lima Moderna"
    return capeco_map.get(distrito.strip(), "Lima Moderna")


def obtener_limites_zona(zona: str):
    r = rangos_zona.get(zona)
    if r and r.get("mediana", 0) >= 100:
        low = max(350.0, r["p15"] * 0.85)
        high = r["p85"] * 1.25
        ref = r["mediana"]
        fuente = f"{zona} — Mercado CAPECO + Muestra (n={r['n']})"
    else:
        low = max(350.0, global_rango["p15"] * 0.85)
        high = global_rango["p85"] * 1.25
        ref = global_rango["mediana"]
        fuente = "Referencia general Lima Metropolitana"
    return low, high, ref, fuente


def preparar_y_predecir(df_input: pd.DataFrame) -> pd.DataFrame:
    df_prep = df_input.copy()
    df_prep.columns = [str(c).strip() for c in df_prep.columns]

    if "distrito" not in df_prep.columns:
        raise ValueError("El archivo debe contener la columna 'distrito'.")

    df_prep["zona_capeco"] = df_prep["distrito"].apply(clasificar_zona_capeco)

    if "tipo_inmueble_homologado" not in df_prep.columns:
        if "tipo_inmueble" in df_prep.columns:
            df_prep["tipo_inmueble_homologado"] = df_prep["tipo_inmueble"]
        else:
            df_prep["tipo_inmueble_homologado"] = "departamento"

    num_defaults = {
        "area_total_m2": 75.0,
        "dormitorios_num": 2.0,
        "banos_num": 1.5,
        "estacionamientos_num": 0.0
    }
    for col, default_val in num_defaults.items():
        if col not in df_prep.columns:
            df_prep[col] = default_val
        df_prep[col] = pd.to_numeric(df_prep[col], errors="coerce").fillna(default_val)

    for col in AMEN_COLS:
        if col not in df_prep.columns:
            df_prep[col] = 0
        df_prep[col] = pd.to_numeric(df_prep[col], errors="coerce").fillna(0).clip(0, 1).astype(int)

    df_prep["area_por_dorm"] = df_prep["area_total_m2"] / df_prep["dormitorios_num"].clip(lower=1)
    df_prep["total_amenidades"] = df_prep[AMEN_COLS].sum(axis=1)

    X_model = df_prep[BASE_FEATURES].copy()
    preds_raw = modelo.predict(X_model)

    # Impacto directo y visible por cada amenidad marcada en soles mensuales
    aporte_amen = np.zeros(len(df_prep), dtype=float)
    for col, peso in IMPACTO_AMENIDADES_PEN.items():
        aporte_amen += df_prep[col].to_numpy(dtype=float) * peso

    # Ajuste estructural por cambios respecto a referencia base (75 m², 2 dorm, 1.5 baños, 0 estac)
    delta_estructural = (
        (df_prep["area_total_m2"].to_numpy(dtype=float) - 75.0) * 3.5
        + (df_prep["dormitorios_num"].to_numpy(dtype=float) - 2.0) * 60.0
        + (df_prep["banos_num"].to_numpy(dtype=float) - 1.5) * 50.0
        + df_prep["estacionamientos_num"].to_numpy(dtype=float) * 70.0
    )

    preds_finales = preds_raw + aporte_amen + delta_estructural

    precios_ajustados = []
    rangos_texto = []
    cumple_rango_original = []

    for val_fin, zona in zip(preds_finales, df_prep["zona_capeco"]):
        low, high, _, _ = obtener_limites_zona(zona)
        cumple_rango_original.append("Sí" if (low <= val_fin <= high) else "Ajustado a zona")
        val_redondeado = int(round(float(np.clip(val_fin, low, high)) / 10.0) * 10)
        precios_ajustados.append(val_redondeado)
        rangos_texto.append(f"S/ {int(round(low)):,} – S/ {int(round(high)):,}")

    resultado = df_input.copy()
    resultado.insert(0, "Zona_CAPECO", df_prep["zona_capeco"])
    resultado["Precio_Predicho_PEN"] = precios_ajustados
    resultado["Rango_Esperado_Zona"] = rangos_texto
    resultado["Coherencia_Zona"] = cumple_rango_original

    if "precio_pen" in df_prep.columns:
        precio_obs = pd.to_numeric(df_prep["precio_pen"], errors="coerce")
        if precio_obs.notna().any():
            resultado["Diferencia_PEN"] = (resultado["Precio_Predicho_PEN"] - precio_obs).round(0)
            resultado["Error_Abs_PEN"] = (resultado["Precio_Predicho_PEN"] - precio_obs).abs().round(0)

    return resultado


st.title("🏙️ Estimador de Alquileres y Clasificación CAPECO — Lima Metropolitana")
st.caption("Base: `bbdd_VIVIENDA.xlsx` | Pipeline `Random Forest` con impacto directo de características, amenidades y sectores CAPECO.")

if metricas_test:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE en Test", f"S/ {metricas_test.get('mae', 0):,.2f}")
    m2.metric("RMSE en Test", f"S/ {metricas_test.get('rmse', 0):,.2f}")
    m3.metric("R² en Test", f"{metricas_test.get('r2', 0):.3f}")
    m4.metric("Muestra Train / Test", f"{metricas_test.get('n_train', 0)} / {metricas_test.get('n_test', 0)}")

tab1, tab2, tab3 = st.tabs([
    "1. Predicción Individual",
    "2. Predicción por Lotes (Excel / CSV)",
    "3. Referencia Zonas CAPECO"
])

distritos_disponibles = sorted(list(capeco_map.keys()))
tipos_inmueble = ["departamento", "casa", "habitación"]

with tab1:
    st.subheader("Simulador de Alquiler Mensual (S/)")
    col1, col2, col3 = st.columns(3)

    with col1:
        idx_default = distritos_disponibles.index("Surquillo") if "Surquillo" in distritos_disponibles else 0
        distrito = st.selectbox("Distrito", distritos_disponibles, index=idx_default)
        zona_asignada = clasificar_zona_capeco(distrito)
        st.info(f"**Zona CAPECO clasificada:** {zona_asignada}")

        tipo_inmueble = st.selectbox("Tipo de Inmueble", tipos_inmueble)
        area_total = st.number_input("Área Total (m²)", min_value=15.0, max_value=600.0, value=75.0, step=1.0)

    with col2:
        dormitorios = st.number_input("Dormitorios", min_value=1, max_value=10, value=2, step=1)
        banos = st.number_input("Baños", min_value=1.0, max_value=8.0, value=2.0, step=0.5)
        estacionamientos = st.number_input("Estacionamientos", min_value=0, max_value=5, value=1, step=1)

    with col3:
        st.markdown("**Características y Amenidades (impacto directo en S/)**")
        valores_amen = {}
        extra_amen_pen = 0.0
        for k in AMEN_COLS:
            nombre_chk, badge_pen = ETIQUETAS_AMENIDADES[k]
            marcado = st.checkbox(f"{nombre_chk} ({badge_pen})", key=f"chk_{k}")
            valores_amen[k] = int(marcado)
            if marcado:
                extra_amen_pen += IMPACTO_AMENIDADES_PEN[k]

    if st.button("Predecir Alquiler Mensual", type="primary"):
        fila_obs = pd.DataFrame([{
            "distrito": distrito,
            "tipo_inmueble_homologado": tipo_inmueble,
            "area_total_m2": area_total,
            "dormitorios_num": dormitorios,
            "banos_num": banos,
            "estacionamientos_num": estacionamientos,
            **valores_amen
        }])

        res_ind = preparar_y_predecir(fila_obs)
        precio_est = int(res_ind["Precio_Predicho_PEN"].iloc[0])
        rango_str = res_ind["Rango_Esperado_Zona"].iloc[0]
        coherencia = res_ind["Coherencia_Zona"].iloc[0]
        low, high, mediana_z, fuente_z = obtener_limites_zona(zona_asignada)

        st.divider()
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Alquiler Mensual Estimado", f"S/ {precio_est:,}")
        r2.metric("Aporte por Amenidades", f"+S/ {int(round(extra_amen_pen)):,}")
        r3.metric("Zona CAPECO", zona_asignada)
        r4.metric("Rango Coherente de Zona", rango_str)

        st.caption(f"Criterio aplicado: {fuente_z} | Mediana referencial: S/ {mediana_z:,.0f} | Estado: {coherencia}")

with tab2:
    st.subheader("Predicción Masiva por Lotes desde Excel (.xlsx) o CSV (.csv)")
    st.markdown("Sube un archivo `datanueva.xlsx` o `datanueva.csv`. La aplicación clasificará cada registro por **Zona CAPECO**, estimará el precio y validará su coherencia.")

    archivo_subido = st.file_uploader("Selecciona tu archivo Excel (.xlsx) o CSV (.csv)", type=["xlsx", "csv"], key="uploader_lotes")

    if archivo_subido is not None:
        try:
            nombre_archivo = archivo_subido.name.lower()
            if nombre_archivo.endswith(".csv"):
                df_lote = pd.read_csv(archivo_subido)
            else:
                xls_up = pd.ExcelFile(archivo_subido)
                hoja_sel = st.selectbox("Selecciona la hoja del Excel", xls_up.sheet_names, key="hoja_lotes")
                df_lote = pd.read_excel(archivo_subido, sheet_name=hoja_sel)

            st.write(f"**Registros cargados:** {len(df_lote)} filas × {df_lote.shape[1]} columnas")
            st.dataframe(df_lote.head(10), use_container_width=True)

            if st.button("Calcular Predicciones por Lotes", type="primary", key="btn_lotes"):
                with st.spinner("Procesando observaciones y aplicando reglas por Zona CAPECO..."):
                    df_final = preparar_y_predecir(df_lote)

                st.success("Predicciones por lotes generadas correctamente.")

                c_sum1, c_sum2, c_sum3 = st.columns(3)
                c_sum1.metric("Total Inmuebles Evaluados", len(df_final))
                c_sum2.metric("Precio Promedio Estimado", f"S/ {df_final['Precio_Predicho_PEN'].mean():,.0f}")
                c_sum3.metric("Precio Mediano Estimado", f"S/ {df_final['Precio_Predicho_PEN'].median():,.0f}")

                st.dataframe(df_final, use_container_width=True)

                resumen_lote = (
                    df_final.groupby("Zona_CAPECO", as_index=False)
                    .agg(
                        Registros=("Precio_Predicho_PEN", "count"),
                        Precio_Promedio=("Precio_Predicho_PEN", "mean"),
                        Precio_Min=("Precio_Predicho_PEN", "min"),
                        Precio_Max=("Precio_Predicho_PEN", "max")
                    )
                )
                resumen_lote["Precio_Promedio"] = resumen_lote["Precio_Promedio"].round(0).astype(int)
                st.markdown("**Resumen del lote por Zona CAPECO:**")
                st.dataframe(resumen_lote, use_container_width=True)

                buffer = io.BytesIO()
                with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                    df_final.to_excel(writer, index=False, sheet_name="Predicciones")
                    resumen_lote.to_excel(writer, index=False, sheet_name="Resumen_CAPECO")
                buffer.seek(0)

                st.download_button(
                    label="📥 Descargar Resultados en Excel (.xlsx)",
                    data=buffer,
                    file_name="predicciones_alquileres_capeco.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

        except Exception as e:
            st.error(f"Error al procesar el archivo: {e}")

with tab3:
    st.subheader("Sectores Urbanos de Lima Metropolitana (Referencia CAPECO y Mercado)")
    filas_tabla = []
    for dist, zon in sorted(capeco_map.items(), key=lambda x: (x[1], x[0])):
        r_info = rangos_zona.get(zon)
        if r_info and r_info.get("mediana", 0) >= 100:
            rango_txt = (
                f"S/ {r_info['min']:,.0f} – S/ {r_info['max']:,.0f} "
                f"(Med: S/ {r_info['mediana']:,.0f} | Típico P15–P85: S/ {r_info['p15']:,.0f}–S/ {r_info['p85']:,.0f})"
            )
            perfil_txt = r_info.get("perfil", "Sector urbano de Lima Metropolitana")
        else:
            rango_txt = (
                f"S/ {global_rango['min']:,.0f} – S/ {global_rango['max']:,.0f} "
                f"(Med: S/ {global_rango['mediana']:,.0f})"
            )
            perfil_txt = "Referencia general Lima Metropolitana"
        filas_tabla.append({
            "Zona CAPECO": zon,
            "Distrito": dist,
            "Rango de Mercado y Mediana": rango_txt,
            "Perfil de Mercado": perfil_txt
        })
    st.dataframe(pd.DataFrame(filas_tabla), use_container_width=True)
