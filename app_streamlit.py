"""
Predictor de precios de alquiler - Lima Metropolitana
-----------------------------------------------------
Ejecutar:  streamlit run app_streamlit.py

Archivos esperados en la misma carpeta:
  - bbdd_VIVIENDA.csv               (base de entrenamiento, separador ;)
  - modelo_rfchurn_tunning.joblib   (modelo; si no existe o es incompatible, se reentrena solo)
"""
import io
import os
import unicodedata

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Importación tolerante: evita fallos durante la carga si falta Plotly.
# Instalar con: pip install plotly
try:
    import importlib

    px = importlib.import_module("plotly.express")
    go = importlib.import_module("plotly.graph_objects")
except ImportError:
    st.error("Falta la dependencia 'plotly'. Instálala con: pip install plotly")
    st.stop()
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUTA_DATA = os.path.join(BASE_DIR, "bbdd_VIVIENDA.csv")
RUTA_MODELO = os.path.join(BASE_DIR, "modelo_rfchurn_tunning.joblib")
SEED = 42

TARGET = "precio_pen"
COL_ID = "ID"
COLS_CAT_BASE = ["distrito", "tipo_inmueble_homologado"]
COLS_NUM = ["area_total_m2", "dormitorios_num", "banos_num", "estacionamientos_num"]
AMENIDADES = [
    "amoblado", "linea_blanca", "agua_caliente", "ascensor", "piscina", "gimnasio",
    "lavanderia", "seguridad", "pet_friendly", "terraza", "de_estreno",
]
COLS_REQUERIDAS = COLS_CAT_BASE + COLS_NUM + AMENIDADES
ETIQUETAS_AMENIDADES = {
    "amoblado": "Amoblado", "linea_blanca": "Línea blanca", "agua_caliente": "Agua caliente",
    "ascensor": "Ascensor", "piscina": "Piscina", "gimnasio": "Gimnasio",
    "lavanderia": "Lavandería", "seguridad": "Seguridad / vigilancia",
    "pet_friendly": "Pet friendly", "terraza": "Terraza", "de_estreno": "De estreno",
}

# Zonificación CAPECO de Lima Metropolitana y Callao
ZONAS_CAPECO = {
    "Lima Top": [
        "Barranco", "La Molina", "Miraflores", "San Borja", "San Isidro", "Santiago de Surco",
    ],
    "Lima Moderna": [
        "Jesús María", "Lince", "Magdalena del Mar", "Pueblo Libre", "San Miguel", "Surquillo",
    ],
    "Lima Centro": ["Cercado de Lima", "Breña", "La Victoria", "Rímac"],
    "Lima Norte": [
        "Ancón", "Carabayllo", "Comas", "Independencia", "Los Olivos", "Puente Piedra",
        "San Martín de Porres", "Santa Rosa",
    ],
    "Lima Este": [
        "Ate", "Chaclacayo", "Cieneguilla", "El Agustino", "Lurigancho", "Lurigancho-Chosica",
        "San Juan de Lurigancho", "San Luis", "Santa Anita",
    ],
    "Lima Sur": [
        "Chorrillos", "Lurín", "Pachacámac", "Pucusana", "Punta Hermosa", "Punta Negra",
        "San Bartolo", "San Juan de Miraflores", "Santa María del Mar",
        "Villa El Salvador", "Villa María del Triunfo",
    ],
    "Callao": [
        "Callao", "Bellavista", "Carmen de la Legua Reynoso", "La Perla", "La Punta",
        "Mi Perú", "Ventanilla",
    ],
}
ORDEN_ZONAS = list(ZONAS_CAPECO.keys())
SIN_ZONA = "Sin clasificar"


def _norm(txt):
    """Minúsculas, sin tildes ni espacios sobrantes (para comparar nombres de distrito)."""
    txt = unicodedata.normalize("NFKD", str(txt)).encode("ascii", "ignore").decode()
    return " ".join(txt.lower().strip().split())


DISTRITO_A_CANON = {_norm(d): d for ds in ZONAS_CAPECO.values() for d in ds}
DISTRITO_A_ZONA = {d: z for z, ds in ZONAS_CAPECO.items() for d in ds}
DISTRITO_A_CANON.update({"lurigancho chosica": "Lurigancho-Chosica", "jesus maria": "Jesús María"})


# ---------------------------------------------------------------------------
# Preparación de datos
# ---------------------------------------------------------------------------
def leer_tabla(archivo):
    """Lee CSV (separador automático) o Excel."""
    nombre = getattr(archivo, "name", str(archivo)).lower()
    if nombre.endswith((".xlsx", ".xls")):
        df = pd.read_excel(archivo)
    else:
        df = pd.read_csv(archivo, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [str(c).replace("﻿", "").strip() for c in df.columns]
    return df


def limpiar_precio(serie):
    return pd.to_numeric(
        serie.astype(str).str.replace(",", "", regex=False).str.replace("S/", "", regex=False).str.strip(),
        errors="coerce",
    )


def preparar(df):
    """Estandariza distrito, agrega zona CAPECO y variables derivadas."""
    out = df.copy()
    out["distrito"] = out["distrito"].astype(str).map(
        lambda d: DISTRITO_A_CANON.get(_norm(d), d.strip())
    )
    out["zona_capeco"] = out["distrito"].map(DISTRITO_A_ZONA).fillna(SIN_ZONA)
    out["tipo_inmueble_homologado"] = out["tipo_inmueble_homologado"].astype(str).str.strip().str.lower()
    for c in COLS_NUM + AMENIDADES:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["n_amenidades"] = out[AMENIDADES].sum(axis=1)
    out["area_por_dormitorio"] = out["area_total_m2"] / out["dormitorios_num"].clip(lower=1)
    return out


COLS_CAT = ["zona_capeco", "distrito", "tipo_inmueble_homologado"]
COLS_MODELO_NUM = COLS_NUM + AMENIDADES + ["n_amenidades", "area_por_dormitorio"]
COLS_MODELO = COLS_CAT + COLS_MODELO_NUM


def cargar_entrenamiento(ruta=RUTA_DATA):
    df = leer_tabla(ruta)
    df[TARGET] = limpiar_precio(df[TARGET])
    df = df.dropna(subset=[TARGET] + COLS_REQUERIDAS).drop_duplicates(
        subset=[c for c in df.columns if c != COL_ID]
    )
    return preparar(df).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
def entrenar_y_guardar(ruta_data=RUTA_DATA, ruta_modelo=RUTA_MODELO):
    """Entrena Random Forest (con búsqueda de hiperparámetros) y guarda el .joblib."""
    df = cargar_entrenamiento(ruta_data)
    X, y = df[COLS_MODELO], np.log1p(df[TARGET])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)

    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), COLS_CAT)],
        remainder="passthrough",
    )
    Xt_tr = pre.fit_transform(X_tr)
    Xt_te = pre.transform(X_te)

    busqueda = RandomizedSearchCV(
        RandomForestRegressor(random_state=SEED, n_jobs=-1),
        {
            "n_estimators": [200, 300, 500],
            "max_depth": [None, 10, 15, 20],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", 0.5, 1.0],
        },
        n_iter=20, cv=3, scoring="neg_mean_absolute_error", random_state=SEED, n_jobs=-1,
    )
    busqueda.fit(Xt_tr, y_tr)
    rf = busqueda.best_estimator_

    pred_te = np.expm1(rf.predict(Xt_te))
    real_te = np.expm1(y_te)
    metricas = {
        "MAE (S/)": float(mean_absolute_error(real_te, pred_te)),
        "RMSE (S/)": float(np.sqrt(mean_squared_error(real_te, pred_te))),
        "R²": float(r2_score(real_te, pred_te)),
        "MAPE (%)": float(np.mean(np.abs(real_te - pred_te) / real_te) * 100),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
    }

    # Reajuste final con todos los datos
    Xt_all = pre.fit_transform(X)
    rf.fit(Xt_all, y)
    nombres = [n.replace("cat__", "").replace("remainder__", "") for n in pre.get_feature_names_out()]
    paquete = {
        "preprocessor": pre,
        "rf": rf,
        "feature_names": nombres,
        "metricas": metricas,
        "mejores_params": busqueda.best_params_,
        "test_real": real_te.values,
        "test_pred": pred_te,
    }
    joblib.dump(paquete, ruta_modelo)
    return paquete


def cargar_modelo():
    """Carga el .joblib; si falta o es incompatible con las librerías instaladas, reentrena."""
    if os.path.exists(RUTA_MODELO):
        try:
            p = joblib.load(RUTA_MODELO)
            if isinstance(p, dict) and {"preprocessor", "rf"} <= set(p):
                p["preprocessor"].transform(preparar(cargar_entrenamiento().head(3))[COLS_MODELO])
                return p
        except Exception:
            pass
    return entrenar_y_guardar()


def predecir(paquete, df_prep, con_rango=True):
    """Devuelve precio estimado y rango (P10-P90 entre los árboles del bosque)."""
    Xt = paquete["preprocessor"].transform(df_prep[COLS_MODELO])
    rf = paquete["rf"]
    out = pd.DataFrame(index=df_prep.index)
    out["precio_predicho_pen"] = np.expm1(rf.predict(Xt))
    if con_rango:
        arboles = np.column_stack([np.expm1(t.predict(Xt)) for t in rf.estimators_])
        out["rango_min_pen"] = np.percentile(arboles, 10, axis=1)
        out["rango_max_pen"] = np.percentile(arboles, 90, axis=1)
    return out.round(0)


# ---------------------------------------------------------------------------
# Utilidades de interfaz
# ---------------------------------------------------------------------------
def soles(x):
    return f"S/ {x:,.0f}"


def a_excel(df, hoja="predicciones"):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, index=False, sheet_name=hoja)
    return buf.getvalue()


def plantilla(df_train):
    ej = df_train[[COL_ID] + COLS_REQUERIDAS].head(5).copy()
    return ej


@st.cache_data(show_spinner=False)
def _datos():
    return cargar_entrenamiento()


@st.cache_resource(show_spinner="Cargando modelo...")
def _modelo():
    return cargar_modelo()


# ---------------------------------------------------------------------------
# Secciones
# ---------------------------------------------------------------------------
def tab_exploracion(df):
    st.subheader("Mercado de alquiler en Lima Metropolitana")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avisos analizados", f"{len(df):,}")
    c2.metric("Renta mediana", soles(df[TARGET].median()))
    c3.metric("Área mediana", f"{df['area_total_m2'].median():.0f} m²")
    c4.metric("Distritos", df["distrito"].nunique())

    col_a, col_b = st.columns(2)
    z = (
        df.groupby("zona_capeco")[TARGET].agg(["median", "count"]).reindex(ORDEN_ZONAS).dropna().reset_index()
    )
    fig = px.bar(
        z, x="zona_capeco", y="median", text="median", color="median",
        color_continuous_scale="Blues",
        labels={"zona_capeco": "Zona CAPECO", "median": "Renta mediana (S/)"},
        title="Renta mediana por zona CAPECO",
    )
    fig.update_traces(texttemplate="S/ %{text:,.0f}")
    fig.update_layout(coloraxis_showscale=False)
    col_a.plotly_chart(fig, width="stretch")

    fig = px.box(
        df, x="zona_capeco", y=TARGET, color="zona_capeco",
        category_orders={"zona_capeco": ORDEN_ZONAS},
        labels={"zona_capeco": "Zona CAPECO", TARGET: "Renta (S/)"},
        title="Dispersión de rentas por zona",
    )
    fig.update_layout(showlegend=False)
    col_b.plotly_chart(fig, width="stretch")

    col_c, col_d = st.columns(2)
    d = df.groupby("distrito")[TARGET].agg(["median", "count"]).query("count >= 10").sort_values("median")
    fig = px.bar(
        d.reset_index(), x="median", y="distrito", orientation="h",
        labels={"median": "Renta mediana (S/)", "distrito": ""},
        title="Renta mediana por distrito (mín. 10 avisos)",
    )
    fig.update_layout(height=620)
    col_c.plotly_chart(fig, width="stretch")

    filas = []
    for a in AMENIDADES:
        con, sin = df.loc[df[a] == 1, TARGET].median(), df.loc[df[a] == 0, TARGET].median()
        filas.append({"Amenidad": ETIQUETAS_AMENIDADES[a], "Con": con, "Sin": sin, "Diferencia (S/)": con - sin})
    am = pd.DataFrame(filas).sort_values("Diferencia (S/)")
    fig = px.bar(
        am, x="Diferencia (S/)", y="Amenidad", orientation="h",
        title="Diferencia de renta mediana: con vs. sin amenidad",
    )
    fig.update_layout(height=620)
    col_d.plotly_chart(fig, width="stretch")
    st.caption(
        "La diferencia simple de medianas no aísla el efecto de cada amenidad (se mezcla con zona y tamaño). "
        "El efecto condicionado lo captura el modelo; revisa la pestaña «Modelo»."
    )

    fig = px.scatter(
        df, x="area_total_m2", y=TARGET, color="zona_capeco", symbol="tipo_inmueble_homologado",
        category_orders={"zona_capeco": ORDEN_ZONAS}, opacity=0.7,
        labels={"area_total_m2": "Área total (m²)", TARGET: "Renta (S/)", "zona_capeco": "Zona CAPECO"},
        title="Renta vs. área",
    )
    st.plotly_chart(fig, width="stretch")

    with st.expander("Zonificación CAPECO utilizada"):
        for zona, ds in ZONAS_CAPECO.items():
            st.markdown(f"**{zona}:** {', '.join(ds)}")


def tab_individual(paquete, df):
    st.subheader("Predicción individual")
    distritos = sorted(set(df["distrito"]) | set(DISTRITO_A_ZONA))
    with st.form("form_individual"):
        c1, c2, c3 = st.columns(3)
        distrito = c1.selectbox("Distrito", distritos, index=distritos.index("Miraflores"))
        tipo = c2.selectbox("Tipo de inmueble", sorted(df["tipo_inmueble_homologado"].unique()))
        area = c3.number_input("Área total (m²)", 10.0, 500.0, 70.0, 1.0)
        c4, c5, c6 = st.columns(3)
        dorm = c4.number_input("Dormitorios", 1, 10, 2)
        banos = c5.number_input("Baños", 1, 10, 2)
        estac = c6.number_input("Estacionamientos", 0, 5, 1)
        st.markdown("**Amenidades y características**")
        cols = st.columns(4)
        marcas = {a: cols[i % 4].checkbox(ETIQUETAS_AMENIDADES[a]) for i, a in enumerate(AMENIDADES)}
        enviado = st.form_submit_button("Estimar renta mensual", type="primary")

    if enviado:
        fila = {
            "distrito": distrito, "tipo_inmueble_homologado": tipo, "area_total_m2": area,
            "dormitorios_num": dorm, "banos_num": banos, "estacionamientos_num": estac,
            **{a: int(v) for a, v in marcas.items()},
        }
        prep = preparar(pd.DataFrame([fila]))
        r = predecir(paquete, prep).iloc[0]
        zona = prep["zona_capeco"].iloc[0]

        m1, m2, m3 = st.columns(3)
        m1.metric("Renta estimada", soles(r["precio_predicho_pen"]))
        m2.metric("Rango probable (P10–P90)", f"{soles(r['rango_min_pen'])} – {soles(r['rango_max_pen'])}")
        m3.metric("Zona CAPECO", zona)
        if zona == SIN_ZONA:
            st.warning("Este distrito no está en la zonificación CAPECO; la estimación usa solo sus características.")

        # Impacto de cada amenidad marcada sobre la estimación
        base = prep.copy()
        efectos = []
        for a in AMENIDADES:
            alt = base.copy()
            alt[a] = 1 - alt[a]
            alt = preparar(alt[COLS_REQUERIDAS])
            delta = predecir(paquete, alt, con_rango=False)["precio_predicho_pen"].iloc[0] - r["precio_predicho_pen"]
            efectos.append({"Amenidad": ETIQUETAS_AMENIDADES[a], "Impacto (S/)": delta if fila[a] == 0 else -delta,
                            "Estado": "Incluida" if fila[a] else "No incluida"})
        ef = pd.DataFrame(efectos).sort_values("Impacto (S/)")
        fig = px.bar(
            ef, x="Impacto (S/)", y="Amenidad", orientation="h", color="Estado",
            title="Aporte estimado de cada amenidad a esta renta (S/ por mes)",
        )
        st.plotly_chart(fig, width="stretch")
        zmed = df.loc[df["zona_capeco"] == zona, TARGET].median() if zona != SIN_ZONA else np.nan
        if not np.isnan(zmed):
            st.caption(f"Renta mediana observada en {zona}: {soles(zmed)}.")


def tab_masiva(paquete, df):
    st.subheader("Predicción masiva con una nueva base")
    st.write(
        "Sube un archivo **CSV o Excel** con las mismas columnas que la base original "
        "(sin la columna de precio, o con ella si quieres comparar contra lo observado)."
    )
    st.download_button(
        "Descargar plantilla (CSV)", plantilla(df).to_csv(index=False, sep=";").encode("utf-8-sig"),
        "plantilla_nueva_base.csv", "text/csv",
    )
    with st.expander("Columnas requeridas"):
        st.code(", ".join(COLS_REQUERIDAS))

    archivo = st.file_uploader("Nueva base de datos", type=["csv", "xlsx", "xls"])
    if archivo is None:
        return
    try:
        nuevo = leer_tabla(archivo)
    except Exception as e:
        st.error(f"No pude leer el archivo: {e}")
        return

    faltan = [c for c in COLS_REQUERIDAS if c not in nuevo.columns]
    if faltan:
        st.error(f"Faltan columnas: {', '.join(faltan)}")
        return

    antes = len(nuevo)
    ok = nuevo.dropna(subset=COLS_REQUERIDAS).copy()
    for c in COLS_NUM + AMENIDADES:
        ok[c] = pd.to_numeric(ok[c], errors="coerce")
    ok = ok.dropna(subset=COLS_REQUERIDAS)
    if len(ok) < antes:
        st.warning(f"Se omitieron {antes - len(ok)} filas con datos vacíos o no numéricos.")
    if ok.empty:
        st.error("No quedaron filas válidas para predecir.")
        return

    prep = preparar(ok)
    desconocidos = sorted(prep.loc[prep["zona_capeco"] == SIN_ZONA, "distrito"].unique())
    if desconocidos:
        st.warning(f"Distritos fuera de la zonificación CAPECO: {', '.join(desconocidos)}")

    pred = predecir(paquete, prep)
    res = pd.concat([ok.reset_index(drop=True), prep[["zona_capeco"]].reset_index(drop=True),
                     pred.reset_index(drop=True)], axis=1)

    k1, k2, k3 = st.columns(3)
    k1.metric("Filas predichas", f"{len(res):,}")
    k2.metric("Renta predicha mediana", soles(res["precio_predicho_pen"].median()))
    k3.metric("Renta predicha promedio", soles(res["precio_predicho_pen"].mean()))

    if TARGET in res.columns:
        real = limpiar_precio(res[TARGET])
        v = real.notna()
        if v.any():
            mae = mean_absolute_error(real[v], res.loc[v, "precio_predicho_pen"])
            mape = np.mean(np.abs(real[v] - res.loc[v, "precio_predicho_pen"]) / real[v]) * 100
            r2 = r2_score(real[v], res.loc[v, "precio_predicho_pen"]) if v.sum() > 1 else np.nan
            e1, e2, e3 = st.columns(3)
            e1.metric("MAE vs. observado", soles(mae))
            e2.metric("MAPE", f"{mape:.1f}%")
            e3.metric("R²", f"{r2:.2f}")
            fig = px.scatter(
                x=real[v], y=res.loc[v, "precio_predicho_pen"], opacity=0.6,
                labels={"x": "Renta observada (S/)", "y": "Renta predicha (S/)"}, title="Observado vs. predicho",
            )
            lim = [float(min(real[v].min(), res["precio_predicho_pen"].min())),
                   float(max(real[v].max(), res["precio_predicho_pen"].max()))]
            fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Ideal", line=dict(dash="dash")))
            st.plotly_chart(fig, width="stretch")

    por_zona = (
        res.groupby("zona_capeco")["precio_predicho_pen"].agg(["count", "median", "mean"]).round(0)
        .rename(columns={"count": "n", "median": "mediana", "mean": "promedio"}).reset_index()
    )
    fig = px.bar(por_zona, x="zona_capeco", y="mediana", text="mediana",
                 labels={"zona_capeco": "Zona CAPECO", "mediana": "Renta predicha mediana (S/)"},
                 title="Renta predicha por zona CAPECO")
    fig.update_traces(texttemplate="S/ %{text:,.0f}")
    st.plotly_chart(fig, width="stretch")

    st.dataframe(res, width="stretch", height=380)
    d1, d2 = st.columns(2)
    d1.download_button("Descargar resultados (CSV)", res.to_csv(index=False, sep=";").encode("utf-8-sig"),
                       "predicciones.csv", "text/csv")
    d2.download_button("Descargar resultados (Excel)", a_excel(res), "predicciones.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def tab_modelo(paquete):
    st.subheader("Desempeño del modelo")
    m = paquete["metricas"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R² (prueba)", f"{m['R²']:.3f}")
    c2.metric("MAE", soles(m["MAE (S/)"]))
    c3.metric("RMSE", soles(m["RMSE (S/)"]))
    c4.metric("MAPE", f"{m['MAPE (%)']:.1f}%")
    st.caption(
        f"Random Forest sobre log(precio), con {m['n_train']:,} avisos de entrenamiento y {m['n_test']:,} de prueba. "
        "Variables: zona CAPECO, distrito, tipo, área, dormitorios, baños, estacionamientos y 11 amenidades."
    )

    col_a, col_b = st.columns(2)
    real, pred = paquete["test_real"], paquete["test_pred"]
    fig = px.scatter(x=real, y=pred, opacity=0.6, title="Observado vs. predicho (muestra de prueba)",
                     labels={"x": "Observado (S/)", "y": "Predicho (S/)"})
    lim = [float(min(real.min(), pred.min())), float(max(real.max(), pred.max()))]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Ideal", line=dict(dash="dash")))
    col_a.plotly_chart(fig, width="stretch")

    imp = pd.DataFrame({"variable": paquete["feature_names"], "importancia": paquete["rf"].feature_importances_})
    agrup = {
        "Zona CAPECO": imp[imp.variable.str.startswith("zona_capeco_")].importancia.sum(),
        "Distrito": imp[imp.variable.str.startswith("distrito_")].importancia.sum(),
        "Tipo de inmueble": imp[imp.variable.str.startswith("tipo_inmueble_homologado_")].importancia.sum(),
    }
    for v in COLS_MODELO_NUM:
        agrup[ETIQUETAS_AMENIDADES.get(v, v)] = imp.loc[imp.variable == v, "importancia"].sum()
    ag = pd.DataFrame({"Variable": agrup.keys(), "Importancia": agrup.values()}).sort_values("Importancia")
    fig = px.bar(ag, x="Importancia", y="Variable", orientation="h", title="Importancia de variables (agrupadas)")
    fig.update_layout(height=560)
    col_b.plotly_chart(fig, width="stretch")

    with st.expander("Hiperparámetros seleccionados"):
        st.json(paquete["mejores_params"])


# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Alquileres Lima", page_icon="🏠", layout="wide")
    st.title("🏠 Predicción de precios de alquiler - Lima Metropolitana")
    st.caption("Modelo Random Forest con zonificación CAPECO, características y amenidades de la vivienda.")

    df = _datos()
    paquete = _modelo()

    with st.sidebar:
        st.header("Modelo")
        st.write(f"R² prueba: **{paquete['metricas']['R²']:.3f}**")
        st.write(f"MAE: **{soles(paquete['metricas']['MAE (S/)'])}**")
        if st.button("Reentrenar modelo"):
            with st.spinner("Entrenando..."):
                entrenar_y_guardar()
                st.cache_resource.clear()
            st.rerun()

    t1, t2, t3, t4 = st.tabs(["Exploración", "Predicción individual", "Cargar nueva base", "Modelo"])
    with t1:
        tab_exploracion(df)
    with t2:
        tab_individual(paquete, df)
    with t3:
        tab_masiva(paquete, df)
    with t4:
        tab_modelo(paquete)


if __name__ == "__main__":
    main()
