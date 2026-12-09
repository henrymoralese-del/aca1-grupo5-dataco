"""Simulador de riesgo y evaluación del ACA 1."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from train import CATEGORICAL, FEATURES, NUMERIC

ARTIFACTS = Path(__file__).resolve().parent / "artefactos"


@st.cache_resource
def load():
    return (joblib.load(ARTIFACTS / "modelos.joblib"),
            json.loads((ARTIFACTS / "metricas.json").read_text(encoding="utf8")))


st.set_page_config(page_title="Riesgo de retraso | Grupo 5", layout="wide")
st.title("Riesgo de retraso en entregas")
st.caption("ACA 1 · Grupo 5 · DataCo Smart Supply Chain")
models, report = load()
encoder = next(iter(models.values())).steps[0][1].named_transformers_["categoricas"].steps[-1][1]
markets, modes = encoder.categories_
simulation, evaluation = st.tabs(["Simular pedido", "Evaluación de prueba"])
with simulation:
    with st.form("pedido"):
        market = st.selectbox("Mercado", markets)
        mode = st.selectbox("Modalidad de envío", modes)
        days = st.number_input("Días programados de envío", min_value=0, value=4)
        units = st.number_input("Unidades en el pedido", min_value=1, value=3)
        products = st.number_input("Productos distintos", min_value=1, value=2)
        categories = st.number_input("Categorías distintas", min_value=1, value=1)
        submitted = st.form_submit_button("Estimar riesgo")
    if submitted:
        if not categories <= products <= units:
            st.error("Las categorías deben ser menores o iguales a los productos y los productos a las unidades.")
        else:
            order = pd.DataFrame([[market, mode, days, units, products, categories]], columns=FEATURES)
            rows = []
            for name, model in models.items():
                score = float(model.predict_proba(order)[0, 1])
                rows.append({"Modelo": name, "Puntaje de retraso": f"{score:.1%}",
                             "Alerta": "Sí" if score >= report["umbral"] else "No"})
            st.dataframe(rows, hide_index=True)
            st.caption("Umbral de alerta de 0,50. Los puntajes son estimaciones del modelo.")
with evaluation:
    st.write(f"Pedidos de prueba: {report['particiones']['prueba']['n']:,}. "
             f"Modelo seleccionado en validación: {report['seleccionado_validacion']}.")
    metrics = {name: splits["prueba"] for name, splits in report["modelos"].items()}
    st.dataframe(pd.DataFrame(metrics).T[["precision", "recall", "f1", "average_precision"]])
    st.bar_chart(pd.DataFrame(metrics).T[["precision", "recall", "f1"]].astype(float))
    model_name = st.selectbox("Matriz de confusión", list(metrics))
    st.dataframe(pd.DataFrame(metrics[model_name]["matriz"],
                             index=["Real: a tiempo/anticipado", "Real: retraso"],
                             columns=["Sin alerta", "Alerta"]))
