"""Entrenamiento cronológico de los tres modelos del ACA 1."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ORDER = "Order Id"
DATE = "order date (DateOrders)"
TARGET = "Late_delivery_risk"
PRODUCT = "Product Card Id"
CATEGORY = "Category Id"
QUANTITY = "Order Item Quantity"
STATUS = "Delivery Status"
CATEGORICAL = ["Market", "Shipping Mode"]
NUMERIC = ["Days for shipment (scheduled)", "unidades", "productos", "categorias"]
FEATURES = CATEGORICAL + NUMERIC


def prepare_orders(path):
    fields = [ORDER, DATE, TARGET, PRODUCT, CATEGORY, QUANTITY, STATUS,
              "Order Item Id", *CATEGORICAL, NUMERIC[0]]
    raw = pd.read_csv(path, encoding="latin1", usecols=fields)
    data = raw.drop_duplicates()
    if data["Order Item Id"].duplicated().any() or data[ORDER].isna().any():
        raise ValueError("Hay líneas con identificador duplicado o sin número de pedido.")
    products = data[[PRODUCT, CATEGORY]].drop_duplicates().dropna()
    if products[PRODUCT].duplicated().any():
        raise ValueError("Un producto tiene varias categorías en la dimensión.")
    data = data.drop(columns=CATEGORY).merge(products, on=PRODUCT, how="left", validate="many_to_one")
    data[DATE] = pd.to_datetime(data[DATE], format="%m/%d/%Y %H:%M", errors="coerce")
    groups = data.groupby(ORDER)
    canceled = groups[STATUS].agg(lambda s: s.eq("Shipping canceled").any())
    stable_fields = [DATE, TARGET, *CATEGORICAL, NUMERIC[0]]
    consistent = groups[stable_fields].nunique(dropna=False).eq(1).all(axis=1)
    orders = groups[stable_fields].first().join(groups.agg(
        unidades=(QUANTITY, lambda s: s.sum(min_count=1)),
        productos=(PRODUCT, "nunique"), categorias=(CATEGORY, "nunique"),
    ))
    bad = ~consistent | orders[DATE].isna() | ~orders[TARGET].isin([0, 1])
    orders = orders.loc[~canceled & ~bad].sort_values(DATE)
    audit = dict(lineas=len(raw), duplicados=len(raw) - len(data), pedidos=len(groups),
                 dimension_productos=len(products), cancelados=int(canceled.sum()),
                 inconsistentes_no_cancelados=int((bad & ~canceled).sum()),
                 pedidos_utiles=len(orders))
    return orders, audit


def evaluate(path, output):
    orders, audit = prepare_orders(path)
    days = orders[DATE].dt.normalize()
    validation_start = days.iloc[int(len(days) * .70)]
    test_start = days.iloc[int(len(days) * .85)]
    # Excluir pedidos cercanos a la frontera para reducir solapamiento del horizonte.
    gap = pd.Timedelta(days=7)
    train = orders[days < validation_start - gap]
    validation = orders[(days >= validation_start) & (days < test_start - gap)]
    test = orders[days >= test_start]
    partitions = {"entrenamiento": train, "validacion": validation, "prueba": test}
    if any(frame[TARGET].nunique() != 2 for frame in partitions.values()):
        raise ValueError("Cada partición debe incluir ambas clases.")
    preprocess = ColumnTransformer([
        ("categoricas", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
        ("numericas", make_pipeline(SimpleImputer(strategy="median"),
                                    StandardScaler()), NUMERIC),
    ])
    models = {
        "Regresión logística": LogisticRegression(max_iter=500),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=14,
                                                 min_samples_leaf=10, n_jobs=2, random_state=42),
        "MLP": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=120, random_state=42),
    }
    results, pipelines = {}, {}
    for name, model in models.items():
        from sklearn.base import clone
        pipeline = make_pipeline(clone(preprocess), model)
        pipeline.fit(train[FEATURES], train[TARGET])
        scores = {}
        for split, frame in (("validacion", validation), ("prueba", test)):
            probabilities = pipeline.predict_proba(frame[FEATURES])[:, 1]
            predicted = probabilities >= .5
            precision, recall, f1, _ = precision_recall_fscore_support(
                frame[TARGET], predicted, average="binary", zero_division=0)
            scores[split] = dict(precision=precision, recall=recall, f1=f1,
                                 average_precision=average_precision_score(frame[TARGET], probabilities),
                                 matriz=confusion_matrix(frame[TARGET], predicted, labels=[0, 1]).tolist())
        results[name] = scores
        pipelines[name] = pipeline
    selected = max(results, key=lambda name: results[name]["validacion"]["f1"])
    report = dict(auditoria=audit, umbral=.5, seleccionado_validacion=selected, modelos=results,
                  particiones={name: dict(n=len(frame), tasa_retraso=float(frame[TARGET].mean()),
                                          inicio=str(frame[DATE].min()), fin=str(frame[DATE].max()))
                               for name, frame in partitions.items()},
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(), sklearn=sklearn.__version__)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metricas.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    joblib.dump(pipelines, output / "modelos.joblib", compress=3)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--salida", type=Path, default=Path("artefactos"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.csv, args.salida), ensure_ascii=False, indent=2))
