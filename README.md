# ACA 1 — Grupo 5 · DataCo Smart Supply Chain

## Ejecutar en Colab

1. Extraiga este ZIP y suba `ACA1_DataCo.ipynb` a Colab.
2. Descargue `DataCoSupplyChainDataset.csv` desde [Mendeley Data, versión 5](https://doi.org/10.17632/8gx2fvg2k6.5).
3. Ejecute el notebook en orden y suba el CSV cuando lo solicite. La ejecución reproduce las métricas y genera el directorio `artefactos/`.
4. Si desea actualizar los modelos de la interfaz, descargue los dos archivos generados y colóquelos en `artefactos/`.

## Ejecutar Streamlit localmente

Con Python 3.11 o 3.12, abra la carpeta del ZIP y ejecute:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

El paquete incluye los modelos entrenados. Ejecute `python train.py ruta/al/CSV` para volver a entrenar. Publique únicamente código y artefactos, sin el CSV original que incluye campos de clientes.

## Evaluación

Una fila por pedido, exclusión de envíos cancelados, unión de líneas con una dimensión de productos y partición cronológica con siete días de separación entre segmentos. Se presupone que la modalidad, el mercado, el plazo programado y el contenido del pedido están disponibles al momento de predecir. La integración se hace con tablas derivadas de la misma fuente. Una segunda fuente independiente queda sujeta a la guía completa. El alcance corresponde a los pedidos cuyo envío no terminó cancelado.

Random Forest se seleccionó con F1 de validación. Con umbral de 0,50, obtuvo 88,7 % de precisión y 53,9 % de recall en prueba. Clasificar todos los pedidos de prueba como tardíos daría 57,5 % de precisión, 100 % de recall y F1 de 0,731. Por ello, la fortaleza del prototipo a este umbral está en priorizar alertas, con menor cobertura. Aproximadamente 46 % de los retrasos quedaron sin alerta. Antes de uso operativo, debe definirse el costo relativo de omitir un retraso y de generar una alerta falsa.

El CSV usado se obtuvo de una copia pública. Al restaurar los finales de línea CRLF, su SHA-256 coincide con el publicado en el manifiesto de Mendeley. El archivo original no se redistribuye en este paquete.

## Entrega por Cdigital

Subir únicamente el PDF del póster. Incorporar dentro del PDF los enlaces vigentes al notebook, al código, al aplicativo publicado y al video. Verificar que el evaluador pueda abrirlos. Este paquete contiene los componentes técnicos locales.
