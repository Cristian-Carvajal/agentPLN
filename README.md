# Agente analista de datos con lenguaje natural

Proyecto 3 — Agentes de IA (Parte 2). Agente construido con [smolagents](https://huggingface.co/docs/smolagents) que
responde en español preguntas sobre una base de datos SQLite: genera SQL de solo lectura, grafica, describe
tendencias, detecta anomalías y explica el resultado. El LLM es Gemini (Google AI Studio, nivel gratuito).

**Integrantes:** Cristian Carvajal, Julian Carvajal · **Video:** _(enlace)_ · **Informe:** [`notebooks/informe_tecnico.ipynb`](notebooks/informe_tecnico.ipynb) (se ejecuta sin clave de API, salvo la demostración con el LLM)

## Arquitectura

```
Pregunta (CLI / Gradio)
   └─> CodeAgent (smolagents) + Gemini (LiteLLMModel)
          ├─ listar_tablas / describir_tabla   (esquema y perfil de columnas)
          ├─ ejecutar_sql                      (SELECT validado con sqlglot)
          ├─ graficar                          (PNG con matplotlib)
          ├─ analizar_tendencia                (regresión lineal, cambio %)
          ├─ detectar_anomalias                (MAD móvil, MAD, IQR, z-score)
          └─ guardar_reporte                   (Markdown)
                 └─> BaseDatos SQLite en modo solo lectura (+ autorizador + límite de tiempo)
   <── {"respuesta", "sql", "grafica"}
```

## Instalación

Requiere **Python 3.12 o 3.13** (versiones probadas). Con Python 3.10 la instalación falla, porque `pandas==3.0.5`
exige Python 3.11 o superior. En Linux/WSL el intérprete suele llamarse `python3` o `python3.12`. Dentro del entorno
virtual activado, el comando `python` ya existe y los demás comandos de este README funcionan tal cual.

```bash
python3.12 -m venv venv && source venv/bin/activate    # Windows: py -3.12 -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
```

Crea el archivo `.env` en la raíz (está en `.gitignore`; no lo subas a GitHub):

```
GEMINI_API_KEY=tu_clave_de_google_ai_studio
LLM_MODEL_ID=gemini/gemini-3.5-flash-lite
LLM_RPM=5
```

| Variable | Obligatoria | Valor por defecto | Uso |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | sí | — | clave de https://aistudio.google.com |
| `LLM_MODEL_ID` | no | `gemini/gemini-3.5-flash-lite` | modelo Gemini (el argumento `--modelo` tiene prioridad) |
| `LLM_RPM` | no | `5` | solicitudes por minuto |
| `LLM_TEMPERATURE` | no | la del modelo | temperatura |
| `LLM_REINTENTOS` | no | `5` | intentos ante errores 429 y 503 |
| `LLM_ESPERA_S` | no | `10` | base de espera entre intentos (20, 40, 80, 160 s) |

Modelos gratuitos según la [página de precios](https://ai.google.dev/gemini-api/docs/pricing) (2026-11-28):
`gemini/gemini-3.8-flash`, `gemini/gemini-3.6-flash`, `gemini/gemini-3.5-flash-lite`. Los límites RPM/RPD son
por proyecto y se ven en https://aistudio.google.com/rate-limit. Con `gemini/gemini-3.6-flash` se observó que el
modelo a veces no cierra el bloque de código y escribe observaciones inventadas; `limitar_a_un_bloque` lo corrige
(ver `agente_datos/agent.py`).

## Uso

```bash
# CLI
python -m agente_datos.cli --pregunta "¿Cuál fue el total vendido en 2025, en pesos?"
python -m agente_datos.cli --modelo gemini/gemini-3.6-flash --tipo tool_calling   # modo interactivo

# Aplicación web
python app_gradio.py --bd data/demo_tienda.db

# Regenerar la base demo (semilla 42)
python data/construir_bd_demo.py

# Dataset real (ejemplo)
python data/cargar_csv.py incidentes_viales.csv --tabla incidentes --bd data/medellin.db --fechas fecha_incidente
python -m agente_datos.cli --bd data/medellin.db
```

## Evaluación

```bash
python eval/ejecutar_evaluacion.py --oraculo                                 # valida las métricas sin API (100 %)
python eval/ejecutar_evaluacion.py --tipo code --ids q01 q02 q03 --pausa 15  # lote pequeño con Gemini
python eval/ejecutar_evaluacion.py --modelo gemini/gemini-3.8-flash --limite 10 --pausa 15
```

Resultados por pregunta en `eval/resultados/*.jsonl` y resumen acumulado en `eval/resultados/resumen.csv`.
Métricas: EX estricta y relajada, valor en respuesta, rechazo correcto, P/R/F1 de anomalías, pasos, tokens y
segundos.

## Estructura

```
agente_datos/      db.py (solo lectura) · tools.py · agent.py · llm.py · cli.py
app_gradio.py      interfaz web
data/              construir_bd_demo.py · cargar_csv.py · demo_tienda.db · anomalias_inyectadas.json
eval/              preguntas_demo.jsonl · metricas.py · ejecutar_evaluacion.py · resultados/
notebooks/         informe_tecnico.ipynb
outputs/           graficas/ · reportes/   (se crean al ejecutar)
```

## Seguridad y ética (resumen)

- La BD se abre en modo `ro`, con autorizador de SQLite y validación de cada consulta: no se puede escribir.
- `CodeAgent` ejecuta código Python en un ejecutor local con imports restringidos; no es un sandbox completo.
  Para mayor aislamiento usa `executor_type="docker"` o `"e2b"`.
- Cada paso de `CodeAgent` ejecuta un solo bloque de código (`limitar_a_un_bloque`): evita que se ejecuten pasos
  y observaciones que el modelo escribe sin haber visto el resultado.
- Usa solo datos públicos o sintéticos: las preguntas y los resultados se envían a Google, y el nivel gratuito de
  Gemini usa esos datos para mejorar sus productos.
- `demo_tienda.db` es 100 % sintética e incluye un producto con texto de inyección de instrucciones para pruebas.
