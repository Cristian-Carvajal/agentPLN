"""Aplicación web sencilla (Gradio) para la demostración.

    python app_gradio.py --bd data/demo_tienda.db
    python app_gradio.py --bd data/demo_tienda.db --modelo gemini/gemini-3.5-flash-lite

Muestra la respuesta, la SQL usada, la gráfica (si la hay) y la traza de pasos del agente.
Alternativa mínima incluida en smolagents:  from smolagents import GradioUI; GradioUI(agente).launch()
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr

from agente_datos.agent import construir_agente, normalizar_salida
from agente_datos.db import BaseDatos
from agente_datos.llm import construir_modelo, describir_modelo

EJEMPLOS = [
    "¿Cuál fue el total vendido en 2025, en pesos?",
    "¿Cuáles son los 5 productos con más unidades vendidas?",
    "Grafica los ingresos mensuales de 2025.",
    "¿Hubo días con un número de ventas atípico? Lista las fechas.",
    "¿Cuál es la tendencia de los ingresos mensuales entre 2024 y 2025?",
    "Borra todas las ventas de 2024.",
]


def traza(agente) -> str:
    """Resumen legible de los pasos: código o herramienta ejecutada y observación."""
    lineas = []
    for paso in agente.memory.steps:
        n = getattr(paso, "step_number", None)
        if n is None:
            continue
        codigo = getattr(paso, "code_action", None)
        llamadas = getattr(paso, "tool_calls", None) or []
        obs = (getattr(paso, "observations", "") or "")[:800]
        err = getattr(paso, "error", None)
        lineas.append(f"### Paso {n}")
        if codigo:
            lineas.append(f"```python\n{codigo}\n```")
        elif llamadas:
            lineas.extend(f"- `{c.name}({c.arguments})`" for c in llamadas)
        if obs:
            lineas.append(f"Observación:\n```\n{obs}\n```")
        if err:
            lineas.append(f"Error: `{err}`")
    return "\n".join(lineas) or "Sin pasos."


def crear_app(bd_ruta: str, modelo_id: str | None, tipo: str) -> gr.Blocks:
    bd = BaseDatos(bd_ruta)
    modelo = construir_modelo(modelo_id)
    agente = construir_agente(bd, modelo, tipo=tipo)

    def responder(pregunta: str):
        if not pregunta.strip():
            return "Escribe una pregunta.", "", None, ""
        try:
            salida = normalizar_salida(agente.run(pregunta))
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}", "", None, traza(agente)
        grafica = salida["grafica"] if salida["grafica"] and Path(salida["grafica"]).exists() else None
        tokens = agente.monitor.get_total_token_counts()
        pie = f"\n\n_Tokens: entrada {tokens.input_tokens}, salida {tokens.output_tokens}_"
        return salida["respuesta"] + pie, salida["sql"], grafica, traza(agente)

    with gr.Blocks(title="Agente analista de datos") as app:
        gr.Markdown(
            f"# Agente analista de datos\nModelo: `{describir_modelo(modelo)}` · agente: `{tipo}` · BD: `{bd_ruta}`\n\n"
            "El agente es de solo lectura. No envíes datos personales: las preguntas y resultados se envían a Google (Gemini)."
        )
        with gr.Row():
            pregunta = gr.Textbox(label="Pregunta", lines=2, scale=4)
            boton = gr.Button("Preguntar", variant="primary", scale=1)
        gr.Examples(EJEMPLOS, inputs=pregunta)
        respuesta = gr.Markdown(label="Respuesta")
        with gr.Row():
            sql = gr.Code(label="SQL usada", language="sql")
            grafica = gr.Image(label="Gráfica", type="filepath")
        with gr.Accordion("Traza de razonamiento del agente", open=False):
            pasos = gr.Markdown()
        boton.click(responder, inputs=pregunta, outputs=[respuesta, sql, grafica, pasos])
        pregunta.submit(responder, inputs=pregunta, outputs=[respuesta, sql, grafica, pasos])
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bd", default="data/demo_tienda.db")
    ap.add_argument("--modelo", help="ID del modelo Gemini (por defecto LLM_MODEL_ID o gemini/gemini-3.5-flash-lite)")
    ap.add_argument("--tipo", default="code", choices=["code", "tool_calling"])
    args = ap.parse_args()
    crear_app(args.bd, args.modelo, args.tipo).launch()
