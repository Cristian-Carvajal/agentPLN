"""Interfaz de línea de comandos.

Ejemplos:
    python -m agente_datos.cli --bd data/demo_tienda.db --pregunta "¿Cuál fue el total vendido en 2025?"
    python -m agente_datos.cli --bd data/demo_tienda.db            # modo interactivo
    python -m agente_datos.cli --modelo gemini/gemini-3.5-flash-lite --tipo tool_calling
"""

from __future__ import annotations

import argparse

from .agent import construir_agente, normalizar_salida
from .db import BaseDatos
from .llm import construir_modelo, describir_modelo


def main():
    ap = argparse.ArgumentParser(description="Agente analista de datos con lenguaje natural (smolagents)")
    ap.add_argument("--bd", default="data/demo_tienda.db", help="Ruta a la base SQLite")
    ap.add_argument("--pregunta", help="Pregunta única; sin este argumento entra en modo interactivo")
    ap.add_argument("--modelo", help="ID del modelo Gemini (por defecto LLM_MODEL_ID o gemini/gemini-3.5-flash-lite)")
    ap.add_argument("--tipo", default="code", choices=["code", "tool_calling"])
    ap.add_argument("--max-pasos", type=int, default=10)
    args = ap.parse_args()

    bd = BaseDatos(args.bd)
    modelo = construir_modelo(args.modelo)
    agente = construir_agente(bd, modelo, tipo=args.tipo, max_steps=args.max_pasos)
    print(f"Modelo: {describir_modelo(modelo)} | agente: {args.tipo} | BD: {args.bd}")

    def responder(pregunta: str):
        salida = normalizar_salida(agente.run(pregunta))
        print("\n=== Respuesta ===\n" + salida["respuesta"])
        if salida["sql"]:
            print("\n=== SQL ===\n" + salida["sql"])
        if salida["grafica"]:
            print("\n=== Gráfica ===\n" + salida["grafica"])
        tokens = agente.monitor.get_total_token_counts()
        print(f"\nTokens: entrada={tokens.input_tokens} salida={tokens.output_tokens}")

    if args.pregunta:
        responder(args.pregunta)
        return
    print("Escribe tu pregunta (o 'salir').")
    while True:
        try:
            pregunta = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if pregunta.lower() in {"salir", "exit", "quit"}:
            break
        if pregunta:
            responder(pregunta)


if __name__ == "__main__":
    main()
