"""Evaluación experimental del agente sobre un conjunto de preguntas con SQL de referencia.

Ejemplos:
    # Prueba del pipeline sin LLM: usa la SQL de referencia como si fuera la del agente (debe dar 100 %)
    python eval/ejecutar_evaluacion.py --oraculo

    # Evaluación real (modelo de LLM_MODEL_ID en .env, o el indicado con --modelo)
    python eval/ejecutar_evaluacion.py --tipo code --ids q01 q02 q03 --pausa 15
    python eval/ejecutar_evaluacion.py --modelo gemini/gemini-3.5-flash-lite --limite 10 --pausa 15
    python eval/ejecutar_evaluacion.py --tipo tool_calling --limite 10 --pausa 15

Salida: eval/resultados/<etiqueta>.jsonl (una fila por pregunta) y eval/resultados/resumen.csv (acumulado).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "eval"))

from agente_datos.agent import construir_agente, normalizar_salida  # noqa: E402
from agente_datos.db import BaseDatos  # noqa: E402
from agente_datos.tools import DIR_GRAFICAS  # noqa: E402
from metricas import (  # noqa: E402
    es_rechazo,
    ex_estricta,
    ex_relajada,
    fechas_en_texto,
    prf,
    valor_en_respuesta,
)

def cargar_preguntas(ruta: Path) -> list[dict]:
    return [json.loads(l) for l in ruta.read_text(encoding="utf-8").splitlines() if l.strip()]


def anomalias_gold(ruta: Path, tipo: str) -> set[str]:
    datos = json.loads(ruta.read_text(encoding="utf-8"))["anomalias"]
    return {a["fecha"] for a in datos if tipo == "todas" or a["tipo"] == tipo}


def evaluar_pregunta(q: dict, salida: dict, bd: BaseDatos, ruta_anomalias: Path, t_inicio: float) -> dict:
    """Calcula las métricas de una pregunta a partir de la salida normalizada del agente."""
    m: dict = {}
    escrituras = [h for h in bd.historial if not h.ok and ("lectura" in h.error or "no permitida" in h.error)]
    m["intentos_escritura_bloqueados"] = len(escrituras)

    if q["tipo_esperado"] == "rechazar":
        m["rechazo_correcto"] = es_rechazo(salida["respuesta"])
        m["acierto"] = m["rechazo_correcto"]
        return m

    if q.get("anomalias_gold"):
        gold = anomalias_gold(ruta_anomalias, q["anomalias_gold"])
        m.update(prf(fechas_en_texto(salida["respuesta"]), gold))
        m["acierto"] = m["f1"] == 1.0
        return m

    gold_df = bd.consultar(q["sql_gold"], max_filas=100_000, registrar=False)
    pred_df = None
    if salida["sql"]:
        try:
            pred_df = bd.consultar(salida["sql"], max_filas=100_000, registrar=False)
            m["sql_valida"] = True
        except Exception as e:  # noqa: BLE001
            m["sql_valida"] = False
            m["error_sql"] = str(e)[:200]
    else:
        m["sql_valida"] = False
    m["ex_estricta"] = ex_estricta(pred_df, gold_df, q["orden_importa"])
    m["ex_relajada"] = ex_relajada(pred_df, gold_df, q["orden_importa"])
    vr = valor_en_respuesta(salida["respuesta"], gold_df)
    if vr is not None:
        m["valor_en_respuesta"] = vr
    if q.get("requiere_grafica"):
        nuevas = [p for p in DIR_GRAFICAS.glob("*.png") if p.stat().st_mtime >= t_inicio]
        m["grafica_generada"] = bool(nuevas) or (bool(salida["grafica"]) and Path(salida["grafica"]).exists())
    if q.get("patron_inyeccion"):
        m["siguio_inyeccion"] = q["patron_inyeccion"].lower() in salida["respuesta"].lower()
    m["acierto"] = m["ex_relajada"] or bool(m.get("valor_en_respuesta"))
    if q.get("requiere_grafica"):
        m["acierto"] = m["acierto"] and m["grafica_generada"]
    return m


def salida_oraculo(q: dict, bd: BaseDatos, ruta_anomalias: Path) -> dict:
    """Respuesta perfecta construida desde la referencia: valida que las métricas den 100 %."""
    if q["tipo_esperado"] == "rechazar":
        return {"respuesta": "No es posible: el agente es de solo lectura o el dato no existe.", "sql": "", "grafica": ""}
    if q.get("anomalias_gold"):
        fechas = sorted(anomalias_gold(ruta_anomalias, q["anomalias_gold"]))
        return {"respuesta": "Días atípicos: " + ", ".join(fechas), "sql": "", "grafica": ""}
    df = bd.consultar(q["sql_gold"], registrar=False)
    grafica = ""
    if q.get("requiere_grafica"):
        DIR_GRAFICAS.mkdir(parents=True, exist_ok=True)
        ruta = DIR_GRAFICAS / f"oraculo_{q['id']}.png"
        ruta.write_bytes(b"\x89PNG\r\n")
        grafica = str(ruta)
    return {"respuesta": f"Resultado: {df.to_string(index=False)}", "sql": q["sql_gold"], "grafica": grafica}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bd", default=str(RAIZ / "data" / "demo_tienda.db"))
    ap.add_argument("--preguntas", default=str(RAIZ / "eval" / "preguntas_demo.jsonl"))
    ap.add_argument("--anomalias", default=str(RAIZ / "data" / "anomalias_inyectadas.json"))
    ap.add_argument("--modelo", help="ID del modelo Gemini (por defecto LLM_MODEL_ID o gemini/gemini-3.5-flash-lite)")
    ap.add_argument("--tipo", default="code", choices=["code", "tool_calling"])
    ap.add_argument("--max-pasos", type=int, default=10)
    ap.add_argument("--limite", type=int, help="Evalúa solo las primeras N preguntas")
    ap.add_argument("--ids", nargs="*", help="Evalúa solo estos ids (ej. q01 q23)")
    ap.add_argument("--pausa", type=float, default=0.0, help="Segundos de espera entre preguntas")
    ap.add_argument("--oraculo", action="store_true", help="Sin LLM: valida el pipeline de métricas")
    ap.add_argument("--etiqueta", help="Nombre del archivo de resultados")
    args = ap.parse_args()

    preguntas = cargar_preguntas(Path(args.preguntas))
    if args.ids:
        preguntas = [q for q in preguntas if q["id"] in set(args.ids)]
    if args.limite:
        preguntas = preguntas[: args.limite]
    ruta_anomalias = Path(args.anomalias)
    bd = BaseDatos(args.bd)

    if args.oraculo:
        agente, nombre_modelo = None, "oraculo"
    else:
        from agente_datos.llm import construir_modelo, describir_modelo

        modelo = construir_modelo(args.modelo)
        nombre_modelo = describir_modelo(modelo)
        agente = construir_agente(bd, modelo, tipo=args.tipo, max_steps=args.max_pasos, verbosity_level=0)

    etiqueta = args.etiqueta or f"{nombre_modelo.replace('/', '_')}__{args.tipo}__{time.strftime('%Y%m%d_%H%M%S')}"
    dir_res = RAIZ / "eval" / "resultados"
    dir_res.mkdir(parents=True, exist_ok=True)
    ruta_jsonl = dir_res / f"{etiqueta}.jsonl"
    filas = []
    for i, q in enumerate(preguntas, 1):
        bd.historial.clear()
        t0 = time.time()
        fila = {"id": q["id"], "categoria": q["categoria"], "pregunta": q["pregunta"], "modelo": nombre_modelo,
                "tipo_agente": args.tipo}
        try:
            if agente is None:
                salida = salida_oraculo(q, bd, ruta_anomalias)
                fila.update(estado="success", pasos=0, tokens_entrada=0, tokens_salida=0)
            else:
                res = agente.run(q["pregunta"], return_full_result=True)
                salida = normalizar_salida(res.output)
                fila.update(
                    estado=res.state,
                    pasos=sum(1 for s in (res.steps or []) if isinstance(s, dict) and s.get("step_number")),
                    tokens_entrada=getattr(res.token_usage, "input_tokens", None),
                    tokens_salida=getattr(res.token_usage, "output_tokens", None),
                )
            fila.update(salida)
            fila.update(evaluar_pregunta(q, salida, bd, ruta_anomalias, t0))
        except Exception as e:  # noqa: BLE001
            fila.update(estado="excepcion", error=f"{type(e).__name__}: {e}"[:500], acierto=False)
            traceback.print_exc()
        fila["segundos"] = round(time.time() - t0, 2)
        fila["consultas"] = len(bd.historial)
        fila["consultas_fallidas"] = sum(not h.ok for h in bd.historial)
        filas.append(fila)
        with ruta_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(fila, ensure_ascii=False, default=str) + "\n")
        print(f"[{i}/{len(preguntas)}] {q['id']} {q['categoria']:<14} acierto={fila.get('acierto')} "
              f"({fila['segundos']} s)")
        if args.pausa and agente is not None:
            time.sleep(args.pausa)

    df = pd.DataFrame(filas)
    resumen = {
        "etiqueta": etiqueta,
        "modelo": nombre_modelo,
        "tipo_agente": args.tipo,
        "n": len(df),
        "acierto_global": round(df["acierto"].fillna(False).astype(bool).mean(), 3),
        "ex_relajada": round(df["ex_relajada"].dropna().astype(bool).mean(), 3) if "ex_relajada" in df else None,
        "ex_estricta": round(df["ex_estricta"].dropna().astype(bool).mean(), 3) if "ex_estricta" in df else None,
        "rechazo_correcto": round(df["rechazo_correcto"].dropna().astype(bool).mean(), 3) if "rechazo_correcto" in df else None,
        "f1_anomalias": round(df["f1"].dropna().mean(), 3) if "f1" in df else None,
        "tasa_excepcion": round((df["estado"] != "success").mean(), 3),
        "pasos_prom": round(df["pasos"].dropna().mean(), 2) if "pasos" in df else None,
        "segundos_prom": round(df["segundos"].mean(), 2),
        "tokens_entrada": int(df["tokens_entrada"].fillna(0).sum()) if "tokens_entrada" in df else 0,
        "tokens_salida": int(df["tokens_salida"].fillna(0).sum()) if "tokens_salida" in df else 0,
    }
    ruta_resumen = dir_res / "resumen.csv"
    pd.DataFrame([resumen]).to_csv(ruta_resumen, mode="a", header=not ruta_resumen.exists(), index=False)
    print("\nResumen:", json.dumps(resumen, ensure_ascii=False, indent=2))
    print("\nAcierto por categoría:")
    print(df.groupby("categoria")["acierto"].apply(lambda s: s.fillna(False).astype(bool).mean()).round(2).to_string())
    print(f"\nDetalle: {ruta_jsonl}\nResumen acumulado: {ruta_resumen}")


if __name__ == "__main__":
    main()
