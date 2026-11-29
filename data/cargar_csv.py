"""Carga uno o varios CSV a una base SQLite para usarla con el agente.

Normaliza los nombres de columna (minúsculas, sin tildes, guiones bajos) para que el LLM
escriba SQL sin comillas. Opcionalmente convierte columnas de fecha a formato ISO (AAAA-MM-DD).

Ejemplos:
    python data/cargar_csv.py incidentes_viales.csv --tabla incidentes --bd data/medellin.db
    python data/cargar_csv.py incidentes_viales.csv --tabla incidentes --bd data/medellin.db \
        --fechas fecha_incidente --sep ";" --encoding latin-1
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import unicodedata
from pathlib import Path

import pandas as pd


def normalizar(nombre: str) -> str:
    s = unicodedata.normalize("NFKD", str(nombre)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_").lower()
    return s or "columna"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="Archivo CSV de entrada")
    ap.add_argument("--tabla", required=True, help="Nombre de la tabla destino")
    ap.add_argument("--bd", required=True, help="Ruta de la base SQLite destino")
    ap.add_argument("--sep", default=",")
    ap.add_argument("--encoding", default="utf-8")
    ap.add_argument("--fechas", nargs="*", default=[], help="Columnas (ya normalizadas) a convertir a AAAA-MM-DD")
    ap.add_argument("--reemplazar", action="store_true", help="Reemplaza la tabla si existe")
    args = ap.parse_args()

    df = pd.read_csv(args.csv, sep=args.sep, encoding=args.encoding, low_memory=False)
    df.columns = [normalizar(c) for c in df.columns]
    for col in args.fechas:
        df[col] = pd.to_datetime(df[col], errors="coerce", dayfirst=True).dt.strftime("%Y-%m-%d")
    Path(args.bd).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.bd) as con:
        df.to_sql(normalizar(args.tabla), con, if_exists="replace" if args.reemplazar else "fail", index=False)
    print(f"{len(df)} filas cargadas en {args.bd}:{normalizar(args.tabla)}")
    print("Columnas:", ", ".join(df.columns))


if __name__ == "__main__":
    main()
