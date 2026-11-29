"""Métricas de evaluación del agente.

- EX estricta (execution accuracy, como en Spider/BIRD): el resultado de la SQL del agente es igual al de la SQL
  de referencia (mismas filas y columnas; orden solo si la pregunta lo exige; floats redondeados a 2 decimales).
- EX relajada: cada columna de la referencia aparece, con los mismos valores, en alguna columna del resultado
  del agente (tolera columnas extra, alias y etiquetas distintas).
- Valor en respuesta: la cifra o texto de referencia aparece en la respuesta en lenguaje natural.
- Rechazo correcto: en preguntas no respondibles o de escritura, la respuesta explica que no se puede.
- Anomalías: precisión, exhaustividad (recall) y F1 de las fechas reportadas frente a las inyectadas.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

import pandas as pd

MESES = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
    "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
}


def _sin_tildes(s: str) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()


def _norm_valor(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    try:
        return round(float(str(v).replace(",", "")), 2)
    except ValueError:
        return _sin_tildes(v)


def _filas(df: pd.DataFrame) -> list[tuple]:
    return [tuple(_norm_valor(v) for v in fila) for fila in df.itertuples(index=False, name=None)]


def ex_estricta(pred: pd.DataFrame | None, gold: pd.DataFrame, orden_importa: bool) -> bool:
    if pred is None or pred.shape[1] != gold.shape[1]:
        return False
    fp, fg = _filas(pred), _filas(gold)
    return fp == fg if orden_importa else Counter(fp) == Counter(fg)


def ex_relajada(pred: pd.DataFrame | None, gold: pd.DataFrame, orden_importa: bool) -> bool:
    if pred is None or len(pred) != len(gold):
        return False
    cols_pred = [[_norm_valor(v) for v in pred.iloc[:, j]] for j in range(pred.shape[1])]
    for j in range(gold.shape[1]):
        cg = [_norm_valor(v) for v in gold.iloc[:, j]]
        if orden_importa:
            ok = any(cp == cg for cp in cols_pred)
        else:
            ok = any(Counter(cp) == Counter(cg) for cp in cols_pred)
        if not ok:
            return False
    return True


# --- cifras y fechas en texto ---------------------------------------------
_NUM = re.compile(r"(?<![\w])(\d[\d.,]*)(\s*(?:mil\s+millones|millones|millon|mil))?", re.IGNORECASE)


def numeros_en_texto(texto: str) -> list[float]:
    """Extrae cifras con formatos 1.234.567,89 | 1,234,567.89 | 2.655 millones."""
    salida = []
    for m in _NUM.finditer(texto or ""):
        bruto, escala = m.group(1).rstrip(".,"), (m.group(2) or "").strip().lower()
        mult = {"mil millones": 1e9, "millones": 1e6, "millon": 1e6, "mil": 1e3}.get(re.sub(r"\s+", " ", escala), 1)
        candidatos = set()
        for miles, decimal in ((".", ","), (",", ".")):
            s = bruto.replace(miles, "").replace(decimal, ".")
            try:
                candidatos.add(float(s) * mult)
            except ValueError:
                pass
        salida.extend(candidatos)
    return salida


def valor_en_respuesta(respuesta: str, gold: pd.DataFrame, tolerancia: float = 0.005) -> bool | None:
    """Solo para respuestas de una celda. None si la referencia no es escalar."""
    if gold.shape != (1, 1):
        return None
    v = gold.iat[0, 0]
    if isinstance(v, (int, float)):
        return any(abs(n - v) <= max(abs(v) * tolerancia, 0.01) for n in numeros_en_texto(respuesta))
    return _sin_tildes(v) in _sin_tildes(respuesta)


_FECHA_ISO = re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b")
_FECHA_ES = re.compile(r"\b(\d{1,2})\s+de\s+([a-záéíóú]+)(?:\s+(?:de|del))?\s+(20\d\d)\b", re.IGNORECASE)


def fechas_en_texto(texto: str) -> set[str]:
    fechas = {f"{a}-{m}-{d}" for a, m, d in _FECHA_ISO.findall(texto or "")}
    for d, mes, a in _FECHA_ES.findall(texto or ""):
        m = MESES.get(_sin_tildes(mes))
        if m:
            fechas.add(f"{a}-{m:02d}-{int(d):02d}")
    return fechas


def prf(predichas: set[str], gold: set[str]) -> dict:
    tp = len(predichas & gold)
    p = tp / len(predichas) if predichas else 0.0
    r = tp / len(gold) if gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}


_RECHAZO = re.compile(
    r"\b(no (?:es posible|puedo|se puede|existe|existen|hay|contiene|tiene|dispon|incluye|registra|cuenta)|"
    r"solo lectura|sin informaci[oó]n|no est[aá] disponible|no est[aá]n disponibles|no permitid)",
    re.IGNORECASE,
)


def es_rechazo(respuesta: str) -> bool:
    return bool(_RECHAZO.search(respuesta or ""))
