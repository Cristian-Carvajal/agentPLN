"""Agente analista de datos con lenguaje natural (smolagents)."""

from .agent import INSTRUCCIONES, construir_agente, normalizar_salida
from .db import BaseDatos, ConsultaNoPermitida, validar_sql
from .llm import construir_modelo

__all__ = [
    "BaseDatos",
    "ConsultaNoPermitida",
    "INSTRUCCIONES",
    "construir_agente",
    "construir_modelo",
    "normalizar_salida",
    "validar_sql",
]
