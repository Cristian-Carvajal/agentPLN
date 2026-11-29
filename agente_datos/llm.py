"""Modelo de lenguaje: Gemini (Google AI Studio, nivel gratuito) con LiteLLMModel de smolagents.

Variables de .env:
  GEMINI_API_KEY   clave de Google AI Studio (obligatoria)
  LLM_MODEL_ID     ID del modelo (por defecto gemini/gemini-3.5-flash-lite)
  LLM_RPM          solicitudes por minuto (por defecto 5)
  LLM_TEMPERATURE  temperatura (opcional)
  LLM_REINTENTOS   intentos totales ante errores 429 y 503 (por defecto 5)
  LLM_ESPERA_S     base de espera entre intentos, en segundos (por defecto 10)

Los IDs de modelo cambian: confirma el ID vigente en https://ai.google.dev/gemini-api/docs/models
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

MODELO_POR_DEFECTO = "gemini/gemini-3.5-flash-lite"
# RPM 5: Valor por defecto para 3.5 flash es 15, para 3.6 es 5 (Un valor conservador)
RPM_POR_DEFECTO = 5.0


def construir_modelo(model_id: str | None = None, requests_per_minute: float | None = None):
    """Devuelve un LiteLLMModel de Gemini listo para usar en un agente."""
    model_id = model_id or os.getenv("LLM_MODEL_ID") or MODELO_POR_DEFECTO
    if not model_id.startswith("gemini/"):
        model_id = f"gemini/{model_id}"  # LiteLLM necesita el prefijo para enrutar a Google AI Studio
    clave = os.getenv("GEMINI_API_KEY")
    if not clave:
        raise EnvironmentError("Falta la variable GEMINI_API_KEY en .env")

    rpm_env = os.getenv("LLM_RPM")
    rpm = requests_per_minute or (float(rpm_env) if rpm_env else RPM_POR_DEFECTO)
    extra = {}
    temperatura = os.getenv("LLM_TEMPERATURE")
    if temperatura not in (None, ""):
        extra["temperature"] = float(temperatura)

    from smolagents import LiteLLMModel

    modelo = LiteLLMModel(model_id=model_id, api_key=clave, requests_per_minute=rpm, **extra)
    _configurar_reintentos(modelo)
    return modelo


def es_error_reintentable(e: BaseException) -> bool:
    """429 (límite de tasa, criterio de smolagents) o 503 (servidor saturado, Gemini 'high demand')."""
    from smolagents.models import is_rate_limit_error

    texto = str(e).lower()
    return is_rate_limit_error(e) or "503" in texto or "unavailable" in texto


def _configurar_reintentos(modelo) -> None:
    """smolagents 1.26 solo reintenta errores 429; se reemplaza el controlador para incluir 503.

    Retrying multiplica la base por 2 antes de cada espera: con LLM_ESPERA_S=10, esperas de
    20, 40, 80, 160 s (5 min en el peor caso).
    """
    import logging

    from smolagents.models import logger
    from smolagents.utils import Retrying

    intentos = int(os.getenv("LLM_REINTENTOS") or 5)
    espera = float(os.getenv("LLM_ESPERA_S") or 10)
    modelo.retryer = Retrying(
        max_attempts=max(1, intentos),
        wait_seconds=espera,
        exponential_base=2,
        jitter=False,
        retry_predicate=es_error_reintentable,
        reraise=True,
        before_sleep_logger=(logger, logging.WARNING),  # WARNING: visible en consola sin configurar logging
        after_logger=(logger, logging.WARNING),
    )


def describir_modelo(modelo) -> str:
    return getattr(modelo, "model_id", type(modelo).__name__)
