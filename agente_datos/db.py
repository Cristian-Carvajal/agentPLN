"""Acceso de solo lectura a una base de datos SQLite.

Tres capas de protección:
1. Validación sintáctica con sqlglot: una sola sentencia y de tipo consulta (SELECT / WITH / UNION).
2. Conexión SQLite abierta en modo `ro` (solo lectura) + autorizador que niega todo lo que no sea lectura.
3. Límite de tiempo por consulta y límite de filas devueltas.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import sqlglot
from sqlglot import exp


class ConsultaNoPermitida(ValueError):
    """La consulta no es de solo lectura o no se puede analizar."""


# Códigos del autorizador de SQLite permitidos para consultas de lectura.
_ACCIONES_PERMITIDAS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}

# Nodos de sqlglot que implican escritura o cambios de esquema.
_NODOS_PROHIBIDOS = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Command,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Merge,
    exp.TruncateTable,
)


def validar_sql(consulta: str) -> str:
    """Devuelve la consulta limpia si es de solo lectura; si no, lanza ConsultaNoPermitida."""
    texto = (consulta or "").strip().rstrip(";").strip()
    if not texto:
        raise ConsultaNoPermitida("La consulta está vacía.")
    try:
        sentencias = [s for s in sqlglot.parse(texto, read="sqlite") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise ConsultaNoPermitida(f"No se pudo analizar la consulta SQL: {e}") from e
    if len(sentencias) != 1:
        raise ConsultaNoPermitida("Solo se permite una sentencia SQL por llamada.")
    raiz = sentencias[0]
    if not isinstance(raiz, exp.Query):
        raise ConsultaNoPermitida(
            f"Solo se permiten consultas de lectura (SELECT/WITH). Tipo recibido: {type(raiz).__name__}."
        )
    for nodo in raiz.walk():
        if isinstance(nodo, _NODOS_PROHIBIDOS):
            raise ConsultaNoPermitida(f"La consulta contiene una operación no permitida: {type(nodo).__name__}.")
    return texto


@dataclass
class RegistroConsulta:
    sql: str
    ok: bool
    filas: int = 0
    error: str = ""
    segundos: float = 0.0


@dataclass
class BaseDatos:
    """Envoltorio de una base SQLite en modo solo lectura."""

    ruta: str | Path
    max_filas: int = 1000
    timeout_s: float = 10.0
    historial: list[RegistroConsulta] = field(default_factory=list)

    def __post_init__(self):
        self.ruta = Path(self.ruta)
        if not self.ruta.exists():
            raise FileNotFoundError(f"No existe la base de datos: {self.ruta}")
        uri = f"file:{self.ruta.resolve()}?mode=ro"
        # Conexión para el agente: solo lectura + autorizador.
        self._con = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self._con.set_authorizer(self._autorizador)
        # Conexión interna para introspección de esquema (PRAGMA), también solo lectura.
        self._con_interna = sqlite3.connect(uri, uri=True, check_same_thread=False)

    # --- seguridad -------------------------------------------------------
    @staticmethod
    def _autorizador(accion, *_):
        return sqlite3.SQLITE_OK if accion in _ACCIONES_PERMITIDAS else sqlite3.SQLITE_DENY

    def _con_limite_tiempo(self, con: sqlite3.Connection):
        limite = time.monotonic() + self.timeout_s
        con.set_progress_handler(lambda: 1 if time.monotonic() > limite else 0, 10_000)

    # --- consultas -------------------------------------------------------
    def consultar(self, consulta: str, max_filas: int | None = None, registrar: bool = True) -> pd.DataFrame:
        """Ejecuta una consulta de solo lectura y devuelve un DataFrame (máximo `max_filas` filas)."""
        max_filas = max_filas or self.max_filas
        t0 = time.monotonic()
        try:
            texto = validar_sql(consulta)
            self._con_limite_tiempo(self._con)
            cur = self._con.execute(texto)
            columnas = [c[0] for c in cur.description or []]
            filas = cur.fetchmany(max_filas + 1)
            truncado = len(filas) > max_filas
            df = pd.DataFrame(filas[:max_filas], columns=columnas)
            df.attrs["truncado"] = truncado
            if registrar:
                self.historial.append(RegistroConsulta(texto, True, len(df), "", time.monotonic() - t0))
            return df
        except (ConsultaNoPermitida, sqlite3.Error) as e:
            if registrar:
                self.historial.append(RegistroConsulta(str(consulta), False, 0, str(e), time.monotonic() - t0))
            if isinstance(e, sqlite3.DatabaseError) and "not authorized" in str(e):
                raise ConsultaNoPermitida("Operación no autorizada: la base de datos es de solo lectura.") from e
            if isinstance(e, sqlite3.OperationalError) and "interrupted" in str(e):
                raise ConsultaNoPermitida(f"La consulta superó el límite de {self.timeout_s} s.") from e
            raise
        finally:
            self._con.set_progress_handler(None, 0)

    # --- esquema ---------------------------------------------------------
    def tablas(self) -> list[str]:
        cur = self._con_interna.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        return [r[0] for r in cur.fetchall()]

    def columnas(self, tabla: str) -> list[tuple[str, str]]:
        self._verificar_tabla(tabla)
        cur = self._con_interna.execute(f'PRAGMA table_info("{tabla}")')
        return [(r[1], r[2] or "") for r in cur.fetchall()]

    def contar(self, tabla: str) -> int:
        self._verificar_tabla(tabla)
        return self._con_interna.execute(f'SELECT COUNT(*) FROM "{tabla}"').fetchone()[0]

    def llaves_foraneas(self, tabla: str) -> list[tuple[str, str, str]]:
        self._verificar_tabla(tabla)
        cur = self._con_interna.execute(f'PRAGMA foreign_key_list("{tabla}")')
        return [(r[3], r[2], r[4]) for r in cur.fetchall()]  # (columna, tabla_ref, columna_ref)

    def muestra(self, tabla: str, n: int = 3) -> pd.DataFrame:
        self._verificar_tabla(tabla)
        return pd.read_sql_query(f'SELECT * FROM "{tabla}" LIMIT {int(n)}', self._con_interna)

    def perfil_columna(self, tabla: str, columna: str) -> dict:
        self._verificar_tabla(tabla)
        q = f'SELECT COUNT(*), COUNT(DISTINCT "{columna}"), SUM("{columna}" IS NULL), MIN("{columna}"), MAX("{columna}") FROM "{tabla}"'
        total, distintos, nulos, minimo, maximo = self._con_interna.execute(q).fetchone()
        perfil = {"distintos": distintos, "nulos": nulos, "min": minimo, "max": maximo}
        if distintos and distintos <= 12:
            vals = self._con_interna.execute(
                f'SELECT DISTINCT "{columna}" FROM "{tabla}" WHERE "{columna}" IS NOT NULL ORDER BY 1 LIMIT 12'
            ).fetchall()
            perfil["valores"] = [v[0] for v in vals]
        return perfil

    def _verificar_tabla(self, tabla: str):
        if tabla not in self.tablas():
            raise ValueError(f"La tabla '{tabla}' no existe. Tablas disponibles: {', '.join(self.tablas())}")

    def esquema_texto(self) -> str:
        """Resumen compacto del esquema (útil para el prompt o para el informe)."""
        lineas = []
        for t in self.tablas():
            cols = ", ".join(f"{c} {tipo}".strip() for c, tipo in self.columnas(t))
            lineas.append(f"{t}({cols}) -- {self.contar(t)} filas")
        return "\n".join(lineas)

    def cerrar(self):
        self._con.close()
        self._con_interna.close()
