"""Módulo de persistencia relacional para Zeia Energy AI.

Soporta SQLite por defecto (`data/zeia.db`) y es compatible con PostgreSQL en producción
mediante la variable de entorno `DATABASE_URL` (`postgresql://...` o `postgres://...`).

Tablas principales:
- `consumo_mensual`  : Resumen mes a mes por tablero (kWh, costo USD/PEN, pico kW, horas fantasma).
- `anomalias`        : Eventos anómalos detectados por IsolationForest (fecha, hora, tablero, tipo, kW, USD, descripción).
- `nodos_unifilar`   : Jerarquía eléctrica del diagrama unifilar y puntos principales de medición.
- `boletas`          : Histórico de recibos eléctricos (mes, año, monto total, tarifa kWh, multa reactiva).
- `proyecciones`     : Proyección mensual (ej. septiembre) por tablero y total con método y variación %.
- `historial_chat`   : Memoria conversacional persistente por `session_id` (roles `user` / `model`).
- `series_horarias`  : Telemetría horaria normalizada para `/series-tiempo` sin depender de CSV/Parquet.
- `reportes_json`    : Vistas consolidadas (`diagnostico`, `mapa_calor`, `tarifa`) servidas desde la BD.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

DEFAULT_DB_PATH = BASE_DIR / "data" / "zeia.db"

MESES_ES = {
    1: "Enero",
    2: "Febrero",
    3: "Marzo",
    4: "Abril",
    5: "Mayo",
    6: "Junio",
    7: "Julio",
    8: "Agosto",
    9: "Septiembre",
    10: "Octubre",
    11: "Noviembre",
    12: "Diciembre",
}


def get_database_url() -> str:
    """Devuelve `DATABASE_URL` si está definida o la ruta SQLite local `data/zeia.db`."""
    env_url = (os.getenv("DATABASE_URL") or "").strip()
    if env_url:
        return env_url
    return f"sqlite:///{DEFAULT_DB_PATH}"


def is_postgres(db_url: str | None = None) -> bool:
    url = db_url or get_database_url()
    return url.startswith("postgresql://") or url.startswith("postgres://")


def resolve_sqlite_path(db_path: str | Path | None = None) -> Path:
    """Resuelve la ruta física del archivo SQLite."""
    if db_path is not None:
        return Path(db_path)
    url = get_database_url()
    if url.startswith("sqlite:///"):
        raw = url[len("sqlite:///") :]
        p = Path(raw)
        return p if p.is_absolute() else (BASE_DIR / p)
    return DEFAULT_DB_PATH


def _adapt_sql(sql: str, pg: bool) -> str:
    """Adapta placeholders `?` de SQLite a `%s` cuando se usa PostgreSQL."""
    if not pg:
        return sql
    return sql.replace("?", "%s")


class DBConnection:
    """Wrapper uniforme sobre sqlite3 y PostgreSQL (psycopg / psycopg2)."""

    def __init__(self, conn: Any, pg: bool = False) -> None:
        self._conn = conn
        self.pg = pg

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> Any:
        q = _adapt_sql(sql, self.pg)
        if self.pg:
            cur = self._conn.cursor()
            cur.execute(q, params)
            return cur
        return self._conn.execute(q, params)

    def executemany(self, sql: str, seq_of_params: list[tuple[Any, ...]]) -> Any:
        q = _adapt_sql(sql, self.pg)
        if self.pg:
            cur = self._conn.cursor()
            cur.executemany(q, seq_of_params)
            return cur
        return self._conn.executemany(q, seq_of_params)

    def fetchall_dicts(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> list[dict[str, Any]]:
        cur = self.execute(sql, params)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
        if self.pg:
            cur.close()
        return [dict(zip(cols, row)) for row in rows]

    def fetchone_dict(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> dict[str, Any] | None:
        cur = self.execute(sql, params)
        cols = [d[0] for d in cur.description] if cur.description else []
        row = cur.fetchone()
        if self.pg:
            cur.close()
        return dict(zip(cols, row)) if row is not None else None

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


@contextmanager
def get_connection(db_path: str | Path | None = None) -> Iterator[DBConnection]:
    """Abre una conexión transaccional a SQLite (por defecto) o PostgreSQL (`DATABASE_URL`)."""
    use_pg = db_path is None and is_postgres()
    if use_pg:
        db_url = get_database_url()
        if db_url.startswith("postgres://"):
            db_url = "postgresql://" + db_url[len("postgres://") :]
        raw_conn = None
        try:
            import psycopg  # type: ignore

            raw_conn = psycopg.connect(db_url)
        except ImportError:
            import psycopg2  # type: ignore

            raw_conn = psycopg2.connect(db_url)
        conn = DBConnection(raw_conn, pg=True)
    else:
        path = resolve_sqlite_path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw_conn = sqlite3.connect(str(path), timeout=30.0, check_same_thread=False)
        raw_conn.execute("PRAGMA journal_mode=WAL;")
        raw_conn.execute("PRAGMA synchronous=NORMAL;")
        raw_conn.execute("PRAGMA foreign_keys=ON;")
        conn = DBConnection(raw_conn, pg=False)

    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> None:
    """Inicializa el esquema relacional completo en SQLite o PostgreSQL."""
    with get_connection(db_path) as conn:
        pk = "SERIAL PRIMARY KEY" if conn.pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
        bool_type = "BOOLEAN" if conn.pg else "INTEGER"

        ddl_statements = [
            f"""
            CREATE TABLE IF NOT EXISTS consumo_mensual (
                id {pk},
                mes INTEGER NOT NULL,
                anio INTEGER NOT NULL,
                tablero TEXT NOT NULL,
                kwh_total REAL NOT NULL DEFAULT 0.0,
                costo_usd REAL NOT NULL DEFAULT 0.0,
                costo_pen REAL NOT NULL DEFAULT 0.0,
                pico_max_kw REAL NOT NULL DEFAULT 0.0,
                horas_fantasma INTEGER NOT NULL DEFAULT 0,
                factor_potencia REAL,
                variacion_pct REAL,
                motivo_variacion TEXT
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS anomalias (
                id {pk},
                fecha TEXT NOT NULL,
                hora INTEGER NOT NULL,
                tablero TEXT NOT NULL,
                sensor TEXT,
                tipo_anomalia TEXT NOT NULL,
                valor_kw REAL NOT NULL DEFAULT 0.0,
                valor_esperado_kw REAL,
                costo_estimado_usd REAL NOT NULL DEFAULT 0.0,
                es_hora_punta {bool_type} NOT NULL DEFAULT 0,
                es_alimentador_principal {bool_type} NOT NULL DEFAULT 0,
                descripcion TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS nodos_unifilar (
                id {pk},
                id_nodo TEXT NOT NULL UNIQUE,
                nombre_tablero TEXT NOT NULL,
                nombre_amigable TEXT,
                nivel_jerarquia INTEGER NOT NULL DEFAULT 0,
                nodo_padre TEXT,
                es_punto_medicion_principal {bool_type} NOT NULL DEFAULT 0,
                potencia_kw REAL NOT NULL DEFAULT 0.0,
                carga_instalada_kw REAL,
                maxima_demanda_kw REAL,
                tiene_telemetria {bool_type} NOT NULL DEFAULT 1,
                descripcion_plano TEXT,
                circuitos_json TEXT,
                tipo_nodo TEXT,
                medidor_asociado TEXT,
                consumo_mensual_kwh REAL DEFAULT 0.0,
                costo_estimado_usd REAL DEFAULT 0.0,
                factor_potencia REAL,
                estado TEXT,
                etiqueta_plano TEXT
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS boletas (
                id {pk},
                mes INTEGER NOT NULL,
                anio INTEGER NOT NULL,
                periodo TEXT,
                cliente TEXT,
                punto_suministro TEXT,
                proveedor TEXT,
                monto_total REAL NOT NULL DEFAULT 0.0,
                monto_usd REAL DEFAULT 0.0,
                monto_pen REAL DEFAULT 0.0,
                tarifa_kwh REAL NOT NULL DEFAULT 0.0,
                precio_energia_usd_mwh REAL,
                energia_mwh REAL,
                demanda_max_hp_kw REAL,
                demanda_coincidente_kw REAL,
                energia_reactiva_multa REAL NOT NULL DEFAULT 0.0,
                energia_reactiva_multa_usd REAL DEFAULT 0.0,
                archivo TEXT
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS proyecciones (
                id {pk},
                mes_objetivo TEXT NOT NULL,
                tablero TEXT NOT NULL,
                kwh_proyectado REAL NOT NULL DEFAULT 0.0,
                costo_proyectado_usd REAL NOT NULL DEFAULT 0.0,
                costo_proyectado_pen REAL DEFAULT 0.0,
                metodo_calculo TEXT NOT NULL,
                variacion_pct REAL NOT NULL DEFAULT 0.0,
                kwh_mes_referencia REAL,
                mes_referencia TEXT,
                explicacion TEXT
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS historial_chat (
                id {pk},
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS series_horarias (
                id {pk},
                fecha_hora TEXT NOT NULL,
                tablero TEXT NOT NULL,
                sensor TEXT NOT NULL,
                dispositivo TEXT,
                consumo_kwh REAL NOT NULL DEFAULT 0.0,
                potencia_kw_promedio REAL NOT NULL DEFAULT 0.0,
                potencia_kw_max REAL NOT NULL DEFAULT 0.0,
                potencia_kw_min REAL DEFAULT 0.0,
                potencia_reactiva_kvar_promedio REAL,
                voltaje_promedio_v REAL,
                corriente_promedio_a REAL,
                factor_potencia_estimado REAL,
                anio INTEGER NOT NULL,
                mes INTEGER NOT NULL,
                dia_semana INTEGER NOT NULL,
                hora INTEGER NOT NULL,
                es_fin_de_semana {bool_type} NOT NULL DEFAULT 0,
                es_hora_punta {bool_type} NOT NULL DEFAULT 0,
                es_nocturno {bool_type} NOT NULL DEFAULT 0
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS reportes_json (
                clave TEXT PRIMARY KEY,
                contenido_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS telemetria_vivo (
                id {pk},
                sensor_id TEXT NOT NULL,
                tablero TEXT,
                timestamp TEXT NOT NULL,
                kw REAL NOT NULL,
                fp REAL,
                es_anomalia {bool_type} NOT NULL DEFAULT 0,
                tipo_anomalia TEXT,
                detalle TEXT
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_telemetria_vivo_ts ON telemetria_vivo (id DESC, sensor_id)",
            "CREATE INDEX IF NOT EXISTS idx_consumo_mensual_ym ON consumo_mensual (anio, mes, tablero)",
            "CREATE INDEX IF NOT EXISTS idx_anomalias_fecha ON anomalias (fecha, tablero, tipo_anomalia)",
            "CREATE INDEX IF NOT EXISTS idx_nodos_unifilar_nivel ON nodos_unifilar (nivel_jerarquia, es_punto_medicion_principal)",
            "CREATE INDEX IF NOT EXISTS idx_boletas_ym ON boletas (anio, mes)",
            "CREATE INDEX IF NOT EXISTS idx_proyecciones_mes ON proyecciones (mes_objetivo, tablero)",
            "CREATE INDEX IF NOT EXISTS idx_historial_chat_sess ON historial_chat (session_id, id)",
            "CREATE INDEX IF NOT EXISTS idx_series_tab_sen_dt ON series_horarias (tablero, sensor, fecha_hora)",
            "CREATE INDEX IF NOT EXISTS idx_series_dt ON series_horarias (fecha_hora)",
        ]

        for stmt in ddl_statements:
            conn.execute(stmt)

        # Migración segura de columnas nuevas en `nodos_unifilar` si la BD ya existía
        extra_cols = [
            ("carga_instalada_kw", "REAL"),
            ("maxima_demanda_kw", "REAL"),
            ("tiene_telemetria", f"{bool_type} NOT NULL DEFAULT 1"),
            ("descripcion_plano", "TEXT"),
            ("circuitos_json", "TEXT"),
        ]
        if conn.pg:
            for col_name, col_def in extra_cols:
                conn.execute(f"ALTER TABLE nodos_unifilar ADD COLUMN IF NOT EXISTS {col_name} {col_def}")
        else:
            existing = {r["name"] for r in conn.fetchall_dicts("PRAGMA table_info(nodos_unifilar)")}
            for col_name, col_def in extra_cols:
                if col_name not in existing:
                    conn.execute(f"ALTER TABLE nodos_unifilar ADD COLUMN {col_name} {col_def}")


# =============================================================================
# OPERACIONES DE ESCRITURA (PIPELINE -> zeia.db)
# =============================================================================
def save_series_horarias(rows: list[tuple[Any, ...]], db_path: str | Path | None = None) -> int:
    """Reemplaza el contenido de `series_horarias` con la telemetría horaria normalizada."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM series_horarias")
        if rows:
            conn.executemany(
                """
                INSERT INTO series_horarias (
                    fecha_hora, tablero, sensor, dispositivo,
                    consumo_kwh, potencia_kw_promedio, potencia_kw_max, potencia_kw_min,
                    potencia_reactiva_kvar_promedio, voltaje_promedio_v, corriente_promedio_a,
                    factor_potencia_estimado, anio, mes, dia_semana, hora,
                    es_fin_de_semana, es_hora_punta, es_nocturno
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
    return len(rows)


def save_boletas(records: list[dict[str, Any]], db_path: str | Path | None = None) -> int:
    """Reemplaza el contenido de la tabla `boletas`."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM boletas")
        params = [
            (
                int(r["mes"]),
                int(r["anio"]),
                r.get("periodo"),
                r.get("cliente"),
                r.get("punto_suministro"),
                r.get("proveedor"),
                float(r.get("monto_total") or 0.0),
                float(r.get("monto_usd") or 0.0),
                float(r.get("monto_pen") or 0.0),
                float(r.get("tarifa_kwh") or 0.0),
                r.get("precio_energia_usd_mwh"),
                r.get("energia_mwh"),
                r.get("demanda_max_hp_kw"),
                r.get("demanda_coincidente_kw"),
                float(r.get("energia_reactiva_multa") or 0.0),
                float(r.get("energia_reactiva_multa_usd") or 0.0),
                r.get("archivo"),
            )
            for r in records
            if r.get("mes") is not None and r.get("anio") is not None
        ]
        if params:
            conn.executemany(
                """
                INSERT INTO boletas (
                    mes, anio, periodo, cliente, punto_suministro, proveedor,
                    monto_total, monto_usd, monto_pen, tarifa_kwh, precio_energia_usd_mwh,
                    energia_mwh, demanda_max_hp_kw, demanda_coincidente_kw,
                    energia_reactiva_multa, energia_reactiva_multa_usd, archivo
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )
    return len(params)


def save_consumo_mensual(records: list[dict[str, Any]], db_path: str | Path | None = None) -> int:
    """Reemplaza el contenido de `consumo_mensual`."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM consumo_mensual")
        params = [
            (
                int(r["mes"]),
                int(r["anio"]),
                str(r["tablero"]),
                float(r.get("kwh_total") or 0.0),
                float(r.get("costo_usd") or 0.0),
                float(r.get("costo_pen") or 0.0),
                float(r.get("pico_max_kw") or 0.0),
                int(r.get("horas_fantasma") or 0),
                r.get("factor_potencia"),
                r.get("variacion_pct"),
                r.get("motivo_variacion"),
            )
            for r in records
        ]
        if params:
            conn.executemany(
                """
                INSERT INTO consumo_mensual (
                    mes, anio, tablero, kwh_total, costo_usd, costo_pen,
                    pico_max_kw, horas_fantasma, factor_potencia, variacion_pct, motivo_variacion
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )
    return len(params)


def save_anomalias(records: list[dict[str, Any]], db_path: str | Path | None = None) -> int:
    """Reemplaza el contenido de `anomalias`."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM anomalias")
        params = [
            (
                str(r["fecha"]),
                int(r["hora"]),
                str(r["tablero"]),
                r.get("sensor"),
                str(r["tipo_anomalia"]),
                float(r.get("valor_kw") or 0.0),
                r.get("valor_esperado_kw"),
                float(r.get("costo_estimado_usd") or 0.0),
                bool(r.get("es_hora_punta")) if conn.pg else int(bool(r.get("es_hora_punta"))),
                bool(r.get("es_alimentador_principal")) if conn.pg else int(bool(r.get("es_alimentador_principal"))),
                str(r.get("descripcion") or ""),
            )
            for r in records
        ]
        if params:
            conn.executemany(
                """
                INSERT INTO anomalias (
                    fecha, hora, tablero, sensor, tipo_anomalia, valor_kw,
                    valor_esperado_kw, costo_estimado_usd, es_hora_punta,
                    es_alimentador_principal, descripcion
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )
    return len(params)


def save_nodos_unifilar(records: list[dict[str, Any]], db_path: str | Path | None = None) -> int:
    """Reemplaza el contenido de `nodos_unifilar` incluyendo C.I. (kW), M.D. (kW) y circuitos Nivel 3."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM nodos_unifilar")
        params = [
            (
                str(r["id_nodo"]),
                str(r["nombre_tablero"]),
                r.get("nombre_amigable"),
                int(r.get("nivel_jerarquia") or 0),
                r.get("nodo_padre"),
                bool(r.get("es_punto_medicion_principal"))
                if conn.pg
                else int(bool(r.get("es_punto_medicion_principal"))),
                float(r.get("potencia_kw") or 0.0),
                r.get("carga_instalada_kw"),
                r.get("maxima_demanda_kw"),
                bool(r.get("tiene_telemetria", True))
                if conn.pg
                else int(bool(r.get("tiene_telemetria", True))),
                r.get("descripcion_plano"),
                json.dumps(r.get("circuitos") or [], ensure_ascii=False),
                r.get("tipo_nodo"),
                r.get("medidor_asociado"),
                float(r.get("consumo_mensual_kwh") or 0.0),
                float(r.get("costo_estimado_usd") or 0.0),
                r.get("factor_potencia"),
                r.get("estado"),
                r.get("etiqueta_plano"),
            )
            for r in records
        ]
        if params:
            conn.executemany(
                """
                INSERT INTO nodos_unifilar (
                    id_nodo, nombre_tablero, nombre_amigable, nivel_jerarquia, nodo_padre,
                    es_punto_medicion_principal, potencia_kw, carga_instalada_kw, maxima_demanda_kw,
                    tiene_telemetria, descripcion_plano, circuitos_json,
                    tipo_nodo, medidor_asociado,
                    consumo_mensual_kwh, costo_estimado_usd, factor_potencia, estado, etiqueta_plano
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )
    return len(params)


def save_proyecciones(records: list[dict[str, Any]], db_path: str | Path | None = None) -> int:
    """Reemplaza el contenido de `proyecciones`."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM proyecciones")
        params = [
            (
                str(r["mes_objetivo"]),
                str(r["tablero"]),
                float(r.get("kwh_proyectado") or 0.0),
                float(r.get("costo_proyectado_usd") or 0.0),
                float(r.get("costo_proyectado_pen") or 0.0),
                str(r.get("metodo_calculo") or "Regresión lineal + tendencia estacional"),
                float(r.get("variacion_pct") or 0.0),
                r.get("kwh_mes_referencia"),
                r.get("mes_referencia"),
                r.get("explicacion"),
            )
            for r in records
        ]
        if params:
            conn.executemany(
                """
                INSERT INTO proyecciones (
                    mes_objetivo, tablero, kwh_proyectado, costo_proyectado_usd,
                    costo_proyectado_pen, metodo_calculo, variacion_pct,
                    kwh_mes_referencia, mes_referencia, explicacion
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )
    return len(params)


def save_report_json(clave: str, payload: dict[str, Any], db_path: str | Path | None = None) -> None:
    """Guarda o actualiza un documento JSON consolidado en `reportes_json`."""
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    raw = json.dumps(payload, ensure_ascii=False)
    with get_connection(db_path) as conn:
        if conn.pg:
            conn.execute(
                """
                INSERT INTO reportes_json (clave, contenido_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT (clave) DO UPDATE
                SET contenido_json = EXCLUDED.contenido_json, updated_at = EXCLUDED.updated_at
                """,
                (clave, raw, now),
            )
        else:
            conn.execute(
                """
                INSERT OR REPLACE INTO reportes_json (clave, contenido_json, updated_at)
                VALUES (?, ?, ?)
                """,
                (clave, raw, now),
            )


def get_report_json(clave: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Lee un documento JSON consolidado desde `reportes_json` en `zeia.db`."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.fetchone_dict("SELECT contenido_json FROM reportes_json WHERE clave = ?", (clave,))
    if not row:
        return None
    try:
        return json.loads(row["contenido_json"])
    except Exception:
        return None


# =============================================================================
# HISTORIAL DE CHAT PERSISTENTE (session_id)
# =============================================================================
def append_chat_message(
    session_id: str,
    role: str,
    content: str,
    db_path: str | Path | None = None,
) -> None:
    """Persiste un mensaje de chat en `historial_chat`."""
    init_db(db_path)
    role_norm = "user" if role == "user" else "model"
    now = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO historial_chat (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (session_id, role_norm, content, now),
        )


def get_chat_history(
    session_id: str,
    limit: int = 10,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Recupera los últimos `limit` mensajes de una sesión en orden cronológico."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.fetchall_dicts(
            """
            SELECT id, session_id, role, content, timestamp
            FROM historial_chat
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit),
        )
    rows.reverse()
    return rows


def clear_chat_session(session_id: str, db_path: str | Path | None = None) -> int:
    """Elimina el historial de una sesión específica."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM historial_chat WHERE session_id = ?", (session_id,))
        deleted = cur.rowcount if cur.rowcount is not None else 0
        if conn.pg:
            cur.close()
    return int(deleted)


# =============================================================================
# CONSULTAS ANALÍTICAS Y CONTEXTO ESTRUCTURADO PARA GEMINI
# =============================================================================
def get_table_counts(db_path: str | Path | None = None) -> dict[str, int]:
    """Devuelve el número de registros por tabla en `zeia.db`."""
    init_db(db_path)
    tables = (
        "consumo_mensual",
        "anomalias",
        "nodos_unifilar",
        "boletas",
        "proyecciones",
        "historial_chat",
        "series_horarias",
        "telemetria_vivo",
        "reportes_json",
    )
    counts: dict[str, int] = {}
    with get_connection(db_path) as conn:
        for tbl in tables:
            row = conn.fetchone_dict(f"SELECT COUNT(*) AS cnt FROM {tbl}")
            counts[tbl] = int(row["cnt"]) if row else 0
    return counts


def query_series_horarias(
    tablero: str | None = None,
    sensor: str | None = None,
    fecha_inicio: str | None = None,
    fecha_fin: str | None = None,
    ultimos_dias: int | None = None,
    agregacion: str = "horaria",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Consulta `series_horarias` directamente desde `zeia.db` para GET /series-tiempo."""
    init_db(db_path)

    clauses: list[str] = []
    params: list[Any] = []

    if tablero:
        clauses.append("tablero = ?")
        params.append(tablero)
    if sensor:
        clauses.append("sensor = ?")
        params.append(sensor)
    if fecha_inicio:
        clauses.append("fecha_hora >= ?")
        params.append(fecha_inicio if len(fecha_inicio) > 10 else f"{fecha_inicio}T00:00:00")
    if fecha_fin:
        clauses.append("fecha_hora <= ?")
        params.append(fecha_fin if len(fecha_fin) > 10 else f"{fecha_fin}T23:59:59")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with get_connection(db_path) as conn:
        if ultimos_dias is not None and ultimos_dias > 0:
            max_row = conn.fetchone_dict(f"SELECT MAX(fecha_hora) AS max_dt FROM series_horarias {where_sql}", params)
            max_dt_str = max_row["max_dt"] if max_row else None
            if not max_dt_str:
                return {
                    "agregacion": agregacion,
                    "total_sensores": 0,
                    "total_registros": 0,
                    "rango_fechas": {"inicio": None, "fin": None},
                    "sensores": [],
                }
            max_dt = datetime.fromisoformat(str(max_dt_str).replace(" ", "T"))
            from datetime import timedelta

            cutoff = (max_dt - timedelta(days=ultimos_dias)).strftime("%Y-%m-%dT%H:%M:%S")
            clauses.append("fecha_hora >= ?")
            params.append(cutoff)
            where_sql = f"WHERE {' AND '.join(clauses)}"

        if agregacion == "diaria":
            sql = f"""
                SELECT
                    tablero,
                    sensor,
                    MIN(dispositivo) AS dispositivo,
                    SUBSTR(fecha_hora, 1, 10) || 'T00:00:00' AS ts,
                    SUM(consumo_kwh) AS consumo_kwh,
                    AVG(potencia_kw_promedio) AS potencia_kw_promedio,
                    MAX(potencia_kw_max) AS potencia_kw_max,
                    AVG(potencia_reactiva_kvar_promedio) AS potencia_reactiva_kvar_promedio,
                    AVG(voltaje_promedio_v) AS voltaje_promedio_v,
                    AVG(corriente_promedio_a) AS corriente_promedio_a,
                    AVG(factor_potencia_estimado) AS factor_potencia_estimado
                FROM series_horarias
                {where_sql}
                GROUP BY tablero, sensor, SUBSTR(fecha_hora, 1, 10)
                ORDER BY tablero, sensor, ts
            """
        else:
            sql = f"""
                SELECT
                    tablero,
                    sensor,
                    dispositivo,
                    fecha_hora AS ts,
                    consumo_kwh,
                    potencia_kw_promedio,
                    potencia_kw_max,
                    potencia_reactiva_kvar_promedio,
                    voltaje_promedio_v,
                    corriente_promedio_a,
                    factor_potencia_estimado
                FROM series_horarias
                {where_sql}
                ORDER BY tablero, sensor, fecha_hora
            """
        rows = conn.fetchall_dicts(sql, params)

    if not rows:
        return {
            "agregacion": agregacion,
            "total_sensores": 0,
            "total_registros": 0,
            "rango_fechas": {"inicio": None, "fin": None},
            "sensores": [],
        }

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    min_ts: str | None = None
    max_ts: str | None = None

    for r in rows:
        key = (str(r["tablero"]), str(r["sensor"]))
        grouped.setdefault(key, []).append(r)
        ts = str(r["ts"])
        if min_ts is None or ts < min_ts:
            min_ts = ts
        if max_ts is None or ts > max_ts:
            max_ts = ts

    def _round_opt(val: Any, dec: int = 2) -> float | None:
        if val is None:
            return None
        return round(float(val), dec)

    sensores_out: list[dict[str, Any]] = []
    for (tab_name, sen_name), grp in grouped.items():
        consumos = [float(g["consumo_kwh"] or 0.0) for g in grp]
        prom_kws = [float(g["potencia_kw_promedio"] or 0.0) for g in grp]
        picos = [float(g["potencia_kw_max"] or 0.0) for g in grp]
        volts = [float(g["voltaje_promedio_v"]) for g in grp if g["voltaje_promedio_v"] is not None]
        corrs = [float(g["corriente_promedio_a"]) for g in grp if g["corriente_promedio_a"] is not None]
        fps = sorted(float(g["factor_potencia_estimado"]) for g in grp if g["factor_potencia_estimado"] is not None)

        fp_med = fps[len(fps) // 2] if fps else None

        sensores_out.append(
            {
                "tablero": tab_name,
                "sensor": sen_name,
                "dispositivo": grp[0].get("dispositivo"),
                "total_puntos": len(grp),
                "resumen_unifilar": {
                    "consumo_total_kwh": round(sum(consumos), 2),
                    "potencia_promedio_kw": round(sum(prom_kws) / len(prom_kws), 2) if prom_kws else 0.0,
                    "potencia_pico_max_kw": round(max(picos), 2) if picos else 0.0,
                    "ultima_lectura_kw": round(prom_kws[-1], 2) if prom_kws else 0.0,
                    "voltaje_promedio_v": round(sum(volts) / len(volts), 2) if volts else None,
                    "corriente_promedio_a": round(sum(corrs) / len(corrs), 2) if corrs else None,
                    "factor_potencia_mediano": round(fp_med, 3) if fp_med is not None else None,
                },
                "series": {
                    "timestamps": [str(g["ts"]) for g in grp],
                    "consumo_kwh": [_round_opt(g["consumo_kwh"], 2) for g in grp],
                    "potencia_kw_max": [_round_opt(g["potencia_kw_max"], 2) for g in grp],
                    "potencia_reactiva_kvar": [_round_opt(g["potencia_reactiva_kvar_promedio"], 2) for g in grp],
                    "voltaje_v": [_round_opt(g["voltaje_promedio_v"], 2) for g in grp],
                    "corriente_a": [_round_opt(g["corriente_promedio_a"], 2) for g in grp],
                    "factor_potencia": [_round_opt(g["factor_potencia_estimado"], 3) for g in grp],
                },
            }
        )

    return {
        "fuente": "zeia.db",
        "agregacion": agregacion,
        "total_sensores": len(sensores_out),
        "total_registros": len(rows),
        "rango_fechas": {"inicio": min_ts, "fin": max_ts},
        "sensores": sensores_out,
    }


def build_chat_db_context(db_path: str | Path | None = None) -> dict[str, Any]:
    """Construye el contexto estructurado directamente desde `zeia.db` para el agente IA.

    Incluye las 4 dimensiones críticas:
    1. Comparativa completa mes a mes (`consumo_mensual` + `boletas`).
    2. Top anomalías detectadas y resumen por tipo/mes/tablero (`anomalias`).
    3. Puntos principales de medición y jerarquía del diagrama unifilar (`nodos_unifilar`).
    4. Proyección detallada del consumo y costo del mes siguiente / septiembre (`proyecciones`).
    """
    init_db(db_path)

    with get_connection(db_path) as conn:
        mensual_rows = conn.fetchall_dicts(
            """
            SELECT anio, mes, tablero, kwh_total, costo_usd, costo_pen,
                   pico_max_kw, horas_fantasma, factor_potencia, variacion_pct, motivo_variacion
            FROM consumo_mensual
            ORDER BY anio, mes, tablero
            """
        )
        boletas_rows = conn.fetchall_dicts(
            """
            SELECT anio, mes, periodo, cliente, punto_suministro, proveedor,
                   monto_total, monto_usd, monto_pen, tarifa_kwh, precio_energia_usd_mwh,
                   energia_mwh, demanda_max_hp_kw, demanda_coincidente_kw,
                   energia_reactiva_multa, energia_reactiva_multa_usd
            FROM boletas
            ORDER BY anio, mes
            """
        )
        anom_resumen = conn.fetchall_dicts(
            """
            SELECT tipo_anomalia,
                   COUNT(*) AS eventos,
                   ROUND(SUM(costo_estimado_usd), 2) AS costo_total_usd,
                   ROUND(MAX(valor_kw), 2) AS max_kw
            FROM anomalias
            GROUP BY tipo_anomalia
            ORDER BY eventos DESC
            """
        )
        anom_por_mes = conn.fetchall_dicts(
            """
            SELECT SUBSTR(fecha, 1, 7) AS anio_mes,
                   tipo_anomalia,
                   COUNT(*) AS eventos,
                   ROUND(SUM(costo_estimado_usd), 2) AS costo_usd,
                   ROUND(MAX(valor_kw), 2) AS pico_max_kw
            FROM anomalias
            GROUP BY SUBSTR(fecha, 1, 7), tipo_anomalia
            ORDER BY anio_mes, eventos DESC
            """
        )
        top_anomalias_hp = conn.fetchall_dicts(
            """
            SELECT fecha, hora, tablero, sensor, tipo_anomalia, valor_kw,
                   valor_esperado_kw, costo_estimado_usd, descripcion
            FROM anomalias
            WHERE tipo_anomalia = 'pico_atipico' AND es_hora_punta = 1
            ORDER BY valor_kw DESC
            LIMIT 10
            """
        )
        top_anomalias_fantasma = conn.fetchall_dicts(
            """
            SELECT tablero, sensor,
                   COUNT(*) AS horas_fantasma,
                   ROUND(SUM(costo_estimado_usd), 2) AS costo_acumulado_usd,
                   ROUND(MAX(valor_kw), 2) AS pico_nocturno_kw
            FROM anomalias
            WHERE tipo_anomalia = 'consumo_fantasma_nocturno'
            GROUP BY tablero, sensor
            ORDER BY costo_acumulado_usd DESC
            LIMIT 8
            """
        )
        nodos_rows = conn.fetchall_dicts(
            """
            SELECT id_nodo, nombre_tablero, nombre_amigable, nivel_jerarquia, nodo_padre,
                   es_punto_medicion_principal, potencia_kw, carga_instalada_kw, maxima_demanda_kw,
                   tiene_telemetria, descripcion_plano, circuitos_json,
                   tipo_nodo, medidor_asociado,
                   consumo_mensual_kwh, costo_estimado_usd, factor_potencia, estado, etiqueta_plano
            FROM nodos_unifilar
            ORDER BY nivel_jerarquia, consumo_mensual_kwh DESC, id
            """
        )
        proy_rows = conn.fetchall_dicts(
            """
            SELECT mes_objetivo, tablero, kwh_proyectado, costo_proyectado_usd,
                   costo_proyectado_pen, metodo_calculo, variacion_pct,
                   kwh_mes_referencia, mes_referencia, explicacion
            FROM proyecciones
            ORDER BY mes_objetivo,
                     CASE WHEN tablero = 'TOTAL_PLANTA' THEN 0 ELSE 1 END,
                     kwh_proyectado DESC
            """
        )

    diag = get_report_json("diagnostico", db_path) or {}
    boletas_by_ym = {(int(b["anio"]), int(b["mes"])): b for b in boletas_rows}

    # Agrupar comparativa mes a mes (total planta + detalle por tablero)
    meses_map: dict[tuple[int, int], dict[str, Any]] = {}
    for row in mensual_rows:
        ym = (int(row["anio"]), int(row["mes"]))
        mes_nombre = f"{MESES_ES.get(ym[1], str(ym[1]))} {ym[0]}"
        entry = meses_map.setdefault(
            ym,
            {
                "anio": ym[0],
                "mes": ym[1],
                "periodo": mes_nombre,
                "kwh_total_telemetria": 0.0,
                "costo_energia_telemetria_usd": 0.0,
                "costo_energia_telemetria_pen": 0.0,
                "pico_max_kw": 0.0,
                "horas_fantasma": 0,
                "boleta": None,
                "tableros": [],
            },
        )
        if row["tablero"] == "TOTAL_PLANTA":
            entry["kwh_total_telemetria"] = round(float(row["kwh_total"]), 2)
            entry["costo_energia_telemetria_usd"] = round(float(row["costo_usd"]), 2)
            entry["costo_energia_telemetria_pen"] = round(float(row["costo_pen"]), 2)
            entry["pico_max_kw"] = round(float(row["pico_max_kw"]), 2)
            entry["horas_fantasma"] = int(row["horas_fantasma"])
            entry["variacion_kwh_vs_mes_anterior_pct"] = row.get("variacion_pct")
            entry["motivo_variacion"] = row.get("motivo_variacion")
        else:
            entry["tableros"].append(
                {
                    "tablero": row["tablero"],
                    "kwh_total": round(float(row["kwh_total"]), 2),
                    "costo_usd": round(float(row["costo_usd"]), 2),
                    "costo_pen": round(float(row["costo_pen"]), 2),
                    "pico_max_kw": round(float(row["pico_max_kw"]), 2),
                    "horas_fantasma": int(row["horas_fantasma"]),
                    "factor_potencia": row.get("factor_potencia"),
                    "variacion_pct": row.get("variacion_pct"),
                }
            )

    comparativa_mensual: list[dict[str, Any]] = []
    prev_boleta_usd: float | None = None
    for ym in sorted(meses_map.keys()):
        item = meses_map[ym]
        bol = boletas_by_ym.get(ym)
        if bol:
            var_boleta = (
                round(((float(bol["monto_total"]) - prev_boleta_usd) / prev_boleta_usd) * 100.0, 2)
                if prev_boleta_usd and prev_boleta_usd > 0
                else None
            )
            item["boleta"] = {
                "monto_total_consolidado_usd": round(float(bol["monto_total"]), 2),
                "tarifa_marginal_kwh_usd": round(float(bol["tarifa_kwh"]), 5),
                "precio_energia_usd_mwh": bol.get("precio_energia_usd_mwh"),
                "energia_facturada_mwh": bol.get("energia_mwh"),
                "demanda_max_hp_kw": bol.get("demanda_max_hp_kw"),
                "demanda_coincidente_kw": bol.get("demanda_coincidente_kw"),
                "multa_reactiva_pen": round(float(bol["energia_reactiva_multa"]), 2),
                "multa_reactiva_usd": round(float(bol.get("energia_reactiva_multa_usd") or 0.0), 2),
                "variacion_factura_vs_mes_anterior_pct": var_boleta,
            }
            prev_boleta_usd = float(bol["monto_total"])
        comparativa_mensual.append(item)

    def _parse_circuitos(raw_json: Any) -> list[str]:
        if not raw_json:
            return []
        try:
            arr = json.loads(str(raw_json))
            return [str(x) for x in arr] if isinstance(arr, list) else []
        except Exception:
            return []

    puntos_principales = [
        {
            "id_nodo": n["id_nodo"],
            "nombre_tablero": n["nombre_tablero"],
            "nombre_amigable": n.get("nombre_amigable"),
            "nivel_jerarquia": n["nivel_jerarquia"],
            "nodo_padre": n.get("nodo_padre"),
            "medidor_asociado": n.get("medidor_asociado"),
            "tiene_telemetria": bool(n.get("tiene_telemetria", 1)),
            "carga_instalada_kw": n.get("carga_instalada_kw"),
            "maxima_demanda_kw": n.get("maxima_demanda_kw"),
            "potencia_pico_kw": round(float(n["potencia_kw"]), 2),
            "consumo_mensual_kwh": round(float(n.get("consumo_mensual_kwh") or 0.0), 2),
            "costo_mensual_usd": round(float(n.get("costo_estimado_usd") or 0.0), 2),
            "factor_potencia": n.get("factor_potencia"),
            "estado": n.get("estado"),
            "descripcion_plano": n.get("descripcion_plano"),
            "total_circuitos": len(_parse_circuitos(n.get("circuitos_json"))),
        }
        for n in nodos_rows
        if bool(n.get("es_punto_medicion_principal"))
    ]

    submedidores = [
        {
            "id_nodo": n["id_nodo"],
            "nombre_tablero": n["nombre_tablero"],
            "nombre_amigable": n.get("nombre_amigable"),
            "nivel_jerarquia": n["nivel_jerarquia"],
            "nodo_padre": n.get("nodo_padre"),
            "tiene_telemetria": bool(n.get("tiene_telemetria", 1)),
            "carga_instalada_kw": n.get("carga_instalada_kw"),
            "maxima_demanda_kw": n.get("maxima_demanda_kw"),
            "potencia_pico_kw": round(float(n["potencia_kw"]), 2),
            "consumo_mensual_kwh": round(float(n.get("consumo_mensual_kwh") or 0.0), 2),
            "factor_potencia": n.get("factor_potencia"),
            "estado": n.get("estado"),
            "descripcion_plano": n.get("descripcion_plano"),
            "total_circuitos": len(_parse_circuitos(n.get("circuitos_json"))),
            "circuitos_muestra": _parse_circuitos(n.get("circuitos_json"))[:12],
        }
        for n in nodos_rows
        if not bool(n.get("es_punto_medicion_principal"))
    ]

    # Agrupar proyecciones por mes_objetivo
    proyecciones_por_mes: dict[str, dict[str, Any]] = {}
    for p in proy_rows:
        m_obj = str(p["mes_objetivo"])
        bucket = proyecciones_por_mes.setdefault(m_obj, {"total_planta": None, "por_tablero": []})
        rec = {
            "tablero": p["tablero"],
            "kwh_proyectado": round(float(p["kwh_proyectado"]), 2),
            "costo_proyectado_usd": round(float(p["costo_proyectado_usd"]), 2),
            "costo_proyectado_pen": round(float(p.get("costo_proyectado_pen") or 0.0), 2),
            "variacion_pct": round(float(p["variacion_pct"]), 2),
            "kwh_mes_referencia": p.get("kwh_mes_referencia"),
            "mes_referencia": p.get("mes_referencia"),
            "metodo_calculo": p["metodo_calculo"],
            "explicacion": p.get("explicacion"),
        }
        if p["tablero"] == "TOTAL_PLANTA":
            bucket["total_planta"] = rec
        else:
            bucket["por_tablero"].append(rec)

    empresa_meta = diag.get("metadata", {})
    if not empresa_meta and boletas_rows:
        last_b = boletas_rows[-1]
        empresa_meta = {
            "empresa": last_b.get("cliente"),
            "punto_suministro": last_b.get("punto_suministro"),
            "proveedor_electrico": last_b.get("proveedor"),
        }

    return {
        "fuente_datos": "Base de datos relacional zeia.db (SQLite / PostgreSQL compatible)",
        "empresa": {
            "nombre": empresa_meta.get("empresa"),
            "punto_suministro": empresa_meta.get("punto_suministro"),
            "proveedor_electrico": empresa_meta.get("proveedor_electrico"),
            "periodo_telemetria": empresa_meta.get("periodo_telemetria"),
            "sensores_activos": empresa_meta.get("sensores_activos"),
            "sensores_inactivos": empresa_meta.get("sensores_inactivos"),
        },
        "resumen_ejecutivo": diag.get("resumen_ejecutivo", {}),
        "ahorro_estimado": diag.get("ahorro_estimado", {}),
        "penalidades_y_calidad_energia": diag.get("penalidades_y_calidad_energia", {}),
        "comparativa_mes_a_mes": comparativa_mensual,
        "anomalias_detectadas_bd": {
            "resumen_por_tipo": anom_resumen,
            "evolucion_mensual_anomalias": anom_por_mes,
            "top_picos_hora_punta": top_anomalias_hp,
            "top_consumo_fantasma_nocturno": top_anomalias_fantasma,
        },
        "diagrama_unifilar_jerarquia": {
            "puntos_principales_medicion": puntos_principales,
            "submedidores_nivel_2": submedidores,
        },
        "proyecciones_mensuales": proyecciones_por_mes,
        "prediccion_proximos_7_dias": diag.get("prediccion_proximos_7_dias", {}),
        "recomendaciones_accionables": diag.get("recomendaciones_accionables", []),
    }


def vacuum_db(db_path: str | Path | None = None) -> None:
    """Compacta la base de datos SQLite tras poblarla."""
    if db_path is None and is_postgres():
        return
    path = resolve_sqlite_path(db_path)
    if path.exists():
        conn = sqlite3.connect(str(path))
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            conn.execute("VACUUM;")
        finally:
            conn.close()


def ingest_live_telemetry(
    sensor_id: str,
    kw: float,
    timestamp: str | None = None,
    fp: float | None = None,
    tablero: str | None = None,
    voltaje_v: float | None = None,
    corriente_a: float | None = None,
    kwh: float | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Ingesta una lectura IoT JSON en tiempo real directamente en `zeia.db`,
    evalúa anomalías al instante (pico, consumo fantasma, bajo factor de potencia)
    y actualiza los KPIs mensuales, nodos unifilares y diagnóstico en la BD.
    """
    init_db(db_path)
    sensor_clean = sensor_id.strip()
    if not sensor_clean:
        raise ValueError("sensor_id no puede estar vacío.")
    if kw < 0:
        raise ValueError("kw debe ser >= 0.")
    if fp is not None and not (0.0 <= fp <= 1.0):
        raise ValueError("fp debe estar entre 0.0 y 1.0.")

    if timestamp:
        try:
            dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            if dt.tzinfo is not None:
                dt = dt.replace(tzinfo=None)
        except ValueError as exc:
            raise ValueError(f"Formato de timestamp inválido (use ISO 8601): {timestamp}") from exc
    else:
        dt = datetime.now(timezone.utc).replace(tzinfo=None)

    ts_iso = dt.strftime("%Y-%m-%dT%H:%M:%S")
    fecha_str = dt.strftime("%Y-%m-%d")
    anio, mes, hora = dt.year, dt.month, dt.hour
    dia_semana = dt.isoweekday()
    es_fin = 1 if dia_semana >= 6 else 0
    es_hp = 1 if 18 <= hora <= 22 else 0
    es_noct = 1 if 0 <= hora <= 5 else 0
    consumo_kwh = float(kwh) if kwh is not None else float(kw)

    anomalias_eventos: list[dict[str, Any]] = []

    with get_connection(db_path) as conn:
        # 1) Resolver tablero automáticamente desde la BD si no vino en el payload
        resolved_tablero = (tablero or "").strip() or None
        if not resolved_tablero:
            row_tab = conn.fetchone_dict(
                "SELECT tablero FROM series_horarias WHERE LOWER(sensor) = LOWER(?) LIMIT 1",
                (sensor_clean,),
            )
            if row_tab:
                resolved_tablero = str(row_tab["tablero"])
            else:
                row_nod = conn.fetchone_dict(
                    "SELECT nombre_tablero FROM nodos_unifilar WHERE LOWER(nombre_tablero) = LOWER(?) OR LOWER(COALESCE(medidor_asociado, '')) LIKE LOWER(?) LIMIT 1",
                    (sensor_clean, f"%{sensor_clean}%"),
                )
                resolved_tablero = str(row_nod["nombre_tablero"]) if row_nod else "Telemetría IoT"

        # 2) Calcular baseline histórico del sensor en esa hora desde `series_horarias`
        base_row = conn.fetchone_dict(
            """
            SELECT AVG(potencia_kw_promedio) AS avg_kw,
                   AVG(potencia_kw_max) AS avg_max_kw,
                   MAX(potencia_kw_max) AS hist_max_kw,
                   COUNT(*) AS n_pts
            FROM series_horarias
            WHERE LOWER(sensor) = LOWER(?) AND hora = ?
            """,
            (sensor_clean, hora),
        )
        baseline_kw = round(float(base_row["avg_max_kw"] or base_row["avg_kw"] or 0.0), 2) if base_row else 0.0
        n_hist = int(base_row["n_pts"] or 0) if base_row else 0

        # Tarifa vigente desde `boletas`
        bol_row = conn.fetchone_dict(
            "SELECT tarifa_kwh FROM boletas ORDER BY anio DESC, mes DESC LIMIT 1"
        )
        tarifa_kwh_usd = float(bol_row["tarifa_kwh"]) if (bol_row and bol_row.get("tarifa_kwh")) else 0.1836
        fx = 3.75

        # 3) Insertar lectura en `series_horarias`
        q_est = round(kw * math.tan(math.acos(max(0.05, min(1.0, fp)))), 4) if (fp is not None and kw > 0) else None
        conn.execute(
            """
            INSERT INTO series_horarias (
                fecha_hora, tablero, sensor, dispositivo,
                consumo_kwh, potencia_kw_promedio, potencia_kw_max, potencia_kw_min,
                potencia_reactiva_kvar_promedio, voltaje_promedio_v, corriente_promedio_a,
                factor_potencia_estimado, anio, mes, dia_semana, hora,
                es_fin_de_semana, es_hora_punta, es_nocturno
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts_iso,
                resolved_tablero,
                sensor_clean,
                "IoT_Live_Stream",
                round(consumo_kwh, 4),
                round(kw, 4),
                round(kw, 4),
                round(kw, 4),
                q_est,
                voltaje_v,
                corriente_a,
                fp,
                anio,
                mes,
                dia_semana,
                hora,
                bool(es_fin) if conn.pg else es_fin,
                bool(es_hp) if conn.pg else es_hp,
                bool(es_noct) if conn.pg else es_noct,
            ),
        )

        # 4) Evaluación instantánea de anomalías
        def _insert_live_anomaly(tipo: str, val_kw: float, esp_kw: float | None, costo_u: float, desc: str) -> None:
            conn.execute(
                """
                INSERT INTO anomalias (
                    fecha, hora, tablero, sensor, tipo_anomalia, valor_kw,
                    valor_esperado_kw, costo_estimado_usd, es_hora_punta,
                    es_alimentador_principal, descripcion
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fecha_str,
                    hora,
                    resolved_tablero,
                    sensor_clean,
                    tipo,
                    round(val_kw, 2),
                    round(esp_kw, 2) if esp_kw is not None else None,
                    round(costo_u, 2),
                    bool(es_hp) if conn.pg else es_hp,
                    False if conn.pg else 0,
                    desc,
                ),
            )
            anomalias_eventos.append(
                {
                    "tipo_anomalia": tipo,
                    "valor_kw": round(val_kw, 2),
                    "valor_esperado_kw": round(esp_kw, 2) if esp_kw is not None else None,
                    "costo_estimado_usd": round(costo_u, 2),
                    "descripcion": desc,
                }
            )

        is_phantom = False
        if es_noct and ((n_hist > 0 and kw > max(baseline_kw * 1.25, 5.0)) or (n_hist == 0 and kw > 15.0)):
            is_phantom = True
            exceso = max(0.0, kw - baseline_kw)
            _insert_live_anomaly(
                "consumo_fantasma_nocturno",
                kw,
                baseline_kw,
                exceso * tarifa_kwh_usd,
                f"[IoT EN VIVO] Consumo fantasma nocturno ({hora:02d}:00) en {sensor_clean} ({resolved_tablero}): "
                f"{kw:.1f} kW observados vs {baseline_kw:.1f} kW esperados (+{exceso:.1f} kW).",
            )
        elif (n_hist > 0 and kw > max(baseline_kw * (1.15 if es_hp else 1.25), 10.0)) or (n_hist == 0 and kw > 120.0):
            exceso = max(0.0, kw - baseline_kw)
            franja = "Hora Punta (18:00-22:59)" if es_hp else f"horario {hora:02d}:00"
            _insert_live_anomaly(
                "pico_atipico",
                kw,
                baseline_kw,
                exceso * tarifa_kwh_usd,
                f"[IoT EN VIVO] Pico atípico en {franja} en {sensor_clean} ({resolved_tablero}): "
                f"{kw:.1f} kW observados vs {baseline_kw:.1f} kW esperados (+{exceso:.1f} kW).",
            )

        if fp is not None and fp < 0.90:
            _insert_live_anomaly(
                "bajo_factor_potencia",
                kw,
                0.95,
                0.0,
                f"[IoT EN VIVO] Bajo factor de potencia en {sensor_clean} ({resolved_tablero}): "
                f"FP={fp:.3f} (< 0.90 umbral sin multa reactiva) con carga de {kw:.1f} kW.",
            )

        # 5) Actualizar KPIs en `consumo_mensual` y `nodos_unifilar`
        costo_delta_usd = round(consumo_kwh * tarifa_kwh_usd, 2)
        costo_delta_pen = round(costo_delta_usd * fx, 2)
        for target_tab in (resolved_tablero, "TOTAL_PLANTA"):
            existing_m = conn.fetchone_dict(
                "SELECT id, kwh_total, costo_usd, costo_pen, pico_max_kw, horas_fantasma FROM consumo_mensual WHERE anio = ? AND mes = ? AND tablero = ?",
                (anio, mes, target_tab),
            )
            if existing_m:
                new_kwh = round(float(existing_m["kwh_total"]) + consumo_kwh, 2)
                new_usd = round(float(existing_m["costo_usd"]) + costo_delta_usd, 2)
                new_pen = round(float(existing_m["costo_pen"]) + costo_delta_pen, 2)
                new_pico = round(max(float(existing_m["pico_max_kw"]), kw), 2)
                new_fant = int(existing_m["horas_fantasma"]) + (1 if is_phantom else 0)
                conn.execute(
                    "UPDATE consumo_mensual SET kwh_total = ?, costo_usd = ?, costo_pen = ?, pico_max_kw = ?, horas_fantasma = ? WHERE id = ?",
                    (new_kwh, new_usd, new_pen, new_pico, new_fant, existing_m["id"]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO consumo_mensual (
                        mes, anio, tablero, kwh_total, costo_usd, costo_pen,
                        pico_max_kw, horas_fantasma, factor_potencia, variacion_pct, motivo_variacion
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mes,
                        anio,
                        target_tab,
                        round(consumo_kwh, 2),
                        costo_delta_usd,
                        costo_delta_pen,
                        round(kw, 2),
                        1 if is_phantom else 0,
                        fp,
                        None,
                        f"Actualizado en vivo por señal IoT ({sensor_clean}).",
                    ),
                )

        # Actualizar pico / FP en `nodos_unifilar` si existe el nodo
        node_row = conn.fetchone_dict(
            "SELECT id, potencia_kw FROM nodos_unifilar WHERE LOWER(nombre_tablero) = LOWER(?) OR LOWER(COALESCE(medidor_asociado, '')) LIKE LOWER(?) LIMIT 1",
            (sensor_clean, f"%{sensor_clean}%"),
        )
        if node_row:
            new_node_kw = round(max(float(node_row["potencia_kw"] or 0.0), kw), 2)
            if fp is not None:
                conn.execute(
                    "UPDATE nodos_unifilar SET potencia_kw = ?, factor_potencia = ?, tiene_telemetria = ? WHERE id = ?",
                    (new_node_kw, round(fp, 3), True if conn.pg else 1, node_row["id"]),
                )
            else:
                conn.execute(
                    "UPDATE nodos_unifilar SET potencia_kw = ?, tiene_telemetria = ? WHERE id = ?",
                    (new_node_kw, True if conn.pg else 1, node_row["id"]),
                )

        # Guardar registro en `telemetria_vivo` (auditoría IoT en tiempo real)
        es_anomalia_flag = len(anomalias_eventos) > 0
        tipos_str = ", ".join(a["tipo_anomalia"] for a in anomalias_eventos) if es_anomalia_flag else None
        detalle_str = " | ".join(a["descripcion"] for a in anomalias_eventos) if es_anomalia_flag else "Operación dentro de parámetros normales."
        conn.execute(
            """
            INSERT INTO telemetria_vivo (
                sensor_id, tablero, timestamp, kw, fp, es_anomalia, tipo_anomalia, detalle
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sensor_clean,
                resolved_tablero,
                ts_iso,
                round(kw, 2),
                round(fp, 3) if fp is not None else None,
                bool(es_anomalia_flag) if conn.pg else int(es_anomalia_flag),
                tipos_str,
                detalle_str,
            ),
        )

        # Leer KPI actualizado del mes para devolverlo en la respuesta
        kpi_mes = conn.fetchone_dict(
            "SELECT anio, mes, kwh_total, costo_usd, pico_max_kw, horas_fantasma FROM consumo_mensual WHERE anio = ? AND mes = ? AND tablero = 'TOTAL_PLANTA'",
            (anio, mes),
        )
        total_vivo_row = conn.fetchone_dict("SELECT COUNT(*) AS cnt FROM telemetria_vivo")
        total_vivo = int(total_vivo_row["cnt"]) if total_vivo_row else 1

    # Actualizar metadato de última señal IoT en `reportes_json` (`diagnostico`)
    diag = get_report_json("diagnostico", db_path=db_path)
    if diag:
        diag["ultima_telemetria_iot"] = {
            "sensor_id": sensor_clean,
            "tablero": resolved_tablero,
            "timestamp": ts_iso,
            "kw": round(kw, 2),
            "fp": fp,
            "es_anomalia": len(anomalias_eventos) > 0,
            "anomalias_en_lectura": len(anomalias_eventos),
        }
        save_report_json("diagnostico", diag, db_path=db_path)

    estado_bloque = (
        "rojo"
        if any(a["tipo_anomalia"] == "pico_atipico" for a in anomalias_eventos)
        else ("amarillo" if anomalias_eventos else "verde")
    )

    return {
        "status": "ok",
        "ingestado_en_bd": True,
        "sensor_id": sensor_clean,
        "tablero": resolved_tablero,
        "timestamp": ts_iso,
        "kw": round(kw, 2),
        "kwh_registrado": round(consumo_kwh, 2),
        "fp": fp,
        "es_hora_punta": bool(es_hp),
        "baseline_esperado_kw": baseline_kw,
        "es_anomalia": len(anomalias_eventos) > 0,
        "alerta_activa": len(anomalias_eventos) > 0,
        "estado_bloque": estado_bloque,
        "total_lecturas_vivo_bd": total_vivo,
        "anomalias_detectadas": anomalias_eventos,
        "kpis_mes_actualizados": kpi_mes,
    }


def get_latest_live_telemetry(
    limit: int = 20,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Devuelve las últimas lecturas recibidas en tiempo real desde `telemetria_vivo` en `zeia.db`."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.fetchall_dicts(
            """
            SELECT id, sensor_id, tablero, timestamp, kw, fp, es_anomalia, tipo_anomalia, detalle
            FROM telemetria_vivo
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        )
    for r in rows:
        r["es_anomalia"] = bool(r.get("es_anomalia"))
    return rows
