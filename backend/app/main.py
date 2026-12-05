"""API REST FastAPI para el motor SaaS B2B de análisis energético (Zeia Energy AI).

Endpoints principales:
- POST /upload-and-analyze : Recibe CSV de sensores, PDF de boleta y plano unifilar (DXF/PDF/DWG),
                             ejecuta el pipeline completo y persiste todo en la BD `data/zeia.db`.
- GET  /diagnostico        : Lee el diagnóstico ejecutivo directamente desde `zeia.db`.
- GET  /mapa-calor         : Lee el Mapa de Calor y jerarquía unifilar directamente desde `zeia.db`.
- GET  /tarifa             : Lee el histórico de boletas y tarifa vigente directamente desde `zeia.db`.
- GET  /series-tiempo      : Consulta `series_horarias` directamente desde `zeia.db` (sin CSV/Parquet).
- POST /chat               : Agente IA Gemini 2.5 Flash con continuidad en `historial_chat` (`session_id`)
                             y contexto estructurado directamente desde `zeia.db`.
- POST /tts                : Síntesis de voz neuronal humana en español (edge-tts -> MP3).
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import edge_tts
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from backend.app.database import (
    DEFAULT_DB_PATH,
    clear_chat_session,
    get_latest_live_telemetry,
    get_report_json,
    get_table_counts,
    ingest_live_telemetry,
    init_db,
    is_postgres,
    query_series_horarias,
    resolve_sqlite_path,
)
from backend.app.ingesta import DEFAULT_OUTPUT_PATH as PARQUET_PATH
from backend.app.ingesta import run_ingesta
from backend.app.motor_ml import DEFAULT_OUTPUT_PATH as DIAGNOSTICO_PATH
from backend.app.motor_ml import run_motor_ml
from backend.app.nlp_bot import RolUsuario, responder_chat
from backend.app.parser_recibo import DEFAULT_FX_PEN_PER_USD
from backend.app.parser_recibo import DEFAULT_OUTPUT_PATH as TARIFA_PATH
from backend.app.parser_recibo import run_parser_recibos
from backend.app.parser_unifilar import DEFAULT_OUTPUT_PATH as MAPA_CALOR_PATH
from backend.app.parser_unifilar import run_parser_unifilar

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")
init_db()

UPLOADS_DIR = BASE_DIR / "data" / "uploads"
DEMO_BACKUP_DIR = BASE_DIR / "data" / "demo_backup"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
DEMO_DB_BACKUP = DEMO_BACKUP_DIR / "zeia_demo.db"
FRONTEND_INDEX_PATH = BASE_DIR / "frontend" / "index.html"
CHUNK_SIZE = 1024 * 1024  # 1 MB streaming chunks para soportar CSVs pesados (>500 MB)
NO_STORE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate",
    "Pragma": "no-cache",
}

app = FastAPI(
    title="Zeia Energy AI - B2B Energy Analytics Engine",
    description=(
        "Motor SaaS B2B 100% open-source de análisis energético, detección de anomalías "
        "(IsolationForest), pronóstico de demanda (LightGBM) y auditoría tarifaria."
    ),
    version="1.0.0",
)

# CORS habilitado para conectar con frontend (React/Next/Vite) y bot conversacional
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _save_upload_streaming(upload: UploadFile, dest_path: Path) -> int:
    """Guarda un archivo subido en disco por bloques para evitar alto uso de RAM."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    with open(dest_path, "wb") as out_file:
        while True:
            chunk = await upload.read(CHUNK_SIZE)
            if not chunk:
                break
            out_file.write(chunk)
            total_bytes += len(chunk)
    await upload.close()
    return total_bytes


def _execute_full_pipeline(
    csv_paths: list[Path],
    pdf_paths: list[Path],
    plano_path: Path | None,
    fx_pen_per_usd: float,
) -> dict[str, Any]:
    """Ejecuta el pipeline síncrono completo en cadena:
    ingesta.py (1+ CSV) -> parser_recibo.py (1+ PDF) -> motor_ml.py -> parser_unifilar.py.
    """
    run_ingesta(source_path=csv_paths, output_path=PARQUET_PATH)
    run_parser_recibos(
        source_path=pdf_paths,
        output_path=TARIFA_PATH,
        fx_pen_per_usd=fx_pen_per_usd,
    )
    diagnostico = run_motor_ml(
        parquet_path=PARQUET_PATH,
        tarifa_path=TARIFA_PATH,
        output_path=DIAGNOSTICO_PATH,
    )
    mapa_calor = run_parser_unifilar(
        plano_path=plano_path,
        diagnostico_path=DIAGNOSTICO_PATH,
        parquet_path=PARQUET_PATH,
        output_path=MAPA_CALOR_PATH,
    )
    return {
        **diagnostico,
        "mapa_calor": mapa_calor,
    }


@app.get("/", include_in_schema=False, response_model=None)
def root() -> Response:
    """Sirve la interfaz web principal (frontend/index.html); si no existe, redirige a /docs."""
    if FRONTEND_INDEX_PATH.exists():
        return FileResponse(
            FRONTEND_INDEX_PATH,
            media_type="text/html",
            headers={"Cache-Control": "no-cache"},
        )
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["Sistema"])
def health_check() -> dict[str, Any]:
    """Verifica el estado del servicio y la disponibilidad de la base de datos `zeia.db`."""
    counts = get_table_counts()
    db_file = resolve_sqlite_path()
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "motor_bd": "postgresql" if is_postgres() else "sqlite",
        "bd_lista": bool(counts.get("consumo_mensual", 0) > 0 and counts.get("nodos_unifilar", 0) > 0),
        "archivo_bd": str(db_file) if not is_postgres() else "DATABASE_URL",
        "tablas_bd": counts,
    }


@app.post("/upload-and-analyze", tags=["Pipeline"])
async def upload_and_analyze(
    data_csv: list[UploadFile] = File(..., description="Uno o más archivos CSV de telemetría energética por sensor"),
    boletas_pdf: list[UploadFile] = File(..., description="Una o más boletas/facturas eléctricas en PDF"),
    plano_unifilar: UploadFile = File(
        ...,
        description="Diagrama unifilar obligatorio en formato DXF o PDF",
    ),
    tipo_cambio_pen_usd: float = Form(
        DEFAULT_FX_PEN_PER_USD,
        description="Tipo de cambio referencial S/ por USD para consolidación financiera",
    ),
) -> dict[str, Any]:
    """Recibe 1+ data_csv, 1+ boletas_pdf y 1 plano_unifilar obligatorio, ejecuta el pipeline completo y devuelve el resultado."""
    if not data_csv:
        raise HTTPException(status_code=400, detail="Debes subir al menos un archivo CSV en data_csv.")
    if not boletas_pdf:
        raise HTTPException(status_code=400, detail="Debes subir al menos una boleta PDF en boletas_pdf.")

    plano_name = plano_unifilar.filename or ""
    if not plano_name or not plano_name.lower().endswith((".dxf", ".pdf", ".dwg")):
        raise HTTPException(
            status_code=400,
            detail="El archivo plano_unifilar es obligatorio y debe tener extensión .dxf o .pdf (también se acepta .dwg)",
        )
    if tipo_cambio_pen_usd <= 0:
        raise HTTPException(status_code=400, detail="tipo_cambio_pen_usd debe ser mayor a 0")

    job_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    job_dir = UPLOADS_DIR / job_id
    saved_csvs: list[Path] = []
    saved_pdfs: list[Path] = []
    saved_plano = job_dir / "plano" / Path(plano_name).name

    try:
        for idx, csv_file in enumerate(data_csv):
            csv_name = csv_file.filename or f"telemetria_{idx + 1}.csv"
            if not csv_name.lower().endswith(".csv"):
                raise HTTPException(status_code=400, detail=f"El archivo '{csv_name}' en data_csv debe tener extensión .csv")
            dest_csv = job_dir / "csvs" / f"{idx:02d}_{Path(csv_name).name}"
            n_bytes = await _save_upload_streaming(csv_file, dest_csv)
            if n_bytes == 0:
                raise HTTPException(status_code=400, detail=f"El archivo CSV '{csv_name}' está vacío.")
            saved_csvs.append(dest_csv)

        for idx, pdf_file in enumerate(boletas_pdf):
            pdf_name = pdf_file.filename or f"boleta_{idx + 1}.pdf"
            if not pdf_name.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail=f"El archivo '{pdf_name}' en boletas_pdf debe tener extensión .pdf")
            dest_pdf = job_dir / "pdfs" / f"{idx:02d}_{Path(pdf_name).name}"
            n_bytes = await _save_upload_streaming(pdf_file, dest_pdf)
            if n_bytes == 0:
                raise HTTPException(status_code=400, detail=f"La boleta PDF '{pdf_name}' está vacía.")
            saved_pdfs.append(dest_pdf)

        plano_bytes = await _save_upload_streaming(plano_unifilar, saved_plano)
        if plano_bytes == 0:
            raise HTTPException(status_code=400, detail="El archivo plano_unifilar está vacío.")

        resultado = await run_in_threadpool(
            _execute_full_pipeline,
            saved_csvs,
            saved_pdfs,
            saved_plano,
            tipo_cambio_pen_usd,
        )
        return resultado
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Error al procesar la estructura de los archivos: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error interno ejecutando el pipeline: {exc}") from exc
    finally:
        # Limpieza del directorio temporal del upload para no acumular archivos pesados en disco
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)


@app.post("/restore-demo", tags=["Pipeline"], response_model=None)
def restore_demo() -> Response:
    """Restaura la base de datos demo (`data/demo_backup/zeia_demo.db` -> `data/zeia.db`)."""
    restored_files: list[str] = []
    if DEMO_DB_BACKUP.exists() and not is_postgres():
        target_db = resolve_sqlite_path()
        target_db.parent.mkdir(parents=True, exist_ok=True)
        # Eliminar archivos WAL/SHM residuales antes de restaurar la copia limpia
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{target_db}{suffix}")
            if sidecar.exists():
                try:
                    sidecar.unlink()
                except Exception:
                    pass
        shutil.copy2(DEMO_DB_BACKUP, target_db)
        restored_files.append("zeia.db")

    if DEMO_BACKUP_DIR.exists():
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        for filename in ("diagnostico_empresa.json", "mapa_calor.json", "tarifa_actual.json"):
            src = DEMO_BACKUP_DIR / filename
            if src.exists():
                shutil.copy2(src, PROCESSED_DIR / filename)
                restored_files.append(filename)

    if not restored_files:
        raise HTTPException(
            status_code=404,
            detail="No se encontró respaldo demo en data/demo_backup/.",
        )

    diag = get_report_json("diagnostico") or {}
    empresa_name = diag.get("metadata", {}).get("empresa")

    return JSONResponse(
        content={
            "status": "ok",
            "empresa": empresa_name,
            "archivos_restaurados": restored_files,
            "restaurado_en": datetime.now(timezone.utc).isoformat(),
        },
        headers=NO_STORE_HEADERS,
    )


class TelemetryIngestRequest(BaseModel):
    sensor_id: str = Field(..., min_length=1, max_length=120, description="Nombre o ID del medidor/sensor IoT (ej. 'Chiller 2')")
    timestamp: str | None = Field(None, description="Fecha y hora ISO 8601 (opcional; por defecto hora UTC actual)")
    kw: float = Field(..., ge=0.0, description="Potencia activa instantánea medida en kW")
    fp: float | None = Field(None, ge=0.0, le=1.0, description="Factor de potencia (cos φ) opcional entre 0 y 1")
    tablero: str | None = Field(None, max_length=120, description="Tablero padre opcional (se resuelve automáticamente desde zeia.db si se omite)")
    voltaje_v: float | None = Field(None, ge=0.0, description="Voltaje línea-línea en V (opcional)")
    corriente_a: float | None = Field(None, ge=0.0, description="Corriente promedio en A (opcional)")
    kwh: float | None = Field(None, ge=0.0, description="Energía del intervalo en kWh (opcional; por defecto usa kw)")


@app.post("/api/v1/telemetry", tags=["Telemetría IoT en Tiempo Real"])
async def ingest_telemetry_live(req: TelemetryIngestRequest) -> dict[str, Any]:
    """Ingesta lecturas JSON en tiempo real desde sensores IoT directo hacia `zeia.db` (sin depender de CSV),
    evalúa al instante anomalías (pico, consumo fantasma nocturno o bajo factor de potencia) y actualiza KPIs.
    """
    try:
        return await run_in_threadpool(
            ingest_live_telemetry,
            req.sensor_id,
            req.kw,
            req.timestamp,
            req.fp,
            req.tablero,
            req.voltaje_v,
            req.corriente_a,
            req.kwh,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error al ingestar telemetría en vivo: {exc}") from exc


@app.get("/api/v1/telemetry/latest", tags=["Telemetría IoT en Tiempo Real"])
async def get_telemetry_latest(
    limit: int = Query(20, ge=1, le=200, description="Cantidad de lecturas recientes a devolver desde telemetria_vivo"),
) -> dict[str, Any]:
    """Devuelve las últimas lecturas recibidas en tiempo real desde la tabla `telemetria_vivo` de `zeia.db`."""
    lecturas = await run_in_threadpool(get_latest_live_telemetry, limit)
    return {
        "status": "ok",
        "total_devueltas": len(lecturas),
        "lecturas": lecturas,
    }


TABLE_DESCRIPTIONS: dict[str, str] = {
    "consumo_mensual": "Resumen mes a mes por tablero (kWh, USD/PEN, pico kW y horas fantasma)",
    "anomalias": "Anomalías detectadas por IsolationForest y alertas IoT en vivo",
    "nodos_unifilar": "Jerarquía completa del plano DXF (Media Tensión, TR, TG, subtableros y circuitos)",
    "boletas": "Recibos eléctricos auditados (tarifa kWh, montos y multas por reactiva)",
    "proyecciones": "Proyecciones mensuales de demanda y costo por tablero",
    "historial_chat": "Memoria conversacional persistente por sesión con ZEIA",
    "telemetria_vivo": "Lecturas IoT recibidas en tiempo real vía POST /api/v1/telemetry",
    "series_horarias": "Series horarias consolidadas para consultas rápidas sin CSV",
    "reportes_json": "Snapshots estructurados servidos desde la base de datos",
}


@app.get("/api/v1/db-status", tags=["Base de Datos"], response_model=None)
async def get_db_status() -> Response:
    """Devuelve el estado en vivo de `zeia.db`: nombre y filas de cada tabla y los últimos 5 registros de `telemetria_vivo`."""
    counts = await run_in_threadpool(get_table_counts)
    ultimas = await run_in_threadpool(get_latest_live_telemetry, 5)

    pg_mode = is_postgres()
    db_file_label = "PostgreSQL (DATABASE_URL)"
    tamano_mb: float | None = None
    if not pg_mode:
        sqlite_path = resolve_sqlite_path()
        try:
            db_file_label = str(sqlite_path.relative_to(BASE_DIR)).replace("\\", "/")
        except ValueError:
            db_file_label = sqlite_path.name
        if sqlite_path.exists():
            tamano_mb = round(sqlite_path.stat().st_size / (1024 * 1024), 2)

    ordered_tables = [
        "consumo_mensual",
        "anomalias",
        "nodos_unifilar",
        "boletas",
        "proyecciones",
        "historial_chat",
        "telemetria_vivo",
        "series_horarias",
        "reportes_json",
    ]
    for tbl in counts:
        if tbl not in ordered_tables:
            ordered_tables.append(tbl)

    tablas_detalle = [
        {
            "tabla": tbl,
            "filas": int(counts.get(tbl, 0)),
            "descripcion": TABLE_DESCRIPTIONS.get(tbl, "Tabla relacional de ZEIA"),
        }
        for tbl in ordered_tables
        if tbl in counts
    ]

    payload = {
        "status": "ok",
        "motor": "PostgreSQL" if pg_mode else "SQLite",
        "archivo_bd": db_file_label,
        "tamano_mb": tamano_mb,
        "total_tablas": len(tablas_detalle),
        "total_filas": sum(item["filas"] for item in tablas_detalle),
        "tablas": tablas_detalle,
        "tablas_conteo": counts,
        "ultimas_telemetria_vivo": ultimas,
        "consultado_en": datetime.now(timezone.utc).isoformat(),
    }
    return JSONResponse(content=payload, headers=NO_STORE_HEADERS)


@app.get("/diagnostico", tags=["Gerente y Bot"], response_model=None)
def get_diagnostico() -> Response:
    """Devuelve el diagnóstico ejecutivo directamente desde la base de datos `zeia.db`."""
    payload = get_report_json("diagnostico")
    if not payload:
        raise HTTPException(
            status_code=404,
            detail="No existe un diagnóstico en la base de datos todavía. Suba archivos en POST /upload-and-analyze.",
        )
    return JSONResponse(content=payload, headers=NO_STORE_HEADERS)


@app.get("/mapa-calor", tags=["Mapa de Calor"], response_model=None)
def get_mapa_calor() -> Response:
    """Devuelve el Mapa de Calor y jerarquía unifilar directamente desde `zeia.db`."""
    payload = get_report_json("mapa_calor")
    if not payload:
        raise HTTPException(
            status_code=404,
            detail="No existe un mapa de calor en la base de datos todavía. Suba archivos en POST /upload-and-analyze.",
        )
    return JSONResponse(content=payload, headers=NO_STORE_HEADERS)


@app.get("/tarifa", tags=["Gerente y Bot"], response_model=None)
def get_tarifa() -> Response:
    """Devuelve el histórico de boletas y tarifa vigente directamente desde `zeia.db`."""
    payload = get_report_json("tarifa")
    if not payload:
        raise HTTPException(
            status_code=404,
            detail="No existen tarifas en la base de datos todavía. Suba archivos en POST /upload-and-analyze.",
        )
    return JSONResponse(content=payload, headers=NO_STORE_HEADERS)


@app.get("/series-tiempo", tags=["Ingeniero"], response_model=None)
async def get_series_tiempo(
    tablero: str | None = Query(None, description="Filtrar por tablero/área exacta"),
    sensor: str | None = Query(None, description="Filtrar por nombre de sensor/punto de medición"),
    fecha_inicio: str | None = Query(None, description="Fecha inicial ISO (YYYY-MM-DD)"),
    fecha_fin: str | None = Query(None, description="Fecha final ISO (YYYY-MM-DD)"),
    ultimos_dias: int | None = Query(None, ge=1, le=365, description="Devolver solo los últimos N días"),
    agregacion: Literal["horaria", "diaria"] = Query("horaria", description="Granularidad de la serie"),
) -> Response:
    """Devuelve los datos horarios (o diarios) agrupados por sensor consultando directamente `zeia.db`."""
    if fecha_inicio:
        try:
            datetime.fromisoformat(fecha_inicio)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="fecha_inicio debe usar formato ISO (YYYY-MM-DD)") from exc
    if fecha_fin:
        try:
            datetime.fromisoformat(fecha_fin)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="fecha_fin debe usar formato ISO (YYYY-MM-DD)") from exc

    payload = await run_in_threadpool(
        query_series_horarias,
        tablero,
        sensor,
        fecha_inicio,
        fecha_fin,
        ultimos_dias,
        agregacion,
    )
    if payload.get("total_registros", 0) == 0 and not any([tablero, sensor, fecha_inicio, fecha_fin]):
        raise HTTPException(
            status_code=404,
            detail="No existen series horarias en zeia.db todavía. Suba archivos en POST /upload-and-analyze.",
        )
    return JSONResponse(content=payload, headers=NO_STORE_HEADERS)


class ChatMensaje(BaseModel):
    role: Literal["user", "assistant", "model"]
    content: str = Field(..., max_length=2000)


class ChatRequest(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=1000, description="Pregunta abierta del usuario sobre la empresa actual")
    rol: RolUsuario = Field("gerente", description="Rol activo: 'gerente' (didáctico) o 'ingeniero' (técnico)")
    session_id: str | None = Field(None, max_length=128, description="Identificador persistente de sesión para memoria en historial_chat")
    historial: list[ChatMensaje] = Field(default_factory=list, description="Respaldo opcional de mensajes recientes")
    api_key: str | None = Field(None, max_length=256, description="Clave opcional de Gemini enviada desde el navegador")


@app.post("/chat", tags=["Asistente IA"])
async def chat_asistente(req: ChatRequest) -> dict[str, Any]:
    """Agente IA conversacional conectado a `zeia.db` con memoria persistente (`historial_chat` últimos 10 mensajes)
    y Gemini 2.5 Flash para responder cualquier pregunta abierta sin condicionarla.
    """
    try:
        hist_dicts = [m.model_dump() for m in req.historial]
        return await run_in_threadpool(
            responder_chat,
            req.pregunta,
            req.rol,
            hist_dicts,
            DIAGNOSTICO_PATH,
            MAPA_CALOR_PATH,
            PARQUET_PATH,
            TARIFA_PATH,
            req.api_key,
            req.session_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error en el asistente de chat: {exc}") from exc


@app.delete("/chat/historial/{session_id}", tags=["Asistente IA"])
def delete_chat_history(session_id: str) -> dict[str, Any]:
    """Limpia el historial de conversación de un `session_id` en `zeia.db`."""
    deleted = clear_chat_session(session_id)
    return {"status": "ok", "session_id": session_id, "mensajes_eliminados": deleted}


class TTSRequest(BaseModel):
    texto: str = Field(..., min_length=1, max_length=2500, description="Texto en español para sintetizar a voz natural")
    voz: str = Field("es-MX-DaliaNeural", description="Voz neuronal cálida de edge-tts")
    velocidad: str = Field("+0%", description="Velocidad natural de lectura (ej. '+0%', '-2%')")
    tono: str = Field("+2Hz", description="Tono ligeramente cálido y amigable")


def _reemplazar_rango_horario(match: re.Match[str]) -> str:
    """Convierte rangos HH:MM-HH:MM a español hablado natural."""
    h1 = int(match.group(1))
    m1 = int(match.group(2))
    h2 = int(match.group(3))
    m2 = int(match.group(4))

    if h1 == 0 and m1 == 0 and h2 == 6 and m2 == 0:
        return " de medianoche a seis de la mañana "

    ini = f"{h1} y {m1}" if m1 else f"{h1}"
    fin = f"{h2} y {m2}" if m2 else f"{h2}"
    return f" de {ini} a {fin} horas "


def limpiar_texto_para_voz(texto: str) -> str:
    """Limpia estrictamente Markdown, símbolos, horarios, siglas y guiones para voz 100% natural."""
    s = str(texto or "")

    # 1. Quitar bloques de código y formato Markdown
    s = re.sub(r"```[\s\S]*?```", " ", s)
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"\*(.*?)\*", r"\1", s)
    s = re.sub(r"_(.*?)_", r"\1", s)
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = re.sub(r"[#*_`~]", "", s)

    # 2. Quitar emojis y pictogramas Unicode
    s = re.sub(
        r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0000FE0F\U0000200D]",
        "",
        s,
    )

    # 3. Pronunciación fluida de "ZEIA" como nombre propio (nunca deletreado Z-E-I-A)
    s = re.sub(r"\bZEIA\b", "Zeia", s)

    # 4. Convertir rangos horarios antes de limpiar guiones/paréntesis
    #    Ej: (00:00–06:00) -> "de medianoche a seis de la mañana"
    #    Ej: 18:00-23:00   -> "de 18 a 23 horas"
    s = re.sub(
        r"(?:\(\s*)?(\d{1,2}):(\d{2})\s*[-–—]\s*(\d{1,2}):(\d{2})(?:\s*\))?",
        _reemplazar_rango_horario,
        s,
    )

    # 5. Quitar viñetas y convertir saltos de línea en pausas naturales
    s = re.sub(r"(?m)^\s*[-•–—]\s+", "", s)
    s = re.sub(r"\r?\n+", ". ", s)

    # 6. Quitar comas de miles en números (ej. 54,504.17 -> 54504.17) para lectura fluida en español
    s = re.sub(r"(\d),(\d{3})\b", r"\1\2", s)
    s = re.sub(r"(\d),(\d{3})\b", r"\1\2", s)

    # 7. Convertir unidades, monedas y abreviaturas técnicas a español hablado natural
    replacements: list[tuple[str, str]] = [
        (r"Climatizaci[oó]n\s*/\s*HVAC", "climatización"),
        (r"HVAC\s*/\s*Climatizaci[oó]n", "climatización"),
        (r"kW\s*/\s*h", "kilovatios hora"),
        (r"\bkWh\b", "kilovatios hora"),
        (r"\bMWh\b", "megavatios hora"),
        (r"\bkVArh\b", "kilovoltiamperios reactivos hora"),
        (r"\bkVAr\b", "kilovoltiamperios reactivos"),
        (r"\bkW\b", "kilovatios"),
        (r"\bHVAC\b", "climatización"),
        (r"(?<!\w)S/\.\s*", "soles "),
        (r"(?<!\w)S/\s*", "soles "),
        (r"US\$\s*", "dólares "),
        (r"\bUSD\s*", "dólares "),
        (r"\$\s*", "dólares "),
        (r"%", " por ciento"),
        (r"cos\s*φ", "factor de potencia"),
        (r"\bFP\s*=", "factor de potencia igual a "),
        (r"\bFP\b", "factor de potencia"),
        (r"/\s*mes\b", " al mes"),
        (r"/\s*a[ñn]o\b", " al año"),
        (r"/\s*d[ií]a\b", " al día"),
        (r"/\s*h(?:ora)?\b", " por hora"),
        (r"→|->|=>|\|", ", "),
    ]
    for pattern, repl in replacements:
        s = re.sub(pattern, repl, s, flags=re.IGNORECASE)

    # 8. Eliminar cualquier "/" restante (ej. "Motores/Bombas" -> "Motores y Bombas")
    s = re.sub(r"\s*/\s*", " y ", s)

    # 9. Eliminar guiones largos y cortos para que no corten el ritmo al hablar
    s = re.sub(r"\s*[—–]\s*", ", ", s)
    s = re.sub(r"\s+-\s+", ", ", s)
    s = s.replace("-", " ")

    # 10. Eliminar paréntesis sueltos, corchetes, viñetas intermedias y puntuación duplicada
    s = re.sub(r"\(\s*\)", " ", s)
    s = re.sub(r"[()\[\]{}]", " ", s)
    s = s.replace("·", ", ").replace("•", ", ")
    s = re.sub(r"\.{2,}", ", ", s)
    s = re.sub(r"([,;!?])\1+", r"\1", s)
    s = re.sub(r"\.\s*,", ",", s)
    s = re.sub(r",\s*\.", ".", s)
    s = re.sub(r"\s*,\s*,+", ", ", s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"^\s*[.,;:-]+\s*", "", s)
    s = re.sub(r"[\s,;:-]+$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


async def _synthesize_edge_tts(texto: str, voz: str, velocidad: str, tono: str) -> bytes:
    """Genera audio MP3 usando edge-tts sin necesidad de API Keys."""
    communicate = edge_tts.Communicate(text=texto, voice=voz, rate=velocidad, pitch=tono)
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


@app.post("/tts", tags=["Asistente IA"], response_model=None)
async def text_to_speech(req: TTSRequest) -> Response:
    """Convierte texto en español a audio MP3 con voz neuronal cálida y natural (sin API Key)."""
    texto_clean = limpiar_texto_para_voz(req.texto)[:1800]
    if not texto_clean:
        raise HTTPException(status_code=400, detail="El texto no puede estar vacío.")

    candidate_voices = [req.voz]
    for fallback_voice in ("es-MX-DaliaNeural", "es-PE-CamilaNeural"):
        if fallback_voice not in candidate_voices:
            candidate_voices.append(fallback_voice)

    last_error: Exception | None = None
    for voice_name in candidate_voices:
        try:
            audio_bytes = await _synthesize_edge_tts(texto_clean, voice_name, req.velocidad, req.tono)
            if audio_bytes:
                return Response(
                    content=audio_bytes,
                    media_type="audio/mpeg",
                    headers={
                        "Cache-Control": "no-store",
                        "X-ZEIA-Voice": voice_name,
                    },
                )
        except Exception as exc:
            last_error = exc
            continue

    raise HTTPException(status_code=503, detail=f"No se pudo sintetizar audio neuronal: {last_error}")
