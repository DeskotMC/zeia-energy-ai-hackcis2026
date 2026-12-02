"""API REST FastAPI para el motor SaaS B2B de análisis energético (Zeia Energy AI).

Endpoints principales:
- POST /upload-and-analyze : Recibe CSV de sensores, PDF de boleta y plano unifilar opcional (DXF/PDF),
                             ejecuta el pipeline completo (ingesta -> parser_recibo -> motor_ml ->
                             parser_unifilar) y devuelve el diagnóstico junto al mapa de calor.
- GET  /diagnostico        : Devuelve data/processed/diagnostico_empresa.json (Gerente / Bot).
- GET  /mapa-calor         : Devuelve data/processed/mapa_calor.json (Mapa de Calor didáctico).
- GET  /series-tiempo      : Devuelve datos horarios agrupados por sensor desde Parquet (Ingeniero).
- POST /chat               : Asistente IA (NLP local TF-IDF + Gemini opcional) adaptado al rol activo.
- POST /tts                : Síntesis de voz neuronal humana en español (edge-tts -> MP3).
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import edge_tts
import polars as pl
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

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

UPLOADS_DIR = Path("data/uploads")
DEMO_BACKUP_DIR = Path("data/demo_backup")
PROCESSED_DIR = Path("data/processed")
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
    """Verifica el estado del servicio y la disponibilidad de artefactos procesados."""
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "artefactos_listos": {
            "consumo_horario_parquet": PARQUET_PATH.exists(),
            "tarifa_actual_json": TARIFA_PATH.exists(),
            "diagnostico_empresa_json": DIAGNOSTICO_PATH.exists(),
            "mapa_calor_json": MAPA_CALOR_PATH.exists(),
        },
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
    """Copia los respaldos originales de data/demo_backup/ de vuelta a data/processed/."""
    if not DEMO_BACKUP_DIR.exists():
        raise HTTPException(
            status_code=404,
            detail="No se encontró la carpeta data/demo_backup/ con el respaldo de la empresa demo.",
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    restored_files: list[str] = []
    for filename in ("diagnostico_empresa.json", "mapa_calor.json", "tarifa_actual.json", "consumo_horario.parquet"):
        src = DEMO_BACKUP_DIR / filename
        if src.exists():
            shutil.copy2(src, PROCESSED_DIR / filename)
            restored_files.append(filename)

    if not restored_files:
        raise HTTPException(status_code=404, detail="No hay archivos de respaldo disponibles en data/demo_backup/.")

    empresa_name = None
    if DIAGNOSTICO_PATH.exists():
        try:
            empresa_name = json.loads(DIAGNOSTICO_PATH.read_text(encoding="utf-8")).get("metadata", {}).get("empresa")
        except Exception:
            empresa_name = None

    return JSONResponse(
        content={
            "status": "ok",
            "empresa": empresa_name,
            "archivos_restaurados": restored_files,
            "restaurado_en": datetime.now(timezone.utc).isoformat(),
        },
        headers=NO_STORE_HEADERS,
    )


@app.get("/diagnostico", tags=["Gerente y Bot"], response_model=None)
def get_diagnostico() -> Response:
    """Devuelve el diagnóstico ejecutivo persistido en data/processed/diagnostico_empresa.json (sin caché)."""
    if not DIAGNOSTICO_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No existe un diagnóstico procesado todavía. Suba archivos en POST /upload-and-analyze.",
        )
    try:
        payload = json.loads(DIAGNOSTICO_PATH.read_text(encoding="utf-8"))
        return JSONResponse(content=payload, headers=NO_STORE_HEADERS)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"No se pudo leer diagnostico_empresa.json: {exc}") from exc


@app.get("/mapa-calor", tags=["Mapa de Calor"], response_model=None)
def get_mapa_calor() -> Response:
    """Devuelve el Mapa de Calor didáctico persistido en data/processed/mapa_calor.json (sin caché)."""
    if not MAPA_CALOR_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No existe un mapa de calor procesado todavía. Suba archivos en POST /upload-and-analyze.",
        )
    try:
        payload = json.loads(MAPA_CALOR_PATH.read_text(encoding="utf-8"))
        return JSONResponse(content=payload, headers=NO_STORE_HEADERS)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"No se pudo leer mapa_calor.json: {exc}") from exc


@app.get("/tarifa", tags=["Gerente y Bot"], response_model=None)
def get_tarifa() -> Response:
    """Devuelve el histórico de boletas y tarifa vigente persistidos en data/processed/tarifa_actual.json (sin caché)."""
    if not TARIFA_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No existe un archivo de tarifas procesado todavía. Suba archivos en POST /upload-and-analyze.",
        )
    try:
        payload = json.loads(TARIFA_PATH.read_text(encoding="utf-8"))
        return JSONResponse(content=payload, headers=NO_STORE_HEADERS)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"No se pudo leer tarifa_actual.json: {exc}") from exc


def _build_series_tiempo_payload(
    tablero: str | None,
    sensor: str | None,
    fecha_inicio: str | None,
    fecha_fin: str | None,
    ultimos_dias: int | None,
    agregacion: Literal["horaria", "diaria"],
) -> dict[str, Any]:
    """Lee consumo_horario.parquet con Polars y devuelve las series agrupadas por sensor."""
    lf = pl.scan_parquet(PARQUET_PATH)

    if tablero:
        lf = lf.filter(pl.col("tablero") == tablero)
    if sensor:
        lf = lf.filter(pl.col("sensor") == sensor)

    if fecha_inicio:
        try:
            dt_ini = datetime.fromisoformat(fecha_inicio)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="fecha_inicio debe usar formato ISO (YYYY-MM-DD)") from exc
        lf = lf.filter(pl.col("fecha_hora") >= dt_ini)

    if fecha_fin:
        try:
            dt_fin = datetime.fromisoformat(fecha_fin)
            if len(fecha_fin) == 10:
                dt_fin = dt_fin + timedelta(days=1) - timedelta(seconds=1)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="fecha_fin debe usar formato ISO (YYYY-MM-DD)") from exc
        lf = lf.filter(pl.col("fecha_hora") <= dt_fin)

    df = lf.collect()
    if df.is_empty():
        return {
            "agregacion": agregacion,
            "total_sensores": 0,
            "total_registros": 0,
            "rango_fechas": {"inicio": None, "fin": None},
            "sensores": [],
        }

    if ultimos_dias is not None and ultimos_dias > 0:
        max_dt = df["fecha_hora"].max()
        cutoff = max_dt - timedelta(days=ultimos_dias)
        df = df.filter(pl.col("fecha_hora") >= cutoff)

    if agregacion == "diaria":
        df = (
            df.with_columns(pl.col("fecha_hora").dt.truncate("1d").alias("fecha_hora"))
            .group_by(["tablero", "sensor", "fecha_hora"])
            .agg(
                pl.col("dispositivo").first().alias("dispositivo"),
                pl.col("consumo_kwh").sum().alias("consumo_kwh"),
                pl.col("potencia_kw_promedio").mean().alias("potencia_kw_promedio"),
                pl.col("potencia_kw_max").max().alias("potencia_kw_max"),
                pl.col("potencia_reactiva_kvar_promedio").mean().alias("potencia_reactiva_kvar_promedio"),
                pl.col("voltaje_promedio_v").mean().alias("voltaje_promedio_v"),
                pl.col("corriente_promedio_a").mean().alias("corriente_promedio_a"),
                pl.col("factor_potencia_estimado").median().alias("factor_potencia_estimado"),
            )
        )

    df = df.sort(["tablero", "sensor", "fecha_hora"])

    def _round_list(series: pl.Series, decimals: int = 2) -> list[float | None]:
        return [round(float(v), decimals) if v is not None else None for v in series.to_list()]

    sensores_out: list[dict[str, Any]] = []
    for key, grp in df.group_by(["tablero", "sensor"], maintain_order=True):
        tab_name, sen_name = key
        consumo_total = float(grp["consumo_kwh"].sum() or 0.0)
        prom_kw = float(grp["potencia_kw_promedio"].mean() or 0.0)
        pico_kw = float(grp["potencia_kw_max"].max() or 0.0)
        v_prom = grp["voltaje_promedio_v"].mean()
        i_prom = grp["corriente_promedio_a"].mean()
        fp_med = grp["factor_potencia_estimado"].median()
        ultimo_kw = float(grp["potencia_kw_promedio"].tail(1).item() or 0.0)

        sensores_out.append(
            {
                "tablero": tab_name,
                "sensor": sen_name,
                "dispositivo": grp["dispositivo"][0] if "dispositivo" in grp.columns else None,
                "total_puntos": grp.height,
                "resumen_unifilar": {
                    "consumo_total_kwh": round(consumo_total, 2),
                    "potencia_promedio_kw": round(prom_kw, 2),
                    "potencia_pico_max_kw": round(pico_kw, 2),
                    "ultima_lectura_kw": round(ultimo_kw, 2),
                    "voltaje_promedio_v": round(float(v_prom), 2) if v_prom is not None else None,
                    "corriente_promedio_a": round(float(i_prom), 2) if i_prom is not None else None,
                    "factor_potencia_mediano": round(float(fp_med), 3) if fp_med is not None else None,
                },
                "series": {
                    "timestamps": grp["fecha_hora"].dt.strftime("%Y-%m-%dT%H:%M:%S").to_list(),
                    "consumo_kwh": _round_list(grp["consumo_kwh"], 2),
                    "potencia_kw_max": _round_list(grp["potencia_kw_max"], 2),
                    "potencia_reactiva_kvar": _round_list(grp["potencia_reactiva_kvar_promedio"], 2),
                    "voltaje_v": _round_list(grp["voltaje_promedio_v"], 2),
                    "corriente_a": _round_list(grp["corriente_promedio_a"], 2),
                    "factor_potencia": _round_list(grp["factor_potencia_estimado"], 3),
                },
            }
        )

    return {
        "agregacion": agregacion,
        "total_sensores": len(sensores_out),
        "total_registros": df.height,
        "rango_fechas": {
            "inicio": str(df["fecha_hora"].min()),
            "fin": str(df["fecha_hora"].max()),
        },
        "sensores": sensores_out,
    }


@app.get("/series-tiempo", tags=["Ingeniero"], response_model=None)
async def get_series_tiempo(
    tablero: str | None = Query(None, description="Filtrar por tablero/área exacta"),
    sensor: str | None = Query(None, description="Filtrar por nombre de sensor/punto de medición"),
    fecha_inicio: str | None = Query(None, description="Fecha inicial ISO (YYYY-MM-DD)"),
    fecha_fin: str | None = Query(None, description="Fecha final ISO (YYYY-MM-DD)"),
    ultimos_dias: int | None = Query(None, ge=1, le=365, description="Devolver solo los últimos N días"),
    agregacion: Literal["horaria", "diaria"] = Query("horaria", description="Granularidad de la serie"),
) -> Response:
    """Devuelve los datos horarios (o diarios) agrupados por sensor para gráficos y diagrama unifilar (sin caché)."""
    if not PARQUET_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No existen series procesadas todavía. Suba archivos en POST /upload-and-analyze.",
        )
    payload = await run_in_threadpool(
        _build_series_tiempo_payload,
        tablero,
        sensor,
        fecha_inicio,
        fecha_fin,
        ultimos_dias,
        agregacion,
    )
    return JSONResponse(content=payload, headers=NO_STORE_HEADERS)


class ChatMensaje(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=2000)


class ChatRequest(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=1000, description="Pregunta del usuario sobre la empresa actual")
    rol: RolUsuario = Field("gerente", description="Rol activo: 'gerente' (didáctico) o 'ingeniero' (técnico)")
    historial: list[ChatMensaje] = Field(default_factory=list, description="Mensajes recientes para dar contexto")
    api_key: str | None = Field(None, max_length=256, description="Clave opcional de Gemini enviada desde el navegador")


@app.post("/chat", tags=["Asistente IA"])
async def chat_asistente(req: ChatRequest) -> dict[str, Any]:
    """Chatbot híbrido: usa Gemini 2.5 Flash si hay clave configurada (en .env, entorno o request),
    o cae automáticamente al motor NLP local TF-IDF sin mostrar errores al usuario.
    Devuelve siempre `respuesta` y 3 `sugerencias` dinámicas.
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
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error en el asistente de chat: {exc}") from exc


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
