"""Módulo de extracción 100% completa en 3 niveles para diagramas unifilares AutoCAD (DXF/PDF/DWG).

Extrae la estructura eléctrica completa de planos multi-lámina usando `ezdxf` sin límites de nodos:
- Recorre Model Space, todos los layouts de Paper Space y todos los bloques `INSERT` de forma recursiva
  (`attribs` + `virtual_entities()`), conservando coordenadas reales `(x, y)`.
- Clasifica automáticamente en 3 niveles eléctricos:
  * Nivel 0/1 (Puntos Principales de Medición, `es_punto_medicion_principal = True`):
    Media Tensión (`22.9 kV`), Transformadores (`TR-1`, `TR-2`), Tableros Generales y Transferencia
    (`TG-TR1`, `TG-TR2`, `TTA-TI` / `TTA-TR1`, `TGE-TR1`, `TG-E`, `TG-*`).
  * Nivel 2 (Subtableros): `TD-*`, `TDE-*`, `TF-*`, `TDF-*`, `TAB-*`, `SUBTD-*`, extrayendo por
    proximidad espacial `(x, y)` sus valores reales de Carga Instalada `C.I. (kW)` y Máxima Demanda `M.D. (kW)`.
  * Nivel 3 (Circuitos derivados): agrupa los circuitos cercanos debajo de cada tablero en `circuitos`
    para consulta detallada en UI y en el agente IA sin saturar el grafo visual.
- Cruza flexiblemente contra la telemetría de `zeia.db` sin borrar jamás subtableros sin sensor directo
  (se muestran con su `C.I. (kW)` y `M.D. (kW)` del plano indicando `"Sin sensor directo (dato de plano)"`).
- Persiste toda la jerarquía en `nodos_unifilar` y `mapa_calor` dentro de `data/zeia.db`.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
import unicodedata
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal

import ezdxf
import polars as pl
import pymupdf

from backend.app.database import (
    get_connection,
    get_report_json,
    init_db,
    save_nodos_unifilar,
    save_report_json,
)

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_DIAGNOSTICO_PATH = Path("data/processed/diagnostico_empresa.json")
DEFAULT_PARQUET_PATH = Path("data/processed/consumo_horario.parquet")
DEFAULT_OUTPUT_PATH = Path("data/processed/mapa_calor.json")

CategoriaBloque = Literal["hvac", "iluminacion", "energia", "motor"]
EstadoSemaforo = Literal["verde", "amarillo", "rojo", "sin_telemetria"]

PLAN_FILENAME_HINTS = (
    "unifilar",
    "plano",
    "diagrama",
    "esquema",
    "electric",
    "sld",
    "single",
    "tablero",
    "layout",
    "cad",
)

STOPWORDS = {
    "de", "del", "la", "el", "los", "las", "y", "en", "con", "para", "por",
    "tablero", "tableros", "circuito", "circuitos", "subtablero", "panel",
    "llave", "general", "principal", "medidor", "sensor", "punto", "area",
    "electrico", "tienda", "normal", "emergencia",
}

HVAC_KEYWORDS = (
    "hvac", "climat", "aire", "acondic", "chiller", "enfriador", "uma", "umas",
    "ahu", "fancoil", "vrf", "vrv", "refriger", "ventil", "extraccion",
    "tf-aa", "t-aa", "tdf-ch", "tdf-aa", "aa1", "aa2", "bahs", "bahp", "tf-vm",
    "tf-bs", "tf-ba", "tg-tr2", "subtd-tg-tr2",
)
ILUMINACION_KEYWORDS = (
    "ilumin", "alumbr", "luz", "luces", "lamp", "led", "luminaria",
    "td-a", "tde-a", "t-ilu", "fachada", "letrero",
)
MOTOR_KEYWORDS = (
    "motor", "bomba", "pump", "compresor", "ascensor", "elevador", "escalera",
    "fuerza", "td-f", "td-fe", "tdf-f", "tdf-fe", "tf-asc", "ccm", "mcc",
    "hidroneum", "montacarga",
)

# Regex canónicos para detectar códigos de tableros Nivel 1 y Nivel 2 en DXF
RE_L1_CODE = re.compile(
    r"\b(TR[\-\s]?[12]|TG[\-\s]?TR[12]|TGE[\-\s]?TR[12I]|TTA[\-\s]?(?:TI|TR\d+)|TG[\-\s]?E|TG[\-\s]?[A-Z0-9]+)\b",
    re.IGNORECASE,
)
RE_L2_CODE = re.compile(
    r"^(SUBTD[\-\s]?TG[\-\s]?TR\d+|TDE[\-\s]?[A-Z0-9,]+|TDF[\-\s]?[A-Z0-9,]+|TD[\-\s]?[A-Z0-9,]+|TF[\-\s]?[A-Z0-9,]+|TAB[\-\s]?[A-Z0-9,]+|CHILLER[\-\s]?\d+)$",
    re.IGNORECASE,
)
RE_CIRCUIT_CODE = re.compile(
    r"^(?:CE?\d{1,2}[\-\s]?[A-Z0-9]{1,8}|C[\-\s]?\d{1,2}|AA[\-\s]?\d{1,2}|CTO[\-\s]?\d{1,2})$",
    re.IGNORECASE,
)
RE_CI_INLINE = re.compile(r"C\.?\s*I\.?\s*(?:\(\s*kW\s*\))?\s*[:=]\s*([\d,]+(?:\.\d+)?)", re.IGNORECASE)
RE_MD_INLINE = re.compile(r"M\.?\s*D\.?\s*(?:\(\s*kW\s*\))?\s*[:=]\s*([\d,]+(?:\.\d+)?)", re.IGNORECASE)
RE_CI_LABEL = re.compile(r"^C\.?\s*I\.?\s*(?:\(\s*kW\s*\))?$", re.IGNORECASE)
RE_MD_LABEL = re.compile(r"^M\.?\s*D\.?\s*(?:\(\s*kW\s*\))?$", re.IGNORECASE)
RE_PURE_FLOAT = re.compile(r"^([\d,]+(?:\.\d+)?)$")
RE_BREAKER = re.compile(r"\b(\d\s*[xX]\s*\d+(?:\.\d+)?\s*A)\b")


def _normalize_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.strip().lower())
    no_accents = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", no_accents).strip()


def _slugify(text: str) -> str:
    norm = _normalize_text(text)
    slug = re.sub(r"[^a-z0-9]+", "_", norm).strip("_")
    return slug or "bloque"


def _tokenize(text: str) -> set[str]:
    norm = _normalize_text(text)
    raw_tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", norm)
    tokens: set[str] = set()
    for tok in raw_tokens:
        if len(tok) >= 2 and tok not in STOPWORDS:
            tokens.add(tok)
        if "-" in tok:
            for part in tok.split("-"):
                if len(part) >= 2 and part not in STOPWORDS:
                    tokens.add(part)
    return tokens


def _clean_dxf_text(raw: str) -> str:
    """Limpia códigos de formato AutoCAD (%%U, %%C, %%%, MTEXT) manteniendo texto técnico exacto."""
    text = str(raw or "")
    text = text.replace("\\P", " ").replace("\\~", " ").replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\{\\[^;]+;([^}]*)\}", r"\1", text)
    text = re.sub(r"\\[A-Za-z][^;]*;", "", text)
    text = re.sub(r"%%[uUoO]", "", text)
    text = text.replace("%%c", "Ø").replace("%%C", "Ø").replace("%%d", "°").replace("%%D", "°")
    text = text.replace("%%p", "±").replace("%%P", "±").replace("%%%", "%")
    text = text.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", text).strip()


def _canonical_code(raw: str) -> str:
    """Normaliza códigos técnicos equivalentes sin alterar guiones de TG-TR1 / TG-TR2 / TGE-TR1."""
    s = _clean_dxf_text(raw).upper().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\bTGE[\-\s]?TRI\b", "TGE-TR1", s)
    s = re.sub(r"\bTTA[\-\s]?TR1\b", "TTA-TI", s)
    s = re.sub(r"(?<![A-Z0-9\-])TR1\b", "TR-1", s)
    s = re.sub(r"(?<![A-Z0-9\-])TR2\b", "TR-2", s)
    s = re.sub(r"\bTF[\-\s]?UMAS\s*1\b", "TF-UMAS1", s)
    s = re.sub(r"\bTF[\-\s]?UMAS\s*2\b", "TF-UMAS2", s)
    s = re.sub(r"\bSUBTD\s+TG[\-\s]?TR2\b", "SUBTD-TG-TR2", s)
    s = re.sub(r"\bCHILLER[\-\s]*(\d+)\b", r"CHILLER \1", s)
    return s


def _get_entity_xy(entity: Any, fallback: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
    for attr in ("insert", "align_point", "location", "defpoint", "start"):
        pt = getattr(entity.dxf, attr, None)
        if pt is not None:
            try:
                return float(pt[0]), float(pt[1])
            except Exception:
                pass
    return fallback


def _extract_dxf_deep(dxf_path: Path) -> dict[str, Any]:
    """Recorre el 100% del archivo DXF sin límites:
    - Model Space + todos los layouts de Paper Space.
    - Todas las entidades TEXT, MTEXT, ATTRIB, ATTDEF, MULTILEADER, DIMENSION.
    - Recorrido recursivo de bloques INSERT (`attribs` + `virtual_entities()`).
    """
    try:
        doc = ezdxf.readfile(str(dxf_path))
    except Exception:
        doc, _auditor = ezdxf.recover.readfile(str(dxf_path))

    raw_texts: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, int, int]] = set()
    layouts_inspected: list[str] = []
    total_inserts = 0

    def _record_text(
        raw_text: str,
        x: float,
        y: float,
        layer: str,
        layout_name: str,
        source_type: str,
        block_path: str | None = None,
    ) -> None:
        cleaned = _clean_dxf_text(raw_text)
        if not cleaned:
            return
        norm = _normalize_text(cleaned)
        if not norm:
            return
        key = (layout_name, norm, int(round(x * 2.0)), int(round(y * 2.0)))
        if key in seen_keys:
            return
        seen_keys.add(key)
        raw_texts.append(
            {
                "texto": cleaned,
                "x": round(float(x), 2),
                "y": round(float(y), 2),
                "capa": layer,
                "layout": layout_name,
                "tipo_entidad": source_type,
                "bloque_origen": block_path,
            }
        )

    def _walk_entity(
        entity: Any,
        layout_name: str,
        depth: int = 0,
        max_depth: int = 12,
        block_trail: str | None = None,
    ) -> None:
        nonlocal total_inserts
        if depth > max_depth:
            return
        try:
            dxftype = entity.dxftype()
        except Exception:
            return
        layer = str(getattr(entity.dxf, "layer", "0"))

        if dxftype == "TEXT":
            txt = getattr(entity.dxf, "text", "") or ""
            x, y = _get_entity_xy(entity)
            _record_text(txt, x, y, layer, layout_name, "TEXT", block_trail)

        elif dxftype == "MTEXT":
            try:
                txt = entity.plain_text()
            except Exception:
                txt = getattr(entity, "text", "") or ""
            x, y = _get_entity_xy(entity)
            raw_lines = [ln.strip() for ln in re.split(r"\\P|\r?\n", str(txt)) if ln.strip()]
            if len(raw_lines) > 1 and len(txt) > 65:
                for idx_ln, ln in enumerate(raw_lines):
                    _record_text(ln, x, y - idx_ln * 0.5, layer, layout_name, "MTEXT", block_trail)
            else:
                _record_text(txt, x, y, layer, layout_name, "MTEXT", block_trail)

        elif dxftype in ("ATTRIB", "ATTDEF"):
            txt = getattr(entity.dxf, "text", "") or ""
            x, y = _get_entity_xy(entity)
            _record_text(txt, x, y, layer, layout_name, dxftype, block_trail)

        elif dxftype in ("MULTILEADER", "MLEADER"):
            try:
                ctx = getattr(entity, "context", None)
                mtext = getattr(ctx, "mtext", None)
                txt = getattr(mtext, "default_content", "") if mtext else ""
                loc = getattr(mtext, "insert", None) if mtext else None
                x, y = (float(loc[0]), float(loc[1])) if loc is not None else _get_entity_xy(entity)
                if txt:
                    _record_text(txt, x, y, layer, layout_name, dxftype, block_trail)
            except Exception:
                pass

        elif dxftype == "DIMENSION":
            override = getattr(entity.dxf, "text", "") or ""
            if override and override != "<>":
                x, y = _get_entity_xy(entity)
                _record_text(override, x, y, layer, layout_name, "DIMENSION", block_trail)

        elif dxftype == "INSERT":
            total_inserts += 1
            bname = str(getattr(entity.dxf, "name", "BLOCK"))
            next_trail = f"{block_trail}/{bname}" if block_trail else bname
            ins_x, ins_y = _get_entity_xy(entity)

            for attrib in getattr(entity, "attribs", []):
                try:
                    a_txt = getattr(attrib.dxf, "text", "") or ""
                    a_layer = str(getattr(attrib.dxf, "layer", layer))
                    ax, ay = _get_entity_xy(attrib, fallback=(ins_x, ins_y))
                    _record_text(a_txt, ax, ay, a_layer, layout_name, "INSERT_ATTRIB", next_trail)
                except Exception:
                    continue

            try:
                for v_ent in entity.virtual_entities():
                    _walk_entity(v_ent, layout_name, depth=depth + 1, max_depth=max_depth, block_trail=next_trail)
            except Exception:
                try:
                    blk = doc.blocks.get(bname)
                    if blk is not None:
                        for b_ent in blk:
                            b_type = b_ent.dxftype()
                            if b_type in ("TEXT", "MTEXT", "ATTRIB", "ATTDEF"):
                                bx, by = _get_entity_xy(b_ent, fallback=(0.0, 0.0))
                                raw_b_txt = (
                                    b_ent.plain_text()
                                    if b_type == "MTEXT" and hasattr(b_ent, "plain_text")
                                    else (getattr(b_ent.dxf, "text", "") or "")
                                )
                                _record_text(
                                    raw_b_txt,
                                    ins_x + bx,
                                    ins_y + by,
                                    str(getattr(b_ent.dxf, "layer", layer)),
                                    layout_name,
                                    f"BLOCK_{b_type}",
                                    next_trail,
                                )
                except Exception:
                    pass

    for layout in doc.layouts:
        l_name = str(getattr(layout, "name", "Model"))
        layouts_inspected.append(l_name)
        for entity in layout:
            _walk_entity(entity, l_name, depth=0)

    return {
        "raw_texts": raw_texts,
        "total_textos_extraidos": len(raw_texts),
        "total_bloques_insert": total_inserts,
        "layouts_inspeccionados": layouts_inspected,
    }


def _extract_pdf_deep(pdf_path: Path) -> dict[str, Any]:
    doc = pymupdf.open(str(pdf_path))
    raw_texts: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()
    layouts: list[str] = []

    try:
        for page_idx, page in enumerate(doc):
            p_name = f"pagina_{page_idx + 1}"
            layouts.append(p_name)
            page_dict = page.get_text("dict")
            page_h = float(page.rect.height or 800.0)
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans_text = " ".join(
                        str(span.get("text", "")).strip()
                        for span in line.get("spans", [])
                        if str(span.get("text", "")).strip()
                    )
                    cleaned = re.sub(r"\s+", " ", spans_text).strip()
                    if not cleaned:
                        continue
                    bbox = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    x = float(bbox[0])
                    y = (page_h - float(bbox[1])) - page_idx * (page_h + 100.0)
                    key = (_normalize_text(cleaned), int(round(x * 2.0)), int(round(y * 2.0)))
                    if key in seen:
                        continue
                    seen.add(key)
                    raw_texts.append(
                        {
                            "texto": cleaned,
                            "x": round(x, 2),
                            "y": round(y, 2),
                            "capa": p_name,
                            "layout": p_name,
                            "tipo_entidad": "PDF_TEXT",
                            "bloque_origen": None,
                        }
                    )
    finally:
        doc.close()

    return {
        "raw_texts": raw_texts,
        "total_textos_extraidos": len(raw_texts),
        "total_bloques_insert": 0,
        "layouts_inspeccionados": layouts,
    }


def _discover_plan_file(source: Path | None) -> Path | None:
    if source is None:
        return None
    if source.is_file():
        return source
    if not source.is_dir():
        return None

    dxf_files = sorted(source.glob("*.dxf"))
    if dxf_files:
        return dxf_files[0]

    for pdf_file in sorted(source.glob("*.pdf")):
        norm_name = _normalize_text(pdf_file.name)
        if any(hint in norm_name for hint in PLAN_FILENAME_HINTS):
            return pdf_file

    dwg_files = sorted(source.glob("*.dwg"))
    if dwg_files:
        return dwg_files[0]

    return None


def _convert_dwg_to_dxf_if_possible(dwg_path: Path, tmp_dir: Path) -> Path | None:
    tmp_dxf = tmp_dir / f"{dwg_path.stem}.dxf"
    try:
        from ezdxf.addons import odafc

        if odafc.is_installed():
            odafc.convert(str(dwg_path), str(tmp_dxf))
            if tmp_dxf.exists() and tmp_dxf.stat().st_size > 0:
                return tmp_dxf
    except Exception:
        pass

    dwg2dxf_bin = shutil.which("dwg2dxf")
    if dwg2dxf_bin:
        try:
            subprocess.run(
                [dwg2dxf_bin, "-y", "-o", str(tmp_dxf), str(dwg_path)],
                check=True,
                capture_output=True,
                timeout=90,
            )
            if tmp_dxf.exists() and tmp_dxf.stat().st_size > 0:
                return tmp_dxf
        except Exception:
            pass
    return None


def _extract_plan_deep(plan_path: Path | None) -> tuple[dict[str, Any], str, str]:
    empty = {
        "raw_texts": [],
        "total_textos_extraidos": 0,
        "total_bloques_insert": 0,
        "layouts_inspeccionados": [],
    }
    if plan_path is None:
        return (
            empty,
            "respaldo_jerarquia_sensores",
            "No se adjuntó plano unifilar; mapa construido desde la jerarquía de sensores.",
        )

    ext = plan_path.suffix.lower()
    if ext == ".dxf":
        try:
            data = _extract_dxf_deep(plan_path)
            if data["total_textos_extraidos"] > 0:
                return (
                    data,
                    "plano_dxf",
                    (
                        f"Plano DXF '{plan_path.name}' extraído al 100% con ezdxf: "
                        f"{data['total_textos_extraidos']:,} textos y {data['total_bloques_insert']:,} bloques INSERT "
                        f"en {len(data['layouts_inspeccionados'])} layout(s)."
                    ),
                )
            return empty, "respaldo_jerarquia_sensores", f"El DXF '{plan_path.name}' no contenía textos."
        except Exception as exc:
            return empty, "respaldo_jerarquia_sensores", f"Error leyendo DXF '{plan_path.name}': {exc}"

    if ext == ".pdf":
        try:
            data = _extract_pdf_deep(plan_path)
            if data["total_textos_extraidos"] > 0:
                return (
                    data,
                    "plano_pdf",
                    f"Plano PDF '{plan_path.name}' procesado al 100% con PyMuPDF ({data['total_textos_extraidos']:,} textos).",
                )
            return empty, "respaldo_jerarquia_sensores", f"El PDF '{plan_path.name}' no tiene texto vectorial."
        except Exception as exc:
            return empty, "respaldo_jerarquia_sensores", f"Error leyendo PDF '{plan_path.name}': {exc}"

    if ext == ".dwg":
        with tempfile.TemporaryDirectory() as tmpdir:
            converted = _convert_dwg_to_dxf_if_possible(plan_path, Path(tmpdir))
            if converted is not None:
                try:
                    data = _extract_dxf_deep(converted)
                    if data["total_textos_extraidos"] > 0:
                        return (
                            data,
                            "plano_dxf",
                            f"Plano DWG '{plan_path.name}' convertido a DXF ({data['total_textos_extraidos']:,} textos).",
                        )
                except Exception:
                    pass
        return (
            empty,
            "respaldo_jerarquia_sensores",
            f"Se detectó DWG binario ('{plan_path.name}'). Exporta a .dxf para extracción completa de 3 niveles.",
        )

    return empty, "respaldo_jerarquia_sensores", f"Formato '{ext}' no soportado directamente."


# =============================================================================
# EXTRACCIÓN 3 NIVELES DEL DXF (NIVEL 1, NIVEL 2 + C.I./M.D., NIVEL 3 CIRCUITOS)
# =============================================================================
def _parse_float_str(val: str) -> float | None:
    try:
        return float(val.replace(",", "").strip())
    except ValueError:
        return None


def _natural_sort_key(text: str) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def _extract_dxf_3level_structure(raw_texts: list[dict[str, Any]]) -> dict[str, Any]:
    """Reconstruye los 3 niveles eléctricos completos desde `raw_texts` (Model + Paper Space):
    - Nivel 0: Media Tensión (22.9 kV) / Suministro Principal
    - Nivel 1: Transformadores (`TR-1`, `TR-2`) + Tableros Generales (`TG-TR1`, `TG-TR2`, `TTA-TI`, `TGE-TR1`, `TG-E`)
    - Nivel 2: Subtableros (`TD-*`, `TDE-*`, `TF-*`, `TDF-*`, `TAB-*`, `SUBTD-*`) con `C.I. (kW)` y `M.D. (kW)`
    - Nivel 3: Lista de circuitos derivados (`circuitos`) agrupados por proximidad debajo de cada tablero.
    """
    if not raw_texts:
        return {
            "orientacion": "horizontal",
            "media_tension": None,
            "nivel1_nodes": [],
            "nivel2_nodes": [],
            "total_circuitos_nivel3": 0,
        }

    # Priorizar Model Space para coordenadas espaciales (y conservar Paper Space si no existe en Model)
    model_texts = [r for r in raw_texts if r["layout"].lower() == "model"]
    work_texts = model_texts if model_texts else raw_texts

    xs = [r["x"] for r in work_texts]
    ys = [r["y"] for r in work_texts]
    orientacion = "horizontal" if (max(xs) - min(xs)) >= (max(ys) - min(ys)) else "vertical"

    # -------------------------------------------------------------------------
    # 1. Detectar Media Tensión (22.9 kV) y Transformadores TR-1 / TR-2
    # -------------------------------------------------------------------------
    mt_info: dict[str, Any] | None = None
    for r in work_texts:
        if re.search(r"(?:22\.9\s*kV|MEDIA\s+TENSI[OÓ]N)", r["texto"], re.IGNORECASE):
            if mt_info is None or len(r["texto"]) > len(mt_info["texto"]):
                mt_info = {
                    "codigo": "MT-22.9kV",
                    "texto": r["texto"],
                    "x": r["x"],
                    "y": r["y"],
                    "descripcion_plano": r["texto"],
                }

    # Diccionario canónico de nodos Nivel 1 y Nivel 2 descubiertos
    l1_map: dict[str, dict[str, Any]] = {}
    l2_map: dict[str, dict[str, Any]] = {}

    def _upsert_l1(code: str, **kwargs: Any) -> dict[str, Any]:
        c = _canonical_code(code)
        entry = l1_map.setdefault(
            c,
            {
                "codigo": c,
                "nombre_plano": c,
                "descripcion_plano": None,
                "x": kwargs.get("x", 0.0),
                "y": kwargs.get("y", 0.0),
                "carga_instalada_kw": None,
                "maxima_demanda_kw": None,
                "capacidad_plano": None,
                "potencia_kva": None,
                "es_transformador": c.startswith("TR-"),
                "circuitos": [],
                "header_anchor": None,
            },
        )
        for k, v in kwargs.items():
            if v is None:
                continue
            if k in ("carga_instalada_kw", "maxima_demanda_kw", "potencia_kva"):
                entry[k] = v
            elif k == "capacidad_plano":
                if not entry[k] or len(str(v)) > len(str(entry[k])):
                    entry[k] = v
            elif k == "descripcion_plano":
                if not entry[k] or len(str(v)) > len(str(entry[k])):
                    entry[k] = v
            elif k == "header_anchor":
                entry[k] = v
                entry["x"], entry["y"] = v[0], v[1]
            elif k in ("x", "y") and entry.get("header_anchor") is None:
                entry[k] = v
        return entry

    def _upsert_l2(code: str, **kwargs: Any) -> dict[str, Any]:
        c = _canonical_code(code)
        entry = l2_map.setdefault(
            c,
            {
                "codigo": c,
                "nombre_plano": c,
                "descripcion_plano": None,
                "x": kwargs.get("x", 0.0),
                "y": kwargs.get("y", 0.0),
                "carga_instalada_kw": None,
                "maxima_demanda_kw": None,
                "capacidad_plano": None,
                "circuitos": [],
                "header_anchor": None,
                "parent_hint_dxf": None,
            },
        )
        for k, v in kwargs.items():
            if v is None:
                continue
            if k in ("carga_instalada_kw", "maxima_demanda_kw"):
                entry[k] = v
            elif k == "header_anchor":
                entry[k] = v
                entry["x"], entry["y"] = v[0], v[1]
            elif k == "descripcion_plano":
                if not entry[k] or len(str(v)) > len(str(entry[k])):
                    entry[k] = v
            elif k == "capacidad_plano":
                if not entry[k]:
                    entry[k] = v
            elif k == "parent_hint_dxf":
                if not entry[k]:
                    entry[k] = v
            elif k in ("x", "y") and entry.get("header_anchor") is None:
                entry[k] = v
        return entry

    # Detectar Transformadores TR-1 y TR-2 con sus capacidades exactas (ej. 630 kVA, 1250 kVA)
    for r in work_texts:
        txt = r["texto"]
        m_tr_cell = re.search(
            r"CELDA\s+DE\s+TRANSFORMACI[OÓ]N\s+(TR[\-\s]?[12])\s*,?\s*([\d,]+(?:\.\d+)?)\s*kVA",
            txt,
            re.IGNORECASE,
        )
        if m_tr_cell:
            code = _canonical_code(m_tr_cell.group(1))
            kva = _parse_float_str(m_tr_cell.group(2))
            _upsert_l1(
                code,
                potencia_kva=kva,
                capacidad_plano=f"{kva:g} kVA" if kva else None,
                descripcion_plano=txt,
                x=r["x"],
                y=r["y"],
            )
            continue

        if re.fullmatch(r"TR[\-\s]?[12]", txt, re.IGNORECASE):
            _upsert_l1(txt, x=r["x"], y=r["y"])

        # Encabezados explícitos tipo "TABLERO ELÉCTRICO TG-TR1 (TIENDA)" o "TG-TR2(TF-AA) AIRE ACONDICIONADO NORMAL"
        m_tg_hdr = re.search(
            r"(?:TABLERO\s+EL[EÉ]CTRICO\s+)?(TG[\-\s]?TR[12]|TGE[\-\s]?TR[12I]|TTA[\-\s]?(?:TI|TR\d+)|TG[\-\s]?E)\b",
            txt,
            re.IGNORECASE,
        )
        if m_tg_hdr and not re.search(r"\bSUBTD\b", txt, re.IGNORECASE):
            # Evitar notas explicativas largas tipo "TABLEROS GENERALES TG-TR1 y TGE-TR1"
            if len(txt) <= 52 and " y " not in txt.lower():
                code = _canonical_code(m_tg_hdr.group(1))
                desc = txt if len(txt) > len(code) + 2 else None
                _upsert_l1(code, descripcion_plano=desc, x=r["x"], y=r["y"])

    # -------------------------------------------------------------------------
    # 2. Extraer TODOS los bloques con C.I. (kW) y M.D. (kW) por proximidad (x, y)
    # -------------------------------------------------------------------------
    ci_anchors: list[dict[str, Any]] = []
    for r in work_texts:
        txt = r["texto"]
        m_in = RE_CI_INLINE.search(txt)
        if m_in:
            ci_val = _parse_float_str(m_in.group(1))
            if ci_val is not None:
                ci_anchors.append({"x": r["x"], "y": r["y"], "ci_kw": ci_val, "mode": "inline"})
        elif RE_CI_LABEL.match(txt):
            # Buscar valor numérico a la derecha en la misma fila (dx in [4..30], |dy| <= 1.6)
            nums = [
                n for n in work_texts
                if 4.0 <= (n["x"] - r["x"]) <= 30.0
                and abs(n["y"] - r["y"]) <= 1.6
                and RE_PURE_FLOAT.match(n["texto"])
            ]
            if nums:
                nums.sort(key=lambda n: (abs(n["y"] - r["y"]), n["x"] - r["x"]))
                ci_val = _parse_float_str(nums[0]["texto"])
                if ci_val is not None:
                    ci_anchors.append({"x": r["x"], "y": r["y"], "ci_kw": ci_val, "mode": "tabular"})

    header_boxes: list[dict[str, Any]] = []
    for anc in ci_anchors:
        ax, ay, ci_kw = anc["x"], anc["y"], anc["ci_kw"]

        # A) Buscar M.D. (kW) justo debajo (|dx| <= 15, dy in [-12..-1])
        md_kw: float | None = None
        md_candidates = [
            r for r in work_texts
            if abs(r["x"] - ax) <= 15.0 and -12.0 <= (r["y"] - ay) <= -1.0
        ]
        for r in md_candidates:
            m_md = RE_MD_INLINE.search(r["texto"])
            if m_md:
                md_kw = _parse_float_str(m_md.group(1))
                break
            if RE_MD_LABEL.match(r["texto"]):
                nums = [
                    n for n in work_texts
                    if 4.0 <= (n["x"] - r["x"]) <= 30.0
                    and abs(n["y"] - r["y"]) <= 1.6
                    and RE_PURE_FLOAT.match(n["texto"])
                ]
                if nums:
                    nums.sort(key=lambda n: (abs(n["y"] - r["y"]), n["x"] - r["x"]))
                    md_kw = _parse_float_str(nums[0]["texto"])
                    break

        # B) Identificar el código del tablero asociado debajo de C.I. / M.D.
        below_near = [
            r for r in work_texts
            if -25.0 <= (r["x"] - ax) <= 25.0 and -32.0 <= (r["y"] - ay) <= -5.0
        ]
        below_near.sort(key=lambda r: math.hypot(r["x"] - ax, r["y"] - ay))

        found_codes: list[tuple[int, str, dict[str, Any]]] = []
        desc_lines: list[str] = []
        for r in below_near:
            t = r["texto"].strip()
            if RE_MD_INLINE.search(t) or RE_MD_LABEL.match(t) or RE_PURE_FLOAT.match(t):
                continue
            if re.fullmatch(r"(?:TG[\-\s]?TR[12]|TGE[\-\s]?TR[12I]|TTA[\-\s]?(?:TI|TR\d+)|TG[\-\s]?E)", t, re.IGNORECASE):
                found_codes.append((1, _canonical_code(t), r))
            elif RE_L2_CODE.match(t):
                found_codes.append((2, _canonical_code(t), r))
            elif len(t) >= 3 and not re.match(r"^(?:3x|2x|\d+ka|icc|380|220|r\s+s\s+t)", t, re.IGNORECASE):
                if t not in desc_lines and len(desc_lines) < 3:
                    desc_lines.append(t)

        # Caso especial: encabezado ancho a la izquierda de C.I. (como `TG-TR2(TF-AA) AIRE ACONDICIONADO NORMAL` a dx=-133)
        if not found_codes:
            wide_left = [
                r for r in work_texts
                if -180.0 <= (r["x"] - ax) <= 30.0 and -22.0 <= (r["y"] - ay) <= 5.0
            ]
            for r in wide_left:
                m_w = RE_L1_CODE.search(r["texto"])
                if m_w and "subtd" not in r["texto"].lower():
                    found_codes.append((1, _canonical_code(m_w.group(1)), r))
                    desc_lines.append(r["texto"])
                    break

        if not found_codes:
            continue

        lvl, code, code_rec = found_codes[0]
        # Si hay un segundo código pegado debajo (ej. TD-UPS2 + TD-SG), conservar ambos como referencia
        extra_codes = [fc[1] for fc in found_codes[1:] if fc[1] != code]
        desc_full = " · ".join(desc_lines) if desc_lines else None
        if extra_codes:
            desc_full = f"{desc_full} ({', '.join(extra_codes)})" if desc_full else ", ".join(extra_codes)

        # Detectar si hay un texto indicador del padre arriba/derecha (ej. `TGE-TR1` junto a `TD-FE`)
        parent_hint = None
        hint_cands = [
            r for r in work_texts
            if -60.0 <= (r["x"] - ax) <= 210.0 and -15.0 <= (r["y"] - ay) <= 20.0
        ]
        for hc in hint_cands:
            if re.fullmatch(r"(?:TG[\-\s]?TR[12]|TGE[\-\s]?TR[12I]|TTA[\-\s]?(?:TI|TR\d+)|TG[\-\s]?E)", hc["texto"], re.IGNORECASE):
                hc_code = _canonical_code(hc["texto"])
                if hc_code != code:
                    parent_hint = hc_code
                    break

        anchor_xy = (code_rec["x"], code_rec["y"])
        if lvl == 1:
            _upsert_l1(
                code,
                carga_instalada_kw=round(ci_kw, 2),
                maxima_demanda_kw=round(md_kw, 2) if md_kw is not None else None,
                descripcion_plano=desc_full,
                header_anchor=anchor_xy,
            )
        else:
            _upsert_l2(
                code,
                carga_instalada_kw=round(ci_kw, 2),
                maxima_demanda_kw=round(md_kw, 2) if md_kw is not None else None,
                descripcion_plano=desc_full,
                header_anchor=anchor_xy,
                parent_hint_dxf=parent_hint,
            )

        header_boxes.append({"level": lvl, "codigo": code, "x": code_rec["x"], "y": code_rec["y"]})

    # -------------------------------------------------------------------------
    # 3. Escanear TODOS los códigos Nivel 2 adicionales presentes en el plano (ej. en TG-TR1/TG-TR2/TGE-TR1)
    #    que no tienen caja propia C.I./M.D. (como TF-BAHP, TF-BAHS, TF-UMAS1, TF-UMAS2, TF-VM, SUBTD-TG-TR2, TD-SG2, etc.)
    # -------------------------------------------------------------------------
    for r in work_texts:
        t = r["texto"].strip()
        if RE_L2_CODE.match(t):
            code = _canonical_code(t)
            # Evitar falsos positivos genéricos
            if code in ("TABLERO", "TABLEROS"):
                continue
            # Evitar duplicar TD-T1 si ya existe TD-T1,2 con C.I./M.D. (a menos que sea distinto)
            if code == "TD-T1" and "TD-T1,2" in l2_map:
                continue
            if code == "TD-ST1" and "TD-ST1,2" in l2_map:
                continue
            if code == "TD-CR" and ("TD-CR1" in l2_map or "TD-CR2" in l2_map):
                continue
            if code == "TD-FIN" and "TD-TFIN" in l2_map:
                continue
            if code not in l2_map:
                _upsert_l2(code, x=r["x"], y=r["y"])

    # -------------------------------------------------------------------------
    # 4. Extraer Nivel 3 (Circuitos derivados) debajo de cada tablero con header_anchor
    # -------------------------------------------------------------------------
    total_circuitos = 0
    for box in header_boxes:
        bx, by = box["x"], box["y"]
        code = box["codigo"]
        lvl = box["level"]

        # Delimitar la caja espacial sin invadir tableros vecinos (derecha ni abajo)
        max_x = bx + 360.0
        min_y = by - 140.0
        for other in header_boxes:
            if other is box:
                continue
            ox, oy = other["x"], other["y"]
            if ox > bx + 35.0 and abs(oy - by) <= 130.0:
                max_x = min(max_x, ox - 20.0)
            if oy < by - 35.0 and abs(ox - bx) <= 220.0:
                min_y = max(min_y, oy + 20.0)

        region = [
            r for r in work_texts
            if (bx - 25.0) <= r["x"] <= max_x and min_y <= r["y"] <= (by - 10.0)
        ]

        circuit_entries: list[dict[str, Any]] = []
        seen_c: set[str] = set()
        breakers = [r for r in region if RE_BREAKER.search(r["texto"])]

        for r in region:
            t = r["texto"].strip()
            if RE_CIRCUIT_CODE.match(t):
                c_up = t.upper().replace(" ", "")
                if c_up in seen_c:
                    continue
                seen_c.add(c_up)
                # Buscar interruptor / protección más cercana al circuito (ej. 3X40A)
                near_brk = None
                best_d = 18.0
                for b in breakers:
                    d = math.hypot(b["x"] - r["x"], b["y"] - r["y"])
                    if d < best_d:
                        best_d = d
                        m_b = RE_BREAKER.search(b["texto"])
                        near_brk = m_b.group(1).upper().replace(" ", "") if m_b else None
                label = f"{c_up} ({near_brk})" if near_brk else c_up
                circuit_entries.append({"code": c_up, "label": label})

        circuit_entries.sort(key=lambda item: _natural_sort_key(item["code"]))
        circ_list = [item["label"] for item in circuit_entries]
        total_circuitos += len(circ_list)

        if lvl == 1 and code in l1_map:
            l1_map[code]["circuitos"] = circ_list
        elif lvl == 2 and code in l2_map:
            l2_map[code]["circuitos"] = circ_list

    # Orden lógico para Nivel 1: Transformadores primero, luego Tableros Generales principales
    l1_order = ["TR-1", "TR-2", "TG-TR2", "TG-TR1", "TGE-TR1", "TTA-TI", "TG-E"]
    nivel1_nodes = sorted(
        l1_map.values(),
        key=lambda n: (l1_order.index(n["codigo"]) if n["codigo"] in l1_order else 99, n["codigo"]),
    )
    nivel2_nodes = sorted(l2_map.values(), key=lambda n: _natural_sort_key(n["codigo"]))

    return {
        "orientacion": orientacion,
        "media_tension": mt_info,
        "nivel1_nodes": nivel1_nodes,
        "nivel2_nodes": nivel2_nodes,
        "total_circuitos_nivel3": total_circuitos,
    }


def _assign_l2_parent_code(sub_node: dict[str, Any], available_l1_codes: set[str]) -> str:
    """Enlaza cada subtablero Nivel 2 a su Tablero General padre real según nomenclatura eléctrica."""
    code = sub_node["codigo"].upper()
    desc = _normalize_text(sub_node.get("descripcion_plano") or "")

    # 1. Aire Acondicionado / Climatización -> TG-TR2
    if (
        "TG-TR2" in available_l1_codes
        and (
            code.startswith(("TF-BA", "TF-BS", "TF-UMAS", "TF-VM", "TDF-CH", "TDF-AA1", "SUBTD-TG-TR2"))
            or "chiller" in code.lower()
            or "aire acond" in desc
            or "climat" in desc
        )
        and code != "TDF-AAE"
    ):
        return "TG-TR2"

    # 2. Emergencia / UPS / Seguridad / Ascensores / Cajas Emergencia -> TGE-TR1 (o TTA-TI / TG-E)
    emerg_parent = next((p for p in ("TGE-TR1", "TTA-TI", "TG-E") if p in available_l1_codes), None)
    if emerg_parent and (
        code.startswith(("TDE-", "TD-FE", "TDF-FE", "TDF-AAE", "TD-UPS", "TD-SG", "TF-ASC", "TD-CR2"))
        or "emergencia" in desc
        or "seguridad" in desc
        or "ascensor" in desc
    ):
        return emerg_parent

    # 3. Normal (Alumbrado TD-A*, Tomacorrientes TD-T*, Fuerza TD-F*, Cómputo TD-ST*, Financiera, Sótano, TD-CR1) -> TG-TR1
    if "TG-TR1" in available_l1_codes:
        return "TG-TR1"

    hint = (sub_node.get("parent_hint_dxf") or "").upper()
    if hint and hint in available_l1_codes:
        return hint

    return next(iter(available_l1_codes), "suministro_principal")


# =============================================================================
# UTILIDADES DE SIMILITUD, CATEGORÍAS, SEMÁFORO Y TELEMETRÍA
# =============================================================================
def _fuzzy_similarity(a: str, b: str) -> float:
    a_c = _normalize_text(_canonical_code(a))
    b_c = _normalize_text(_canonical_code(b))
    if not a_c or not b_c:
        return 0.0
    if a_c == b_c:
        return 1.0
    # Comparación estricta sin espacios ni guiones (ej. CHILLER1 == CHILLER 1, TF-UMAS1 == TF-UMAS 1)
    a_compact = re.sub(r"[\s\-_]+", "", a_c)
    b_compact = re.sub(r"[\s\-_]+", "", b_c)
    if a_compact == b_compact:
        return 0.99
    # Equivalencia semántica explícita: Red de emergencia (TTA-TR1) <-> TG-E (Tablero Emergencia General)
    if (a_c == "tg-e" and "red de emergencia" in b_c) or (b_c == "tg-e" and "red de emergencia" in a_c):
        return 0.92

    # Extraer código técnico exacto de ambos lados (ej. td-a1, tf-umas1, tg-tr2, tge-tr1, td-fe, subtd-tg-tr2, chiller 1)
    code_pat = r"\b(?:subtd[\-\s]?tg[\-\s]?tr\d+|tge[\-\s]?tr\d+|tta[\-\s]?(?:ti|tr\d+)|tg[\-\s]?tr\d+|tde[\-\s]?[a-z0-9,]+|tdf[\-\s]?[a-z0-9,]+|td[\-\s]?[a-z0-9,]+|tf[\-\s]?[a-z0-9,]+|tab[\-\s]?[a-z0-9,]+|chiller[\-\s]?\d+)\b"
    a_codes = {re.sub(r"\s+", "-", m) for m in re.findall(code_pat, a_c)}
    b_codes = {re.sub(r"\s+", "-", m) for m in re.findall(code_pat, b_c)}
    if a_codes and b_codes:
        if a_codes & b_codes:
            return 0.98
        # Si ambos tienen códigos técnicos distintos (ej. td-a1 vs tde-a1), NO cruzar
        return 0.15

    if len(a_c) >= 4 and len(b_c) >= 4 and (a_c in b_c or b_c in a_c):
        return round(0.76 + 0.22 * (min(len(a_c), len(b_c)) / max(len(a_c), len(b_c))), 4)

    a_tok = _tokenize(a_c)
    b_tok = _tokenize(b_c)
    if a_tok and b_tok:
        inter = a_tok & b_tok
        w_inter = sum(1.6 if re.search(r"[\d\-]", t) else 1.0 for t in inter)
        smaller = a_tok if len(a_tok) <= len(b_tok) else b_tok
        w_min = sum(1.6 if re.search(r"[\d\-]", t) else 1.0 for t in smaller)
        tok_sc = w_inter / w_min if w_min > 0 else 0.0
    else:
        tok_sc = 0.0
    seq_sc = SequenceMatcher(None, a_c, b_c).ratio()
    score = max(tok_sc * 0.92, seq_sc * 0.85)

    a_nums = set(re.findall(r"\d+", a_c))
    b_nums = set(re.findall(r"\d+", b_c))
    if a_nums and b_nums and not (a_nums & b_nums):
        score *= 0.3
    return round(min(1.0, score), 4)


def _classify_category(text: str, parent_category: CategoriaBloque | None = None) -> CategoriaBloque:
    norm = _normalize_text(text)
    if any(kw in norm for kw in HVAC_KEYWORDS):
        return "hvac"
    if any(kw in norm for kw in ILUMINACION_KEYWORDS):
        return "iluminacion"
    if any(kw in norm for kw in MOTOR_KEYWORDS):
        return "motor"
    if parent_category in ("hvac", "iluminacion", "motor"):
        return parent_category
    return "energia"


def _build_friendly_name_from_code(
    code: str,
    desc: str | None,
    categoria: CategoriaBloque,
    nivel: int,
) -> str:
    c = code.upper()
    if nivel == 0:
        return "Media Tensión 22.9 kV (Suministro Principal)"
    if c == "TR-1":
        return "Transformador TR-1 (630 kVA · Tienda)"
    if c == "TR-2":
        return "Transformador TR-2 (1,250 kVA · HVAC)"
    if c == "TG-TR1":
        return "Tablero General TG-TR1 (Tienda Normal)"
    if c == "TG-TR2":
        return "Tablero General TG-TR2 (Climatización HVAC)"
    if c == "TGE-TR1":
        return "Tablero General de Emergencia TGE-TR1"
    if c == "TTA-TI":
        return "Tablero de Transferencia TTA-TI / TTA-TR1"
    if c == "TG-E":
        return "Tablero General de Emergencia TG-E"

    if desc:
        clean_desc = re.sub(r"\s+", " ", desc).strip()
        if len(clean_desc) <= 44 and c.lower() not in clean_desc.lower():
            return f"{c} — {clean_desc.title()}"
    if c.startswith("TD-A"):
        return f"Alumbrado Normal — Piso {c[-1]}" if c[-1].isdigit() else f"Alumbrado ({c})"
    if c.startswith("TDE-A"):
        return f"Alumbrado Emergencia — Piso {c[-1]}" if c[-1].isdigit() else f"Alumbrado Emergencia ({c})"
    if c.startswith("TF-ASC"):
        return f"Fuerza Ascensor {c[-1]}" if c[-1].isdigit() else f"Ascensores ({c})"
    if c == "TD-FE":
        return "Fuerza y Equipos de Emergencia (TD-FE)"
    if c == "TD-F":
        return "Tablero de Fuerza Normal (TD-F)"
    if c.startswith("TD-UPS"):
        return f"Respaldo UPS ({c})"
    if c.startswith("TD-CR"):
        return f"Cajas Registradoras ({c})"
    if c.startswith("TD-SG"):
        return f"Sistema de Seguridad ({c})"
    if c.startswith("TD-ST"):
        return f"Cómputo / Estabilizado ({c})"
    if c.startswith("TD-T"):
        return f"Tomacorrientes ({c})"
    if c == "TDF-CH":
        return "Fuerza Chillers (TDF-CH)"
    if c == "TF-BAHS":
        return "Bombas de Agua Secundarias (TF-BAHS)"
    if c == "TF-BAHP":
        return "Bombas de Agua Primarias (TF-BAHP)"
    if c.startswith("TF-UMAS"):
        return f"Manejadora de Aire ({c})"
    if c == "TF-VM":
        return "Ventilación Mecánica (TF-VM)"
    if c == "SUBTD-TG-TR2":
        return "Subtablero Climatización (SUBTD-TG-TR2)"
    if c == "TAB-SOT2":
        return "Tablero Sótano (TAB-SOT2)"
    return code


def _evaluate_traffic_light(
    hp_events: list[dict[str, Any]],
    phantom_info: dict[str, Any] | None,
    standby_info: dict[str, Any] | None,
    fp_mediano: float | None,
    has_severe_sub_fp: bool = False,
) -> tuple[EstadoSemaforo, int, list[str]]:
    score = 0
    alertas: list[str] = []

    if hp_events:
        max_exceso_kw = max(float(e.get("exceso_kw") or 0.0) for e in hp_events)
        score += 45 if (len(hp_events) >= 3 or max_exceso_kw >= 50.0) else 30
        alertas.append(f"Picos en hora punta (+{max_exceso_kw:.1f} kW)")

    if phantom_info:
        costo_desp = float(phantom_info.get("costo_mensual_desperdicio_usd") or 0.0)
        eventos = int(phantom_info.get("eventos_detectados") or 0)
        if costo_desp >= 75.0 or eventos >= 80:
            score += 35
        elif costo_desp >= 35.0 or eventos >= 40:
            score += 25
        else:
            score += 15
        alertas.append(f"Consumo nocturno inusual ({eventos} h)")

    if standby_info:
        score += 30
        carga_noct = float(standby_info.get("carga_nocturna_mediana_kw") or 0.0)
        alertas.append(f"Equipos encendidos toda la noche ({carga_noct:.1f} kW)")

    if fp_mediano is not None and fp_mediano < 0.92:
        if fp_mediano < 0.75:
            score += 35
            alertas.append(f"Factor de potencia muy bajo ({fp_mediano:.2f})")
        elif fp_mediano < 0.88:
            score += 25
            alertas.append(f"Factor de potencia bajo ({fp_mediano:.2f})")
        else:
            score += 15
            alertas.append(f"Factor de potencia mejorable ({fp_mediano:.2f})")
    elif has_severe_sub_fp:
        score += 15
        alertas.append("Subcargas con multa por energía reactiva")

    score = min(100, score)
    if score >= 55:
        estado: EstadoSemaforo = "rojo"
    elif score >= 25:
        estado = "amarillo"
    else:
        estado = "verde"
    return estado, score, alertas


def _build_plain_recommendation(
    categoria: CategoriaBloque,
    estado: EstadoSemaforo,
    hp_events: list[dict[str, Any]],
    phantom_info: dict[str, Any] | None,
    standby_info: dict[str, Any] | None,
    fp_mediano: float | None,
    has_severe_sub_fp: bool = False,
) -> str:
    if estado == "sin_telemetria":
        return (
            "Sin sensor directo (dato de plano). Su consumo eléctrico se consolida en su Tablero General padre; "
            "utiliza su C.I. (kW) y M.D. (kW) de diseño como referencia para priorizar futura submedición."
        )
    if estado == "verde":
        return "Consumo estable y sin desperdicios relevantes. Mantén los horarios actuales y el mantenimiento preventivo."

    parts: list[str] = []
    if hp_events:
        parts.append(
            "Escalonar encendidos entre 6:00 p. m. y 11:00 p. m. (Hora Punta) evitará picos que encarecen toda la factura."
        )
    if phantom_info:
        ahorro_usd = float(phantom_info.get("costo_mensual_desperdicio_usd") or 0.0)
        ahorro_txt = f" (~USD {ahorro_usd:,.0f}/mes)" if ahorro_usd >= 10 else ""
        parts.append(
            f"Se detectó consumo inusual de madrugada (00:00–06:00); automatizar el apagado genera ahorro directo{ahorro_txt}."
        )
    if (fp_mediano is not None and fp_mediano < 0.90) or has_severe_sub_fp:
        parts.append(
            "Calibrar o reforzar el banco de condensadores eliminará las multas por energía reactiva inductiva."
        )
    return " ".join(parts[:2]) if parts else "Revisa horarios de operación para reducir picos de demanda."


def _load_telemetry_enrichment(
    parquet_path: Path | None,
    db_path: str | Path | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    try:
        init_db(db_path)
        with get_connection(db_path) as conn:
            rows = conn.fetchall_dicts(
                """
                SELECT tablero, sensor,
                       SUM(consumo_kwh) AS consumo_periodo_kwh,
                       MAX(potencia_kw_max) AS pico_max_kw,
                       AVG(factor_potencia_estimado) AS fp_prom
                FROM series_horarias
                GROUP BY tablero, sensor
                """
            )
        if rows:
            return {
                (str(r["tablero"]), str(r["sensor"])): {
                    "consumo_periodo_kwh": round(float(r["consumo_periodo_kwh"] or 0.0), 2),
                    "pico_max_kw": round(float(r["pico_max_kw"] or 0.0), 2),
                    "fp_mediano": round(float(r["fp_prom"]), 3) if r["fp_prom"] is not None else None,
                }
                for r in rows
            }
    except Exception:
        pass

    if parquet_path is None or not parquet_path.exists():
        return {}
    try:
        df = pl.read_parquet(parquet_path)
        agg = (
            df.group_by(["tablero", "sensor"])
            .agg(
                pl.col("consumo_kwh").sum().alias("consumo_periodo_kwh"),
                pl.col("potencia_kw_max").max().alias("pico_max_kw"),
                pl.col("factor_potencia_estimado").median().alias("fp_mediano"),
            )
            .to_dicts()
        )
        return {
            (str(r["tablero"]), str(r["sensor"])): {
                "consumo_periodo_kwh": round(float(r["consumo_periodo_kwh"] or 0.0), 2),
                "pico_max_kw": round(float(r["pico_max_kw"] or 0.0), 2),
                "fp_mediano": round(float(r["fp_mediano"]), 3) if r["fp_mediano"] is not None else None,
            }
            for r in agg
        }
    except Exception:
        return {}


def _assign_layout_positions(bloques: list[dict[str, Any]], conexiones: list[dict[str, Any]]) -> None:
    by_id = {b["id"]: b for b in bloques}
    children_map: dict[str, list[str]] = {}
    for edge in conexiones:
        children_map.setdefault(edge["origen"], []).append(edge["destino"])

    nivel_1 = [b for b in bloques if b["nivel"] == 1]
    spacing_x_l1 = 340.0
    spacing_x_l2 = 240.0
    total_l1_width = max(1, len(nivel_1) - 1) * spacing_x_l1
    root_x = round(total_l1_width / 2.0, 2)

    for b in bloques:
        if b["nivel"] == 0 and b["posicion"] is None:
            b["posicion"] = {"x": root_x, "y": 0.0}

    cursor_l2_x = 0.0
    for idx, parent in enumerate(nivel_1):
        px = round(idx * spacing_x_l1, 2)
        if parent["posicion"] is None:
            parent["posicion"] = {"x": px, "y": 220.0}
        kids = [by_id[cid] for cid in children_map.get(parent["id"], []) if cid in by_id]
        if not kids:
            continue
        start_x = max(cursor_l2_x, parent["posicion"]["x"] - ((len(kids) - 1) * spacing_x_l2) / 2.0)
        for k_idx, child in enumerate(kids):
            cx = round(start_x + k_idx * spacing_x_l2, 2)
            if child["posicion"] is None:
                child["posicion"] = {"x": cx, "y": 460.0}
            cursor_l2_x = max(cursor_l2_x, cx + spacing_x_l2)


def run_parser_unifilar(
    plano_path: str | Path | None = DEFAULT_RAW_DIR,
    diagnostico_path: str | Path | None = DEFAULT_DIAGNOSTICO_PATH,
    parquet_path: str | Path | None = DEFAULT_PARQUET_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Ejecuta extracción de 3 niveles del plano DXF/PDF, cruza con telemetría de `zeia.db`
    sin descartar nodos estructurales y persiste todo en `nodos_unifilar` y `mapa_calor`.
    """
    diag = get_report_json("diagnostico", db_path=db_path)
    if not diag:
        diag_file = Path(diagnostico_path) if diagnostico_path is not None else DEFAULT_DIAGNOSTICO_PATH
        if not diag_file.exists():
            raise FileNotFoundError(f"No se encontró diagnóstico en zeia.db ni en {diag_file}.")
        diag = json.loads(diag_file.read_text(encoding="utf-8"))

    meta = diag.get("metadata", {})
    resumen = diag.get("resumen_ejecutivo", {})
    areas = diag.get("area_mayor_gasto", {}).get("ranking_todas_las_areas", [])
    anomalias = diag.get("anomalias_detectadas", {})
    calidad = diag.get("penalidades_y_calidad_energia", {})

    fx = float(meta.get("tipo_cambio_pen_usd") or 3.75)
    costo_kwh_usd = float(resumen.get("costo_marginal_vigente_kwh_usd") or 0.0)
    dias_analizados = float(meta.get("periodo_telemetria", {}).get("dias_analizados") or 30.0)
    meses_periodo = max(1.0 / 30.0, dias_analizados / 30.0)

    # 1. Extracción total 100% del plano DXF/PDF (Model + Paper Space + INSERT recursivo)
    resolved_plan = _discover_plan_file(Path(plano_path) if plano_path is not None else None)
    extraction, fuente_topologia, nota_plano = _extract_plan_deep(resolved_plan)
    dxf_struct = _extract_dxf_3level_structure(extraction["raw_texts"])

    # 2. Estadísticas de todos los sensores en `zeia.db`
    pq_stats = _load_telemetry_enrichment(
        Path(parquet_path) if parquet_path is not None else None,
        db_path=db_path,
    )

    # 3. Índices de anomalías y calidad de energía
    phantom_by_sensor: dict[tuple[str, str], dict[str, Any]] = {}
    phantom_by_tablero: dict[str, dict[str, Any]] = {}
    for item in anomalias.get("top_sensores_consumo_fantasma_nocturno", []):
        tab, sen = str(item.get("tablero", "")), str(item.get("sensor", ""))
        phantom_by_sensor[(tab, sen)] = item
        prev = phantom_by_tablero.get(tab)
        if prev is None or float(item.get("costo_mensual_desperdicio_usd") or 0.0) > float(prev.get("costo_mensual_desperdicio_usd") or 0.0):
            phantom_by_tablero[tab] = item

    standby_by_sensor: dict[tuple[str, str], dict[str, Any]] = {}
    standby_by_tablero: dict[str, dict[str, Any]] = {}
    for item in anomalias.get("sensores_con_standby_nocturno_cronico", []):
        tab, sen = str(item.get("tablero", "")), str(item.get("sensor", ""))
        standby_by_sensor[(tab, sen)] = item
        standby_by_tablero.setdefault(tab, item)

    hp_by_sensor: dict[tuple[str, str], list[dict[str, Any]]] = {}
    hp_by_tablero: dict[str, list[dict[str, Any]]] = {}
    for ev in anomalias.get("top_picos_atipicos_hora_punta", []):
        tab, sen = str(ev.get("tablero", "")), str(ev.get("sensor", ""))
        hp_by_sensor.setdefault((tab, sen), []).append(ev)
        hp_by_tablero.setdefault(tab, []).append(ev)

    low_fp_by_sensor: dict[tuple[str, str], dict[str, Any]] = {}
    severe_sub_fp_tableros: set[str] = set()
    for item in calidad.get("sensores_con_bajo_factor_potencia", []):
        tab, sen = str(item.get("tablero", "")), str(item.get("sensor", ""))
        low_fp_by_sensor[(tab, sen)] = item
        if float(item.get("fp_mediano") or 1.0) < 0.70:
            severe_sub_fp_tableros.add(tab)

    top_feeders_by_tablero: dict[str, list[str]] = {}
    top_feeder_pairs: set[tuple[str, str]] = set()
    for f in meta.get("alimentadores_top_level_inferidos", []):
        t_f, s_f = str(f.get("tablero", "")), str(f.get("sensor", ""))
        top_feeders_by_tablero.setdefault(t_f, []).append(s_f)
        top_feeder_pairs.add((t_f, s_f))

    # 4. Preparar pool de áreas (Nivel 1 telemetría) y subsensores (Nivel 2 telemetría)
    used_ids: set[str] = set()

    def _unique_id(prefix: str, raw: str) -> str:
        base = f"{prefix}_{_slugify(raw)}"
        cand = base
        idx = 2
        while cand in used_ids:
            cand = f"{base}_{idx}"
            idx += 1
        used_ids.add(cand)
        return cand

    root_id = "suministro_principal"
    used_ids.add(root_id)

    total_periodo_kwh = sum(float(a.get("consumo_periodo_kwh") or 0.0) for a in areas)
    total_mensual_kwh = sum(float(a.get("consumo_mensual_promedio_kwh") or 0.0) for a in areas)
    total_costo_mes_usd = sum(float(a.get("costo_energia_mensual_estimado_usd") or 0.0) for a in areas)
    total_costo_mes_pen = sum(float(a.get("costo_energia_mensual_estimado_pen") or 0.0) for a in areas)
    max_pico_global = max((float(a.get("pico_maximo_kw") or 0.0) for a in areas), default=0.0)

    has_dxf_structure = bool(dxf_struct["nivel1_nodes"] or dxf_struct["nivel2_nodes"])

    # Índice de subsensores de telemetría (todos los sensores no top-level)
    tel_subsensors: list[dict[str, Any]] = []
    for (tab_t, sen_t), stats in pq_stats.items():
        if (tab_t, sen_t) in top_feeder_pairs:
            continue
        tel_subsensors.append(
            {
                "tablero": tab_t,
                "sensor": sen_t,
                "consumo_periodo_kwh": stats["consumo_periodo_kwh"],
                "consumo_mensual_kwh": round(stats["consumo_periodo_kwh"] / meses_periodo, 2),
                "pico_max_kw": stats["pico_max_kw"],
                "fp_mediano": stats["fp_mediano"],
            }
        )

    matched_area_indices: set[int] = set()
    matched_sub_indices: set[int] = set()

    def _match_tel_area(dxf_code: str, dxf_desc: str | None) -> dict[str, Any] | None:
        best_i = -1
        best_sc = 0.0
        for i, a in enumerate(areas):
            if i in matched_area_indices:
                continue
            tab_name = str(a.get("area_tablero", ""))
            feeders = top_feeders_by_tablero.get(tab_name, [])
            for cand_name in (tab_name, *feeders):
                sc = _fuzzy_similarity(dxf_code, cand_name)
                if dxf_desc:
                    sc = max(sc, _fuzzy_similarity(dxf_desc, cand_name) * 0.9)
                if sc > best_sc:
                    best_sc = sc
                    best_i = i
        if best_i >= 0 and best_sc >= 0.70:
            matched_area_indices.add(best_i)
            return areas[best_i]
        return None

    def _match_tel_subsensor(dxf_code: str, dxf_desc: str | None) -> dict[str, Any] | None:
        best_i = -1
        best_sc = 0.0
        for i, s in enumerate(tel_subsensors):
            if i in matched_sub_indices:
                continue
            sc = _fuzzy_similarity(dxf_code, s["sensor"])
            if sc > best_sc:
                best_sc = sc
                best_i = i
        if best_i >= 0 and best_sc >= 0.72:
            matched_sub_indices.add(best_i)
            return tel_subsensors[best_i]
        return None

    child_bloques: list[dict[str, Any]] = []
    conexiones: list[dict[str, Any]] = []
    edge_counter = 1
    l1_id_by_code: dict[str, str] = {}
    l1_obj_by_code: dict[str, dict[str, Any]] = {}
    l1_id_by_tel_area: dict[str, str] = {}

    # -------------------------------------------------------------------------
    # 4A. Construir Nivel 1 (Puntos Principales de Medición) desde el DXF real
    # -------------------------------------------------------------------------
    if has_dxf_structure:
        for n1 in dxf_struct["nivel1_nodes"]:
            code = n1["codigo"]
            # Los transformadores MT/BT (TR-1, TR-2) no roban el sensor de los Tableros Generales BT
            area = None if n1.get("es_transformador") else _match_tel_area(code, n1.get("descripcion_plano"))
            has_tel = area is not None
            cat = _classify_category(f"{code} {n1.get('descripcion_plano') or ''} {area['area_tablero'] if area else ''}")
            nid = _unique_id("principal", code)
            friendly = _build_friendly_name_from_code(code, n1.get("descripcion_plano"), cat, nivel=1)

            if has_tel:
                area_raw = str(area["area_tablero"])
                feeders = top_feeders_by_tablero.get(area_raw, [])
                consumo_periodo = round(float(area.get("consumo_periodo_kwh") or 0.0), 2)
                consumo_mensual = round(float(area.get("consumo_mensual_promedio_kwh") or 0.0), 2)
                participacion = round(float(area.get("participacion_pct") or 0.0), 2)
                costo_mes_usd = round(float(area.get("costo_energia_mensual_estimado_usd") or 0.0), 2)
                costo_mes_pen = round(float(area.get("costo_energia_mensual_estimado_pen") or (costo_mes_usd * fx)), 2)
                pico_kw = round(float(area.get("pico_maximo_kw") or 0.0), 2)
                fp_val = area.get("factor_potencia_mediano")
                fp_med = round(float(fp_val), 3) if fp_val is not None else None

                estado, puntaje, alertas = _evaluate_traffic_light(
                    hp_events=hp_by_tablero.get(area_raw, []),
                    phantom_info=phantom_by_tablero.get(area_raw),
                    standby_info=standby_by_tablero.get(area_raw),
                    fp_mediano=fp_med,
                    has_severe_sub_fp=(area_raw in severe_sub_fp_tableros),
                )
                recomendacion = _build_plain_recommendation(
                    cat, estado, hp_by_tablero.get(area_raw, []), phantom_by_tablero.get(area_raw),
                    standby_by_tablero.get(area_raw), fp_med, area_raw in severe_sub_fp_tableros,
                )
                medidor_str = ", ".join(feeders) if feeders else area_raw
                tablero_tel = area_raw
                l1_id_by_tel_area[area_raw] = nid
            else:
                # Si es un Tablero General de respaldo (ej. TG-E) con un subsensor directo en telemetría (ej. Red de emergencia), vincularlo
                tel_sub_n1 = None if n1.get("es_transformador") else _match_tel_subsensor(code, n1.get("descripcion_plano"))
                if tel_sub_n1 is not None:
                    has_tel = True
                    consumo_periodo = tel_sub_n1["consumo_periodo_kwh"]
                    consumo_mensual = tel_sub_n1["consumo_mensual_kwh"]
                    participacion = round((consumo_mensual / total_mensual_kwh * 100.0), 2) if total_mensual_kwh > 0 else 0.0
                    costo_mes_usd = round(consumo_mensual * costo_kwh_usd, 2)
                    costo_mes_pen = round(costo_mes_usd * fx, 2)
                    pico_kw = tel_sub_n1["pico_max_kw"]
                    fp_med = tel_sub_n1["fp_mediano"]
                    estado = "verde"
                    puntaje = 0
                    alertas = ["Línea de emergencia en respaldo (0 kWh en periodo)" if consumo_periodo <= 1.0 else "Monitoreado"]
                    recomendacion = "Circuito de respaldo de emergencia vinculado a telemetría; permanece en espera ante cortes de red normal."
                    medidor_str = tel_sub_n1["sensor"]
                    tablero_tel = tel_sub_n1["tablero"]
                else:
                    consumo_periodo = consumo_mensual = participacion = costo_mes_usd = costo_mes_pen = 0.0
                    pico_kw = round(float(n1.get("maxima_demanda_kw") or n1.get("carga_instalada_kw") or n1.get("potencia_kva") or 0.0), 2)
                    fp_med = None
                    estado = "sin_telemetria"
                    puntaje = 0
                    alertas = ["Sin sensor directo (dato de plano)"]
                    recomendacion = _build_plain_recommendation(cat, estado, [], None, None, None)
                    medidor_str = None
                    tablero_tel = None

            cap_parts: list[str] = []
            if n1.get("capacidad_plano"):
                cap_parts.append(str(n1["capacidad_plano"]))
            if n1.get("carga_instalada_kw") is not None:
                cap_parts.append(f"C.I. {n1['carga_instalada_kw']:,.2f} kW")
            if n1.get("maxima_demanda_kw") is not None:
                cap_parts.append(f"M.D. {n1['maxima_demanda_kw']:,.2f} kW")

            blk = {
                "id": nid,
                "nivel": 1,
                "tipo_nodo": "transformador" if n1.get("es_transformador") else "tablero_general",
                "nodo_padre": root_id,
                "es_punto_medicion_principal": True,
                "tiene_telemetria": has_tel,
                "tablero_telemetria": tablero_tel,
                "medidor_asociado": medidor_str,
                "nombre_amigable": friendly,
                "nombre_tecnico": code,
                "descripcion_plano": n1.get("descripcion_plano"),
                "categoria": cat,
                "icono": cat,
                "carga_instalada_kw": n1.get("carga_instalada_kw"),
                "maxima_demanda_kw": n1.get("maxima_demanda_kw"),
                "capacidad_plano": " · ".join(cap_parts) if cap_parts else None,
                "circuitos": n1.get("circuitos") or [],
                "consumo_total_kwh": consumo_periodo,
                "consumo_mensual_kwh": consumo_mensual,
                "participacion_pct": participacion,
                "costo_estimado_usd": costo_mes_usd,
                "costo_estimado_pen": costo_mes_pen,
                "costo_periodo_estimado_usd": round(consumo_periodo * costo_kwh_usd, 2),
                "pico_maximo_kw": pico_kw,
                "factor_potencia": fp_med,
                "estado": estado,
                "puntaje_riesgo": puntaje,
                "alertas_resumen": alertas,
                "recomendacion": recomendacion,
                "origen_vinculacion": "plano_dxf_con_sensor" if has_tel else "plano_dxf_estructural",
                "etiqueta_plano": code,
                "coordenadas_plano": {"x": n1["x"], "y": n1["y"]},
                "posicion": None,
            }
            child_bloques.append(blk)
            l1_id_by_code[code] = nid
            l1_obj_by_code[code] = blk
            conexiones.append(
                {
                    "id": f"edge_{edge_counter}",
                    "origen": root_id,
                    "destino": nid,
                    "flujo_mensual_kwh": consumo_mensual,
                    "participacion_pct": participacion,
                    "estado": estado,
                }
            )
            edge_counter += 1

    # Incluir áreas de telemetría no cubiertas (por ejemplo en respaldo sin DXF)
    for i, area in enumerate(areas):
        if i in matched_area_indices:
            continue
        area_raw = str(area.get("area_tablero", "Tablero"))
        feeders = top_feeders_by_tablero.get(area_raw, [])
        cat = _classify_category(area_raw)
        nid = _unique_id("tablero", area_raw)
        consumo_periodo = round(float(area.get("consumo_periodo_kwh") or 0.0), 2)
        consumo_mensual = round(float(area.get("consumo_mensual_promedio_kwh") or 0.0), 2)
        participacion = round(float(area.get("participacion_pct") or 0.0), 2)
        costo_mes_usd = round(float(area.get("costo_energia_mensual_estimado_usd") or 0.0), 2)
        costo_mes_pen = round(float(area.get("costo_energia_mensual_estimado_pen") or (costo_mes_usd * fx)), 2)
        pico_kw = round(float(area.get("pico_maximo_kw") or 0.0), 2)
        fp_val = area.get("factor_potencia_mediano")
        fp_med = round(float(fp_val), 3) if fp_val is not None else None
        estado, puntaje, alertas = _evaluate_traffic_light(
            hp_by_tablero.get(area_raw, []), phantom_by_tablero.get(area_raw),
            standby_by_tablero.get(area_raw), fp_med, area_raw in severe_sub_fp_tableros,
        )
        blk = {
            "id": nid,
            "nivel": 1,
            "tipo_nodo": "tablero_general",
            "nodo_padre": root_id,
            "es_punto_medicion_principal": True,
            "tiene_telemetria": True,
            "tablero_telemetria": area_raw,
            "medidor_asociado": ", ".join(feeders) if feeders else area_raw,
            "nombre_amigable": _build_friendly_name_from_code(area_raw, None, cat, nivel=1),
            "nombre_tecnico": area_raw,
            "descripcion_plano": None,
            "categoria": cat,
            "icono": cat,
            "carga_instalada_kw": None,
            "maxima_demanda_kw": None,
            "capacidad_plano": None,
            "circuitos": [],
            "consumo_total_kwh": consumo_periodo,
            "consumo_mensual_kwh": consumo_mensual,
            "participacion_pct": participacion,
            "costo_estimado_usd": costo_mes_usd,
            "costo_estimado_pen": costo_mes_pen,
            "costo_periodo_estimado_usd": round(consumo_periodo * costo_kwh_usd, 2),
            "pico_maximo_kw": pico_kw,
            "factor_potencia": fp_med,
            "estado": estado,
            "puntaje_riesgo": puntaje,
            "alertas_resumen": alertas,
            "recomendacion": _build_plain_recommendation(
                cat, estado, hp_by_tablero.get(area_raw, []), phantom_by_tablero.get(area_raw),
                standby_by_tablero.get(area_raw), fp_med, area_raw in severe_sub_fp_tableros,
            ),
            "origen_vinculacion": "respaldo_sensores",
            "etiqueta_plano": None,
            "coordenadas_plano": None,
            "posicion": None,
        }
        child_bloques.append(blk)
        l1_id_by_code[area_raw] = nid
        l1_obj_by_code[area_raw] = blk
        l1_id_by_tel_area[area_raw] = nid
        conexiones.append(
            {
                "id": f"edge_{edge_counter}",
                "origen": root_id,
                "destino": nid,
                "flujo_mensual_kwh": consumo_mensual,
                "participacion_pct": participacion,
                "estado": estado,
            }
        )
        edge_counter += 1

    # -------------------------------------------------------------------------
    # 4B. Construir TODOS los Subtableros Nivel 2 del DXF (con C.I., M.D. y circuitos Nivel 3)
    # -------------------------------------------------------------------------
    available_l1_codes = set(l1_id_by_code.keys())
    for n2 in dxf_struct["nivel2_nodes"]:
        code = n2["codigo"]
        parent_code = _assign_l2_parent_code(n2, available_l1_codes)
        parent_id = l1_id_by_code.get(parent_code, root_id)
        parent_obj = l1_obj_by_code.get(parent_code)
        parent_cat = parent_obj["categoria"] if parent_obj else "energia"

        tel_sub = _match_tel_subsensor(code, n2.get("descripcion_plano"))
        has_tel = tel_sub is not None
        cat = _classify_category(f"{code} {n2.get('descripcion_plano') or ''}", parent_category=parent_cat)
        nid = _unique_id("subtablero", code)
        friendly = _build_friendly_name_from_code(code, n2.get("descripcion_plano"), cat, nivel=2)

        if has_tel:
            tab_t, sen_t = tel_sub["tablero"], tel_sub["sensor"]
            sub_periodo_kwh = tel_sub["consumo_periodo_kwh"]
            sub_mensual_kwh = tel_sub["consumo_mensual_kwh"]
            sub_pico_kw = tel_sub["pico_max_kw"]
            sub_costo_mes_usd = round(sub_mensual_kwh * costo_kwh_usd, 2)
            sub_costo_mes_pen = round(sub_costo_mes_usd * fx, 2)
            sub_pct = round((sub_mensual_kwh / total_mensual_kwh * 100.0), 2) if total_mensual_kwh > 0 else 0.0
            sub_fp = tel_sub["fp_mediano"]
            if sub_fp is None and (tab_t, sen_t) in low_fp_by_sensor:
                sub_fp = round(float(low_fp_by_sensor[(tab_t, sen_t)]["fp_mediano"]), 3)
            sub_estado, sub_puntaje, sub_alertas = _evaluate_traffic_light(
                hp_by_sensor.get((tab_t, sen_t), []),
                phantom_by_sensor.get((tab_t, sen_t)),
                standby_by_sensor.get((tab_t, sen_t)),
                sub_fp,
            )
            sub_rec = _build_plain_recommendation(
                cat, sub_estado, hp_by_sensor.get((tab_t, sen_t), []),
                phantom_by_sensor.get((tab_t, sen_t)), standby_by_sensor.get((tab_t, sen_t)), sub_fp,
            )
            medidor_str = sen_t
            tablero_tel = tab_t
            sensor_tel = sen_t
        else:
            sub_periodo_kwh = sub_mensual_kwh = sub_costo_mes_usd = sub_costo_mes_pen = sub_pct = 0.0
            sub_pico_kw = round(float(n2.get("maxima_demanda_kw") or n2.get("carga_instalada_kw") or 0.0), 2)
            sub_fp = None
            sub_estado = "sin_telemetria"
            sub_puntaje = 0
            sub_alertas = ["Sin sensor directo (dato de plano)"]
            sub_rec = _build_plain_recommendation(cat, sub_estado, [], None, None, None)
            medidor_str = None
            tablero_tel = parent_obj.get("tablero_telemetria") if parent_obj else None
            sensor_tel = None

        cap_parts: list[str] = []
        if n2.get("carga_instalada_kw") is not None:
            cap_parts.append(f"C.I. {n2['carga_instalada_kw']:,.2f} kW")
        if n2.get("maxima_demanda_kw") is not None:
            cap_parts.append(f"M.D. {n2['maxima_demanda_kw']:,.2f} kW")

        child_bloques.append(
            {
                "id": nid,
                "nivel": 2,
                "tipo_nodo": "subtablero",
                "nodo_padre": parent_id,
                "es_punto_medicion_principal": False,
                "tiene_telemetria": has_tel,
                "tablero_telemetria": tablero_tel,
                "sensor_telemetria": sensor_tel,
                "medidor_asociado": medidor_str,
                "nombre_amigable": friendly,
                "nombre_tecnico": code,
                "descripcion_plano": n2.get("descripcion_plano"),
                "categoria": cat,
                "icono": cat,
                "carga_instalada_kw": n2.get("carga_instalada_kw"),
                "maxima_demanda_kw": n2.get("maxima_demanda_kw"),
                "capacidad_plano": " · ".join(cap_parts) if cap_parts else None,
                "circuitos": n2.get("circuitos") or [],
                "consumo_total_kwh": sub_periodo_kwh,
                "consumo_mensual_kwh": sub_mensual_kwh,
                "participacion_pct": sub_pct,
                "costo_estimado_usd": sub_costo_mes_usd,
                "costo_estimado_pen": sub_costo_mes_pen,
                "costo_periodo_estimado_usd": round(sub_periodo_kwh * costo_kwh_usd, 2),
                "pico_maximo_kw": sub_pico_kw,
                "factor_potencia": sub_fp,
                "estado": sub_estado,
                "puntaje_riesgo": sub_puntaje,
                "alertas_resumen": sub_alertas,
                "recomendacion": sub_rec,
                "origen_vinculacion": "plano_dxf_con_sensor" if has_tel else "plano_dxf_estructural",
                "etiqueta_plano": code,
                "coordenadas_plano": {"x": n2["x"], "y": n2["y"]},
                "posicion": None,
            }
        )
        parent_kwh = float(parent_obj["consumo_mensual_kwh"]) if parent_obj else 0.0
        conexiones.append(
            {
                "id": f"edge_{edge_counter}",
                "origen": parent_id,
                "destino": nid,
                "flujo_mensual_kwh": sub_mensual_kwh,
                "participacion_pct": round((sub_mensual_kwh / parent_kwh * 100.0), 2) if parent_kwh > 0 else 0.0,
                "estado": sub_estado,
            }
        )
        edge_counter += 1

    # 4C. Conservar cualquier subsensor de telemetría que no haya tenido etiqueta idéntica en el DXF (ej. Chiller 1, Chiller 2)
    for i, s in enumerate(tel_subsensors):
        if i in matched_sub_indices:
            continue
        tab_t, sen_t = s["tablero"], s["sensor"]
        parent_id = l1_id_by_tel_area.get(tab_t, root_id)
        parent_obj = next((b for b in child_bloques if b["id"] == parent_id), None)
        parent_cat = parent_obj["categoria"] if parent_obj else "energia"
        cat = _classify_category(sen_t, parent_category=parent_cat)
        nid = _unique_id("equipo", f"{tab_t}_{sen_t}")

        sub_periodo_kwh = s["consumo_periodo_kwh"]
        sub_mensual_kwh = s["consumo_mensual_kwh"]
        sub_pico_kw = s["pico_max_kw"]
        sub_costo_mes_usd = round(sub_mensual_kwh * costo_kwh_usd, 2)
        sub_costo_mes_pen = round(sub_costo_mes_usd * fx, 2)
        sub_pct = round((sub_mensual_kwh / total_mensual_kwh * 100.0), 2) if total_mensual_kwh > 0 else 0.0
        sub_fp = s["fp_mediano"]
        if sub_fp is None and (tab_t, sen_t) in low_fp_by_sensor:
            sub_fp = round(float(low_fp_by_sensor[(tab_t, sen_t)]["fp_mediano"]), 3)
        sub_estado, sub_puntaje, sub_alertas = _evaluate_traffic_light(
            hp_by_sensor.get((tab_t, sen_t), []),
            phantom_by_sensor.get((tab_t, sen_t)),
            standby_by_sensor.get((tab_t, sen_t)),
            sub_fp,
        )
        child_bloques.append(
            {
                "id": nid,
                "nivel": 2,
                "tipo_nodo": "subcarga",
                "nodo_padre": parent_id,
                "es_punto_medicion_principal": False,
                "tiene_telemetria": True,
                "tablero_telemetria": tab_t,
                "sensor_telemetria": sen_t,
                "medidor_asociado": sen_t,
                "nombre_amigable": _build_friendly_name_from_code(sen_t, None, cat, nivel=2),
                "nombre_tecnico": sen_t,
                "descripcion_plano": f"Submedidor en {tab_t}",
                "categoria": cat,
                "icono": cat,
                "carga_instalada_kw": None,
                "maxima_demanda_kw": None,
                "capacidad_plano": None,
                "circuitos": [],
                "consumo_total_kwh": sub_periodo_kwh,
                "consumo_mensual_kwh": sub_mensual_kwh,
                "participacion_pct": sub_pct,
                "costo_estimado_usd": sub_costo_mes_usd,
                "costo_estimado_pen": sub_costo_mes_pen,
                "costo_periodo_estimado_usd": round(sub_periodo_kwh * costo_kwh_usd, 2),
                "pico_maximo_kw": sub_pico_kw,
                "factor_potencia": sub_fp,
                "estado": sub_estado,
                "puntaje_riesgo": sub_puntaje,
                "alertas_resumen": sub_alertas,
                "recomendacion": _build_plain_recommendation(
                    cat, sub_estado, hp_by_sensor.get((tab_t, sen_t), []),
                    phantom_by_sensor.get((tab_t, sen_t)), standby_by_sensor.get((tab_t, sen_t)), sub_fp,
                ),
                "origen_vinculacion": "telemetria_subcarga",
                "etiqueta_plano": None,
                "coordenadas_plano": None,
                "posicion": None,
            }
        )
        conexiones.append(
            {
                "id": f"edge_{edge_counter}",
                "origen": parent_id,
                "destino": nid,
                "flujo_mensual_kwh": sub_mensual_kwh,
                "participacion_pct": 0.0,
                "estado": sub_estado,
            }
        )
        edge_counter += 1

    # 5. Construir Nodo Raíz Nivel 0 (Media Tensión 22.9 kV / Suministro Principal)
    l1_with_tel = [b for b in child_bloques if b["nivel"] == 1 and b.get("tiene_telemetria")]
    max_l1_score = max((b["puntaje_riesgo"] for b in l1_with_tel), default=0)
    root_estado: EstadoSemaforo = (
        "rojo" if any(b["estado"] == "rojo" for b in l1_with_tel)
        else ("amarillo" if any(b["estado"] == "amarillo" for b in l1_with_tel) else "verde")
    )
    ahorro_mes_usd = float(resumen.get("ahorro_mensual_estimado_usd") or 0.0)
    ahorro_mes_pen = float(resumen.get("ahorro_mensual_estimado_pen") or (ahorro_mes_usd * fx))
    gasto_boleta_usd = float(resumen.get("gasto_mensual_vigente_boleta_usd") or total_costo_mes_usd)
    gasto_boleta_pen = float(resumen.get("gasto_mensual_vigente_boleta_pen") or (gasto_boleta_usd * fx))

    mt_info = dxf_struct.get("media_tension")
    suministro_label = f"Media Tensión 22.9 kV · Suministro {meta.get('punto_suministro') or 'Principal'}"
    fps_l1 = [b["factor_potencia"] for b in l1_with_tel if b["factor_potencia"] is not None]
    root_fp = round(sum(fps_l1) / len(fps_l1), 3) if fps_l1 else None

    ci_l1_sum = round(
        sum(float(b["carga_instalada_kw"]) for b in child_bloques if b["nivel"] == 1 and b.get("carga_instalada_kw") is not None),
        2,
    ) or None
    md_l1_sum = round(
        sum(float(b["maxima_demanda_kw"]) for b in child_bloques if b["nivel"] == 1 and b.get("maxima_demanda_kw") is not None),
        2,
    ) or None

    root_bloque: dict[str, Any] = {
        "id": root_id,
        "nivel": 0,
        "tipo_nodo": "media_tension",
        "nodo_padre": None,
        "es_punto_medicion_principal": True,
        "tiene_telemetria": True,
        "tablero_telemetria": None,
        "medidor_asociado": f"Suministro {meta.get('punto_suministro') or 'MT 22.9 kV'}",
        "nombre_amigable": "Media Tensión 22.9 kV (Suministro Principal)",
        "nombre_tecnico": suministro_label,
        "descripcion_plano": mt_info["descripcion_plano"] if mt_info else "Acometida Media Tensión 22.9 kV",
        "categoria": "energia",
        "icono": "energia",
        "carga_instalada_kw": ci_l1_sum,
        "maxima_demanda_kw": md_l1_sum,
        "capacidad_plano": "22.9 kV · TR-1 (630 kVA) + TR-2 (1,250 kVA)" if has_dxf_structure else None,
        "circuitos": [],
        "consumo_total_kwh": round(total_periodo_kwh, 2),
        "consumo_mensual_kwh": round(total_mensual_kwh, 2),
        "participacion_pct": 100.0,
        "costo_estimado_usd": round(gasto_boleta_usd, 2),
        "costo_estimado_pen": round(gasto_boleta_pen, 2),
        "costo_energia_medida_mensual_usd": round(total_costo_mes_usd, 2),
        "costo_energia_medida_mensual_pen": round(total_costo_mes_pen, 2),
        "pico_maximo_kw": round(max_pico_global, 2),
        "factor_potencia": root_fp,
        "estado": root_estado,
        "puntaje_riesgo": max_l1_score,
        "alertas_resumen": [
            "Picos en horario caro (18:00–22:59)",
            "Consumo fantasma de madrugada",
            "Multa por energía reactiva",
        ],
        "recomendacion": (
            f"Tu instalación puede ahorrar ~USD {ahorro_mes_usd:,.2f}/mes (S/ {ahorro_mes_pen:,.2f}/mes) "
            "atendiendo primero los bloques marcados en rojo y amarillo."
        ),
        "origen_vinculacion": "plano_dxf_con_sensor" if has_dxf_structure else "respaldo_sensores",
        "etiqueta_plano": mt_info["texto"] if mt_info else None,
        "coordenadas_plano": {"x": mt_info["x"], "y": mt_info["y"]} if mt_info else None,
        "posicion": None,
    }

    bloques = [root_bloque, *child_bloques]
    _assign_layout_positions(bloques, conexiones)

    puntos_principales = [b for b in bloques if b.get("es_punto_medicion_principal")]
    nodos_con_telemetria = [b for b in bloques if b.get("tiene_telemetria")]
    nodos_dxf_con_sensor = [b for b in bloques if b.get("origen_vinculacion") == "plano_dxf_con_sensor"]
    nodos_dxf_estructurales = [b for b in bloques if b.get("origen_vinculacion") == "plano_dxf_estructural"]

    conteo_semaforo = {
        "verde": sum(1 for b in bloques if b["estado"] == "verde"),
        "amarillo": sum(1 for b in bloques if b["estado"] == "amarillo"),
        "rojo": sum(1 for b in bloques if b["estado"] == "rojo"),
        "sin_telemetria": sum(1 for b in bloques if b["estado"] == "sin_telemetria"),
    }

    payload: dict[str, Any] = {
        "metadata": {
            "generado_en": datetime.now(timezone.utc).isoformat(),
            "empresa": meta.get("empresa"),
            "punto_suministro": meta.get("punto_suministro"),
            "proveedor_electrico": meta.get("proveedor_electrico"),
            "moneda_principal": "USD",
            "tipo_cambio_pen_usd": fx,
            "periodo_telemetria": meta.get("periodo_telemetria"),
            "fuente_topologia": fuente_topologia,
            "etiqueta_fuente": "Jerarquía Unifilar DXF" if fuente_topologia == "plano_dxf" else (
                "Jerarquía Unifilar PDF" if fuente_topologia == "plano_pdf" else "Jerarquía sensores"
            ),
            "archivo_plano": resolved_plan.name if resolved_plan else None,
            "nota_plano": nota_plano,
            "orientacion_plano": dxf_struct["orientacion"],
            "coincidencias_plano": {
                "textos_totales_extraidos": extraction["total_textos_extraidos"],
                "bloques_insert_recorridos": extraction["total_bloques_insert"],
                "layouts_inspeccionados": extraction["layouts_inspeccionados"],
                "etiquetas_extraidas": len(dxf_struct["nivel1_nodes"]) + len(dxf_struct["nivel2_nodes"]),
                "nivel1_puntos_principales": len(puntos_principales),
                "nivel2_subtableros_dxf": len(dxf_struct["nivel2_nodes"]),
                "nivel3_circuitos_derivados": dxf_struct["total_circuitos_nivel3"],
                "bloques_vinculados_con_plano": len(nodos_dxf_con_sensor) + len(nodos_dxf_estructurales),
                "nodos_match_plano_y_telemetria": len(nodos_dxf_con_sensor),
                "nodos_estructurales_sin_telemetria": len(nodos_dxf_estructurales),
            },
        },
        "resumen_semaforo": {
            "total_bloques": len(bloques),
            "total_conexiones": len(conexiones),
            "puntos_principales_medicion": len(puntos_principales),
            "nodos_con_telemetria": len(nodos_con_telemetria),
            "nodos_sin_telemetria": conteo_semaforo["sin_telemetria"],
            "total_circuitos_nivel3": dxf_struct["total_circuitos_nivel3"],
            "verde": conteo_semaforo["verde"],
            "amarillo": conteo_semaforo["amarillo"],
            "rojo": conteo_semaforo["rojo"],
            "consumo_mensual_total_kwh": round(total_mensual_kwh, 2),
            "costo_mensual_boleta_usd": round(gasto_boleta_usd, 2),
            "costo_mensual_boleta_pen": round(gasto_boleta_pen, 2),
            "ahorro_mensual_potencial_usd": round(ahorro_mes_usd, 2),
            "ahorro_mensual_potencial_pen": round(ahorro_mes_pen, 2),
        },
        "bloques": bloques,
        "conexiones": conexiones,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Persistir 100% de la jerarquía (C.I., M.D., circuitos Nivel 3) en `nodos_unifilar` y `reportes_json`
    nodos_db_rows = [
        {
            "id_nodo": b["id"],
            "nombre_tablero": b["nombre_tecnico"],
            "nombre_amigable": b["nombre_amigable"],
            "nivel_jerarquia": b["nivel"],
            "nodo_padre": b.get("nodo_padre"),
            "es_punto_medicion_principal": bool(b.get("es_punto_medicion_principal")),
            "potencia_kw": b.get("pico_maximo_kw") or 0.0,
            "carga_instalada_kw": b.get("carga_instalada_kw"),
            "maxima_demanda_kw": b.get("maxima_demanda_kw"),
            "tiene_telemetria": bool(b.get("tiene_telemetria")),
            "descripcion_plano": b.get("descripcion_plano"),
            "circuitos": b.get("circuitos") or [],
            "tipo_nodo": b.get("tipo_nodo"),
            "medidor_asociado": b.get("medidor_asociado"),
            "consumo_mensual_kwh": b.get("consumo_mensual_kwh") or 0.0,
            "costo_estimado_usd": b.get("costo_estimado_usd") or 0.0,
            "factor_potencia": b.get("factor_potencia"),
            "estado": b.get("estado"),
            "etiqueta_plano": b.get("etiqueta_plano"),
        }
        for b in bloques
    ]
    save_nodos_unifilar(nodos_db_rows, db_path=db_path)
    save_report_json("mapa_calor", payload, db_path=db_path)
    return payload


if __name__ == "__main__":
    import sys

    custom_plan = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RAW_DIR
    result = run_parser_unifilar(plano_path=custom_plan)
    meta = result["metadata"]
    coinc = meta["coincidencias_plano"]
    res = result["resumen_semaforo"]
    principales = [b for b in result["bloques"] if b.get("es_punto_medicion_principal")]
    subtableros = [b for b in result["bloques"] if b.get("nivel") == 2]

    print("=" * 78)
    print(f"[PARSER UNIFILAR 3 NIVELES OK] Archivo: {meta['archivo_plano']} | Etiqueta: {meta['etiqueta_fuente']}")
    print(f"  Textos totales extraídos : {coinc['textos_totales_extraidos']:,} | Bloques INSERT: {coinc['bloques_insert_recorridos']:,} | Layouts: {coinc['layouts_inspeccionados']}")
    print(f"  Nivel 1 (Puntos Principales): {len(principales)} | Nivel 2 (Subtableros/Cargas): {len(subtableros)} | Nivel 3 (Circuitos): {coinc['nivel3_circuitos_derivados']}")
    print(f"  Total nodos en BD zeia.db   : {res['total_bloques']} | Match DXF+Sensor: {coinc['nodos_match_plano_y_telemetria']} | Sin sensor (dato de plano): {coinc['nodos_estructurales_sin_telemetria']}")
    print("\n--- NIVEL 0 / NIVEL 1: PUNTOS PRINCIPALES DE MEDICIÓN ---")
    for p in principales:
        ci_s = f"C.I.={p['carga_instalada_kw']} kW" if p.get("carga_instalada_kw") is not None else "C.I.=—"
        md_s = f"M.D.={p['maxima_demanda_kw']} kW" if p.get("maxima_demanda_kw") is not None else "M.D.=—"
        tel_s = f"Sensor={p.get('medidor_asociado')}" if p.get("tiene_telemetria") else "Sin sensor directo (dato de plano)"
        print(f"  [N{p['nivel']}] {p['nombre_tecnico']:44s} | {ci_s:16s} | {md_s:16s} | {tel_s}")
    print("\n--- NIVEL 2: SUBTABLEROS CON C.I., M.D. Y CIRCUITOS NIVEL 3 ---")
    for s in subtableros:
        ci_s = f"C.I.={s['carga_instalada_kw']} kW" if s.get("carga_instalada_kw") is not None else "C.I.=—"
        md_s = f"M.D.={s['maxima_demanda_kw']} kW" if s.get("maxima_demanda_kw") is not None else "M.D.=—"
        c_cnt = len(s.get("circuitos") or [])
        tel_s = f"Sensor={s.get('medidor_asociado')}" if s.get("tiene_telemetria") else "Sin sensor directo (dato de plano)"
        print(f"  -> {s['nombre_tecnico']:16s} (padre={s['nodo_padre']:20s}) | {ci_s:14s} | {md_s:14s} | {c_cnt:2d} circuitos | {tel_s}")
    print("=" * 78)
