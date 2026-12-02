"""Módulo genérico de parseo de diagramas unifilares (DXF/PDF) y generación de Mapa de Calor.

Diseñado como producto SaaS multi-empresa (cero nombres fijos ni reglas específicas de cliente):
1. Extrae etiquetas de tableros, circuitos y coordenadas espaciales desde planos DXF (ezdxf)
   o PDF (PyMuPDF). Si el plano es binario DWG sin conversor o no fue subido, usa respaldo
   automático sin fallar.
2. Cruza automáticamente las etiquetas del plano contra los resultados de
   `data/processed/diagnostico_empresa.json` (y opcionalmente `consumo_horario.parquet`)
   mediante similitud léxica y tokens normalizados.
3. Si algún tablero no coincide exactamente o el plano es complejo, usa la jerarquía inferida
   de los sensores como respaldo garantizado para que el grafo nunca falle.
4. Genera `data/processed/mapa_calor.json` con bloques (nodos) y conexiones (aristas) didácticos
   para usuarios sin conocimientos técnicos: nombre amigable, categoría/ícono, consumo, costo en
   dinero, semáforo ("verde", "amarillo", "rojo") y recomendación sencilla para ahorrar dinero.
"""

from __future__ import annotations

import json
import re
import tempfile
import unicodedata
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal

import ezdxf
import polars as pl
import pymupdf

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_DIAGNOSTICO_PATH = Path("data/processed/diagnostico_empresa.json")
DEFAULT_PARQUET_PATH = Path("data/processed/consumo_horario.parquet")
DEFAULT_OUTPUT_PATH = Path("data/processed/mapa_calor.json")

CategoriaBloque = Literal["hvac", "iluminacion", "energia", "motor"]
EstadoSemaforo = Literal["verde", "amarillo", "rojo"]

# Palabras clave genéricas para identificar archivos PDF que corresponden a planos (y no boletas)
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

# Palabras vacías genéricas que no aportan identidad al cruzar nombres técnicos
STOPWORDS = {
    "de", "del", "la", "el", "los", "las", "y", "en", "con", "para", "por",
    "tablero", "tableros", "circuito", "circuitos", "subtablero", "panel",
    "llave", "general", "principal", "medidor", "sensor", "punto", "area",
}

# Diccionario semántico 100% genérico para clasificar categorías/íconos
HVAC_KEYWORDS = (
    "hvac", "climat", "aire", "acondic", "chiller", "enfriador", "uma", "umas",
    "ahu", "fancoil", "fan coil", "vrf", "vrv", "minisplit", "split", "refriger",
    "frio", "camara", "congel", "calefac", "ventil", "condensador", "evaporador",
    "tf-aa", "tf aa", "aa1", "aa2", "bahs", "bahp", "tf-vm", "tf vm", "extraccion",
)
ILUMINACION_KEYWORDS = (
    "ilumin", "alumbr", "luz", "luces", "lamp", "led", "lighting", "light",
    "foco", "reflector", "luminaria", "td-a", "tda", "fachada", "letrero",
)
MOTOR_KEYWORDS = (
    "motor", "motores", "bomba", "bombas", "pump", "compresor", "compressor",
    "ascensor", "elevador", "escalera", "faja", "banda", "transportador",
    "molino", "prensa", "torno", "cnc", "maquin", "fuerza", "td-f", "tdf",
    "td-fe", "tdfe", "ccm", "mcc", "variador", "vfd", "grua", "puente",
    "extractor", "ventilador", "hidroneum", "pozo",
)

# Patrones genéricos para detectar zonas o pisos en descripciones técnicas
ZONE_PATTERNS: list[tuple[str, str]] = [
    (r"\b(?:primer|1er|1ro|piso\s*1|nivel\s*1|p1)\b", "Piso 1"),
    (r"\b(?:segundo|2do|piso\s*2|nivel\s*2|p2)\b", "Piso 2"),
    (r"\b(?:tercer|3er|3ro|piso\s*3|nivel\s*3|p3)\b", "Piso 3"),
    (r"\b(?:cuarto|4to|piso\s*4|nivel\s*4|p4)\b", "Piso 4"),
    (r"\b(?:quinto|5to|piso\s*5|nivel\s*5|p5)\b", "Piso 5"),
    (r"\b(?:sotano|subsuelo)\s*(\d*)\b", "Sótano"),
    (r"\b(?:azotea|techo|rooftop)\b", "Azotea"),
    (r"\b(?:planta\s*baja|pb)\b", "Planta Baja"),
    (r"\b(?:planta\s*alta|pa)\b", "Planta Alta"),
    (r"\b(?:mezzanine|mezanine)\b", "Mezzanine"),
    (r"\b(?:nave\s*\d+)\b", ""),
    (r"\b(?:linea\s*\d+)\b", ""),
    (r"\b(?:zona\s*[a-z0-9]+)\b", ""),
]


def _normalize_text(text: str) -> str:
    """Convierte a minúsculas, elimina tildes y colapsa espacios."""
    nfkd = unicodedata.normalize("NFKD", text.strip().lower())
    no_accents = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", no_accents).strip()


def _slugify(text: str) -> str:
    """Genera un identificador limpio y estable para nodos y aristas."""
    norm = _normalize_text(text)
    slug = re.sub(r"[^a-z0-9]+", "_", norm).strip("_")
    return slug or "bloque"


def _tokenize(text: str) -> set[str]:
    """Extrae tokens alfanuméricos relevantes (incluyendo códigos compuestos como tg-tr1)."""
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


def _is_meaningful_cad_label(text: str) -> bool:
    """Filtra ruido típico de planos CAD/PDF (cotas, fechas, escalas, leyendas largas)."""
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) < 2 or len(clean) > 90:
        return False
    if not re.search(r"[A-Za-zÁÉÍÓÚáéíóúñÑ]", clean):
        return False
    # Descartar calibres puros, medidas, escalas o fechas
    if re.fullmatch(r"(?:esc\.?\s*)?\d+\s*[:/]\s*\d+", clean, flags=re.IGNORECASE):
        return False
    if re.fullmatch(r"\d+(?:\.\d+)?\s*(?:mm2?|cm|m|a|v|kv|kw|kva|hz|p|%)\b\.?", clean, flags=re.IGNORECASE):
        return False
    if re.fullmatch(r"\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}", clean):
        return False
    return True


def _clean_dxf_text(raw: str) -> str:
    """Limpia códigos de formato DXF residuales en textos MTEXT/TEXT."""
    text = raw.replace("\\P", " ").replace("\\~", " ").replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\{\\[^;]+;([^}]*)\}", r"\1", text)
    text = re.sub(r"\\[A-Za-z][^;]*;", "", text)
    text = text.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", text).strip()


def _extract_labels_from_dxf(dxf_path: Path) -> list[dict[str, Any]]:
    """Extrae textos y coordenadas (x, y) desde un archivo DXF usando ezdxf."""
    try:
        doc = ezdxf.readfile(str(dxf_path))
    except Exception:
        # Modo de recuperación de ezdxf para planos DXF con pequeños errores de auditoría
        doc, _auditor = ezdxf.recover.readfile(str(dxf_path))

    msp = doc.modelspace()
    labels: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()

    def _add_label(raw_text: str, x: float, y: float, layer: str) -> None:
        cleaned = _clean_dxf_text(raw_text)
        if not _is_meaningful_cad_label(cleaned):
            return
        key = (_normalize_text(cleaned), int(round(x / 5.0)), int(round(y / 5.0)))
        if key in seen:
            return
        seen.add(key)
        labels.append(
            {
                "texto": cleaned,
                "x": round(float(x), 2),
                "y": round(float(y), 2),
                "capa": layer,
            }
        )

    for entity in msp:
        dxftype = entity.dxftype()
        layer = str(getattr(entity.dxf, "layer", "0"))

        if dxftype == "TEXT":
            txt = entity.dxf.text or ""
            pos = getattr(entity.dxf, "insert", (0.0, 0.0, 0.0))
            _add_label(txt, pos[0], pos[1], layer)
        elif dxftype == "MTEXT":
            try:
                txt = entity.plain_text()
            except Exception:
                txt = getattr(entity, "text", "") or ""
            pos = getattr(entity.dxf, "insert", (0.0, 0.0, 0.0))
            _add_label(txt, pos[0], pos[1], layer)
        elif dxftype == "INSERT":
            # Atributos dentro de bloques insertados (muy común en cuadros de tableros eléctricos)
            for attrib in getattr(entity, "attribs", []):
                txt = getattr(attrib.dxf, "text", "") or ""
                pos = getattr(attrib.dxf, "insert", getattr(entity.dxf, "insert", (0.0, 0.0, 0.0)))
                _add_label(txt, pos[0], pos[1], layer)

    return labels


def _extract_labels_from_pdf(pdf_path: Path) -> list[dict[str, Any]]:
    """Extrae etiquetas de texto y coordenadas (x, y) desde un plano unifilar en PDF con PyMuPDF."""
    doc = pymupdf.open(str(pdf_path))
    labels: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()

    try:
        for page_idx, page in enumerate(doc):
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
                    if not _is_meaningful_cad_label(cleaned):
                        continue
                    bbox = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    x = float(bbox[0])
                    y = float(bbox[1]) + page_idx * (page_h + 100.0)
                    key = (_normalize_text(cleaned), int(round(x / 5.0)), int(round(y / 5.0)))
                    if key in seen:
                        continue
                    seen.add(key)
                    labels.append(
                        {
                            "texto": cleaned,
                            "x": round(x, 2),
                            "y": round(y, 2),
                            "capa": f"pagina_{page_idx + 1}",
                        }
                    )
    finally:
        doc.close()

    return labels


def _discover_plan_file(source: Path | None) -> Path | None:
    """Localiza un archivo de diagrama unifilar si se pasa un archivo o una carpeta."""
    if source is None:
        return None
    if source.is_file():
        return source
    if not source.is_dir():
        return None

    # Prioridad 1: archivos DXF
    dxf_files = sorted(source.glob("*.dxf"))
    if dxf_files:
        return dxf_files[0]

    # Prioridad 2: archivos PDF cuyo nombre indique que es un plano/diagrama (evita leer boletas)
    for pdf_file in sorted(source.glob("*.pdf")):
        norm_name = _normalize_text(pdf_file.name)
        if any(hint in norm_name for hint in PLAN_FILENAME_HINTS):
            return pdf_file

    # Prioridad 3: archivo DWG (se detecta para informar y aplicar respaldo automático si no hay ODA)
    dwg_files = sorted(source.glob("*.dwg"))
    if dwg_files:
        return dwg_files[0]

    return None


def _extract_plan_labels(plan_path: Path | None) -> tuple[list[dict[str, Any]], str, str]:
    """Extrae etiquetas del diagrama unifilar y retorna (labels, fuente_topologia, nota_plano)."""
    if plan_path is None:
        return (
            [],
            "respaldo_jerarquia_sensores",
            "No se adjuntó plano unifilar; mapa construido automáticamente desde la jerarquía inferida de sensores.",
        )

    ext = plan_path.suffix.lower()
    if ext == ".dxf":
        try:
            labels = _extract_labels_from_dxf(plan_path)
            if labels:
                return (
                    labels,
                    "plano_dxf",
                    f"Plano DXF '{plan_path.name}' procesado con ezdxf ({len(labels)} etiquetas extraídas).",
                )
            return (
                [],
                "respaldo_jerarquia_sensores",
                f"El plano DXF '{plan_path.name}' no contenía etiquetas de texto legibles; se usó la jerarquía inferida de sensores.",
            )
        except Exception as exc:
            return (
                [],
                "respaldo_jerarquia_sensores",
                f"No se pudo interpretar el DXF '{plan_path.name}' ({exc}); se aplicó respaldo automático de sensores.",
            )

    if ext == ".pdf":
        try:
            labels = _extract_labels_from_pdf(plan_path)
            if labels:
                return (
                    labels,
                    "plano_pdf",
                    f"Plano PDF '{plan_path.name}' procesado con PyMuPDF ({len(labels)} etiquetas extraídas).",
                )
            return (
                [],
                "respaldo_jerarquia_sensores",
                f"El plano PDF '{plan_path.name}' no contiene texto vectorial (posible escaneo); se aplicó respaldo automático de sensores.",
            )
        except Exception as exc:
            return (
                [],
                "respaldo_jerarquia_sensores",
                f"No se pudo interpretar el PDF '{plan_path.name}' ({exc}); se aplicó respaldo automático de sensores.",
            )

    if ext == ".dwg":
        # Intento opcional vía ODA File Converter si estuviera instalado en el servidor
        try:
            from ezdxf.addons import odafc

            if odafc.is_installed():
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_dxf = Path(tmpdir) / f"{plan_path.stem}.dxf"
                    odafc.convert(str(plan_path), str(tmp_dxf))
                    labels = _extract_labels_from_dxf(tmp_dxf)
                    if labels:
                        return (
                            labels,
                            "plano_dxf",
                            f"Plano DWG '{plan_path.name}' convertido a DXF y procesado ({len(labels)} etiquetas extraídas).",
                        )
        except Exception:
            pass

        return (
            [],
            "respaldo_jerarquia_sensores",
            (
                f"Se detectó un plano binario DWG ('{plan_path.name}'). Para lectura directa de planos CAD "
                "exporta a DXF o PDF; se utilizó automáticamente la jerarquía inferida de los sensores como respaldo."
            ),
        )

    return (
        [],
        "respaldo_jerarquia_sensores",
        f"Formato de plano '{ext}' no soportado directamente; se utilizó la jerarquía inferida de los sensores.",
    )


def _match_label_to_name(
    target_names: list[str],
    plan_labels: list[dict[str, Any]],
    threshold: float = 0.55,
) -> dict[str, Any] | None:
    """Encuentra la mejor etiqueta del plano que corresponda a un tablero o subcarga."""
    if not plan_labels:
        return None

    best_match: dict[str, Any] | None = None
    best_score = 0.0

    for target in target_names:
        if not target:
            continue
        t_norm = _normalize_text(target)
        t_tokens = _tokenize(target)

        for label in plan_labels:
            l_text = label["texto"]
            l_norm = _normalize_text(l_text)
            if not l_norm:
                continue

            # 1. Coincidencia exacta o por subcadena relevante
            if l_norm == t_norm:
                score = 1.0
            elif len(l_norm) >= 4 and (l_norm in t_norm or t_norm in l_norm):
                ratio_len = min(len(l_norm), len(t_norm)) / max(len(l_norm), len(t_norm))
                score = 0.72 + 0.25 * ratio_len
            else:
                l_tokens = _tokenize(l_text)
                if t_tokens and l_tokens:
                    inter = t_tokens & l_tokens
                    # Priorizar tokens técnicos con números o guiones (ej. tr1, td-a1, tf-aa)
                    weighted_inter = sum(1.5 if re.search(r"[\d\-]", tok) else 1.0 for tok in inter)
                    weighted_min = sum(
                        1.5 if re.search(r"[\d\-]", tok) else 1.0
                        for tok in (t_tokens if len(t_tokens) <= len(l_tokens) else l_tokens)
                    )
                    token_score = (weighted_inter / weighted_min) if weighted_min > 0 else 0.0
                else:
                    token_score = 0.0

                seq_score = SequenceMatcher(None, t_norm, l_norm).ratio()
                score = max(token_score * 0.92, seq_score * 0.85)

            # Penalizar conflictos numéricos explícitos (evita cruzar "Chiller 1" con "Chiller 2" o "TD-A1" con "TD-A2")
            t_nums = set(re.findall(r"\d+", t_norm))
            l_nums = set(re.findall(r"\d+", l_norm))
            if t_nums and l_nums and not (t_nums & l_nums):
                score *= 0.4

            if score > best_score:
                best_score = score
                best_match = {
                    "etiqueta_plano": l_text,
                    "confianza": round(min(1.0, score), 3),
                    "x": label["x"],
                    "y": label["y"],
                }

    if best_match and best_score >= threshold:
        return best_match
    return None


def _classify_category(text: str, parent_category: CategoriaBloque | None = None) -> CategoriaBloque:
    """Clasifica genéricamente un bloque en una de las 4 categorías/íconos estándar."""
    norm = _normalize_text(text)

    if any(kw in norm for kw in HVAC_KEYWORDS):
        return "hvac"
    if any(kw in norm for kw in ILUMINACION_KEYWORDS):
        return "iluminacion"
    if any(kw in norm for kw in MOTOR_KEYWORDS):
        return "motor"

    # Si es una subcarga de un tablero HVAC o Iluminación sin palabra clave propia, hereda contexto
    if parent_category in ("hvac", "iluminacion", "motor"):
        return parent_category

    return "energia"


def _extract_zone_hint(text: str) -> str | None:
    """Extrae una referencia amigable de piso o zona si existe en el nombre técnico."""
    norm = _normalize_text(text)
    for pattern, friendly in ZONE_PATTERNS:
        m = re.search(pattern, norm, flags=re.IGNORECASE)
        if m:
            if friendly:
                suffix = f" {m.group(1)}" if m.lastindex and m.group(1) else ""
                return f"{friendly}{suffix}".strip()
            return m.group(0).strip().title()
    return None


def _build_friendly_name(
    raw_name: str,
    categoria: CategoriaBloque,
    nivel: int,
    parent_friendly: str | None = None,
) -> str:
    """Traduce códigos eléctricos técnicos a nombres didácticos para personas no técnicas."""
    if nivel == 0:
        return "Tablero General (Suministro Principal)"

    norm = _normalize_text(raw_name)
    zone = _extract_zone_hint(raw_name)

    # Reglas específicas de equipos universales (sin nombres propios de ninguna empresa)
    m_chiller = re.search(r"\bchiller\s*([a-z0-9\-]*)", norm)
    if m_chiller:
        num = m_chiller.group(1).upper()
        return f"Enfriador de Aire (Chiller {num})".strip() if num else "Enfriador de Aire (Chiller)"

    m_uma = re.search(r"\bumas?\s*([a-z0-9\-]*)", norm)
    if m_uma:
        num = m_uma.group(1).upper()
        return f"Manejadora de Aire (UMA {num})".strip() if num else "Manejadora de Aire (UMA)"

    if "bahs" in norm or "bahp" in norm or "bomba" in norm or "pump" in norm:
        tag = re.sub(r"^(?:tf|td)[\s\-]+", "", raw_name.strip(), flags=re.IGNORECASE)
        return f"Bombas de Agua ({tag})" if tag and tag.lower() != "bomba" else "Sistema de Bombeo"

    if "ascensor" in norm or "elevador" in norm:
        return f"Ascensores — {zone}" if zone else "Ascensores y Elevadores"

    if "compresor" in norm or "compressor" in norm:
        return f"Compresores — {zone}" if zone else "Compresores"

    # Categorías principales
    if categoria == "hvac":
        if nivel == 1:
            return f"Climatización / HVAC — {zone}" if zone else "Climatización / HVAC"
        if "subtd" in norm or "subtablero" in norm:
            return "Subtablero de Climatización"
        if "vm" in norm or "ventil" in norm or "extract" in norm:
            return "Ventilación y Extracción"
        return f"Equipo de Climatización ({raw_name.strip()})"

    if categoria == "iluminacion":
        if zone:
            return f"Iluminación — {zone}"
        return "Iluminación" if nivel == 1 else f"Circuito de Iluminación ({raw_name.strip()})"

    if categoria == "motor":
        if "emerg" in norm or "td-fe" in norm:
            return "Fuerza y Equipos de Emergencia"
        if zone:
            return f"Motores y Fuerza — {zone}"
        return "Motores y Fuerza" if nivel == 1 else f"Equipo de Fuerza ({raw_name.strip()})"

    # Categoría "energia"
    if "tta" in norm or "transferencia" in norm:
        return "Tablero de Transferencia y Red"
    if "tge" in norm or "emergencia" in norm:
        return "Tablero General de Emergencia"
    if "ups" in norm or "respaldo" in norm:
        return "Respaldo Eléctrico (UPS)"
    if "red normal" in norm:
        return "Alimentación Red Normal"
    if "subestacion" in norm or "transformador" in norm:
        return "Subestación / Transformador"
    if "tg" in norm or "general" in norm:
        return f"Tablero General — {zone}" if zone else "Tablero General"

    # Limpieza general si es un nombre libre descriptivo de otra empresa
    cleaned = re.sub(r"\s+", " ", raw_name).strip()
    if parent_friendly and cleaned.lower() == parent_friendly.lower():
        return f"Circuito {cleaned}"
    return cleaned


def _evaluate_traffic_light(
    hp_events: list[dict[str, Any]],
    phantom_info: dict[str, Any] | None,
    standby_info: dict[str, Any] | None,
    fp_mediano: float | None,
    has_severe_sub_fp: bool = False,
) -> tuple[EstadoSemaforo, int, list[str]]:
    """Calcula el estado tipo semáforo ('verde', 'amarillo', 'rojo') y puntaje de riesgo (0-100)."""
    score = 0
    alertas: list[str] = []

    # 1. Picos atípicos en Hora Punta (18:00 - 22:59)
    if hp_events:
        max_exceso_kw = max(float(e.get("exceso_kw") or 0.0) for e in hp_events)
        if len(hp_events) >= 3 or max_exceso_kw >= 50.0:
            score += 45
        else:
            score += 30
        alertas.append(f"Picos en hora punta (+{max_exceso_kw:.1f} kW)")

    # 2. Consumo fantasma nocturno (00:00 - 05:59)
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

    # 3. Standby nocturno crónico
    if standby_info:
        score += 30
        carga_noct = float(standby_info.get("carga_nocturna_mediana_kw") or 0.0)
        alertas.append(f"Equipos encendidos toda la noche ({carga_noct:.1f} kW)")

    # 4. Factor de potencia bajo (multas por energía reactiva)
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
    """Genera una recomendación corta en lenguaje sencillo (sin jerga técnica) para ahorrar dinero."""
    if estado == "verde":
        return (
            "Consumo estable y sin desperdicios relevantes. Mantén los horarios actuales "
            "y realiza mantenimientos preventivos periódicos."
        )

    parts: list[str] = []

    if hp_events:
        if categoria == "hvac":
            parts.append(
                "Evita encender todos los equipos de aire acondicionado al mismo tiempo entre "
                "las 6:00 p. m. y 11:00 p. m. (horario más caro) y sube 1 °C el termostato en hora punta."
            )
        elif categoria == "motor":
            parts.append(
                "Escalonar el encendido de motores y máquinas pesadas fuera del horario caro "
                "(6:00 p. m. a 11:00 p. m.) reducirá el cobro por potencia máxima."
            )
        else:
            parts.append(
                "Reprograma cargas no esenciales fuera de las 6:00 p. m. a 11:00 p. m. para evitar "
                "picos que encarecen toda la factura mensual."
            )

    if phantom_info:
        ahorro_usd = float(phantom_info.get("costo_mensual_desperdicio_usd") or 0.0)
        ahorro_txt = f" (~USD {ahorro_usd:,.0f}/mes)" if ahorro_usd >= 10 else ""
        if categoria == "iluminacion":
            parts.append(
                f"Se detectaron luces encendidas de madrugada (00:00–06:00). Instalar temporizadores "
                f"o sensores de movimiento ahorra dinero directo{ahorro_txt}."
            )
        elif categoria == "hvac":
            parts.append(
                f"Hay climatización operando fuera de horario comercial. Programar el apagado automático "
                f"de madrugada evita desperdicios{ahorro_txt}."
            )
        else:
            parts.append(
                f"Se detectó consumo inusual de madrugada (00:00–06:00). Auditar qué equipos quedan "
                f"encendidos y automatizar su apagado ahorra{ahorro_txt}."
            )

    if standby_info and not phantom_info:
        parts.append(
            "Varios equipos permanecen encendidos toda la noche sin necesidad; implementar una rutina "
            "de apagado al cierre reducirá tu gasto mensual."
        )

    if (fp_mediano is not None and fp_mediano < 0.90) or has_severe_sub_fp:
        if categoria in ("hvac", "motor"):
            parts.append(
                "Estos equipos generan recargos extra en tu recibo por energía reactiva; calibrar "
                "o instalar un banco de condensadores eliminará esa multa."
            )
        else:
            parts.append(
                "Revisa la compensación eléctrica (condensadores) de este tablero para dejar de pagar "
                "multas por energía reactiva en la boleta."
            )

    if not parts:
        return "Revisa los horarios de operación de este tablero para reducir consumos en horas pico."

    # Mantener recomendación concisa (máximo 2 ideas claras)
    return " ".join(parts[:2])


def _load_parquet_enrichment(parquet_path: Path | None) -> dict[tuple[str, str], dict[str, Any]]:
    """Opcionalmente lee consumo_horario.parquet para enriquecer subcargas con FP y kWh del periodo."""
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


def _ensure_unique_friendly_names(bloques: list[dict[str, Any]]) -> None:
    """Garantiza que no haya dos bloques con exactamente el mismo nombre amigable."""
    counts: dict[str, int] = {}
    for b in bloques:
        name = b["nombre_amigable"]
        counts[name] = counts.get(name, 0) + 1

    for b in bloques:
        name = b["nombre_amigable"]
        if counts.get(name, 0) > 1 and b["nivel"] > 0:
            short_code = b["nombre_tecnico"].split("(")[0].strip()
            if short_code and short_code.lower() not in name.lower():
                b["nombre_amigable"] = f"{name} ({short_code})"


def _assign_layout_positions(bloques: list[dict[str, Any]], conexiones: list[dict[str, Any]]) -> None:
    """Asigna posiciones (x, y) limpias en árbol para nodos sin coordenadas directas del plano."""
    by_id = {b["id"]: b for b in bloques}
    children_map: dict[str, list[str]] = {}
    for edge in conexiones:
        children_map.setdefault(edge["origen"], []).append(edge["destino"])

    nivel_1 = [b for b in bloques if b["nivel"] == 1]
    spacing_x_l1 = 340.0
    spacing_x_l2 = 240.0

    # Posicionar Nivel 1 centrado alrededor de x=0..N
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

        # Distribuir hijos debajo de su padre sin solaparse
        start_x = max(cursor_l2_x, parent["posicion"]["x"] - ((len(kids) - 1) * spacing_x_l2) / 2.0)
        for k_idx, child in enumerate(kids):
            cx = round(start_x + k_idx * spacing_x_l2, 2)
            if child["posicion"] is None:
                child["posicion"] = {"x": cx, "y": 460.0}
            cursor_l2_x = max(cursor_l2_x, cx + spacing_x_l2)


def run_parser_unifilar(
    plano_path: str | Path | None = DEFAULT_RAW_DIR,
    diagnostico_path: str | Path = DEFAULT_DIAGNOSTICO_PATH,
    parquet_path: str | Path | None = DEFAULT_PARQUET_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Ejecuta el cruce unifilar + diagnóstico ML y guarda data/processed/mapa_calor.json."""
    diag_file = Path(diagnostico_path)
    if not diag_file.exists():
        raise FileNotFoundError(
            f"No se encontró {diag_file}. Ejecuta motor_ml.py antes de generar el mapa de calor."
        )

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

    # 1. Descubrir y extraer etiquetas del diagrama unifilar (DXF o PDF, o fallback seguro)
    resolved_plan = _discover_plan_file(Path(plano_path) if plano_path is not None else None)
    plan_labels, fuente_topologia, nota_plano = _extract_plan_labels(resolved_plan)

    # 2. Enriquecimiento opcional desde Parquet (para FP y kWh exactos en subcargas)
    pq_stats = _load_parquet_enrichment(Path(parquet_path) if parquet_path is not None else None)

    # 3. Indexar anomalías y calidad de energía por (tablero, sensor) y por tablero
    phantom_by_sensor: dict[tuple[str, str], dict[str, Any]] = {}
    phantom_by_tablero: dict[str, dict[str, Any]] = {}
    for item in anomalias.get("top_sensores_consumo_fantasma_nocturno", []):
        tab = str(item.get("tablero", ""))
        sen = str(item.get("sensor", ""))
        phantom_by_sensor[(tab, sen)] = item
        prev = phantom_by_tablero.get(tab)
        # Preferir alimentador principal o el mayor desperdicio dentro del tablero
        if prev is None or (
            bool(item.get("es_alimentador_principal")) and not bool(prev.get("es_alimentador_principal"))
        ) or (
            float(item.get("costo_mensual_desperdicio_usd") or 0.0)
            > float(prev.get("costo_mensual_desperdicio_usd") or 0.0)
        ):
            phantom_by_tablero[tab] = item

    standby_by_sensor: dict[tuple[str, str], dict[str, Any]] = {}
    standby_by_tablero: dict[str, dict[str, Any]] = {}
    for item in anomalias.get("sensores_con_standby_nocturno_cronico", []):
        tab = str(item.get("tablero", ""))
        sen = str(item.get("sensor", ""))
        standby_by_sensor[(tab, sen)] = item
        standby_by_tablero.setdefault(tab, item)

    hp_by_sensor: dict[tuple[str, str], list[dict[str, Any]]] = {}
    hp_by_tablero: dict[str, list[dict[str, Any]]] = {}
    for ev in anomalias.get("top_picos_atipicos_hora_punta", []):
        tab = str(ev.get("tablero", ""))
        sen = str(ev.get("sensor", ""))
        hp_by_sensor.setdefault((tab, sen), []).append(ev)
        hp_by_tablero.setdefault(tab, []).append(ev)

    low_fp_by_sensor: dict[tuple[str, str], dict[str, Any]] = {}
    severe_sub_fp_tableros: set[str] = set()
    for item in calidad.get("sensores_con_bajo_factor_potencia", []):
        tab = str(item.get("tablero", ""))
        sen = str(item.get("sensor", ""))
        low_fp_by_sensor[(tab, sen)] = item
        if float(item.get("fp_mediano") or 1.0) < 0.70:
            severe_sub_fp_tableros.add(tab)

    top_feeders_by_tablero: dict[str, list[str]] = {}
    for f in meta.get("alimentadores_top_level_inferidos", []):
        top_feeders_by_tablero.setdefault(str(f.get("tablero", "")), []).append(str(f.get("sensor", "")))

    # 4. Construir nodos (bloques) y aristas (conexiones)
    bloques: list[dict[str, Any]] = []
    conexiones: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    def _unique_id(prefix: str, raw: str) -> str:
        base = f"{prefix}_{_slugify(raw)}"
        candidate = base
        idx = 2
        while candidate in used_ids:
            candidate = f"{base}_{idx}"
            idx += 1
        used_ids.add(candidate)
        return candidate

    root_id = "suministro_principal"
    used_ids.add(root_id)

    bloques_con_plano = 0
    bloques_con_respaldo = 0

    total_periodo_kwh = sum(float(a.get("consumo_periodo_kwh") or 0.0) for a in areas)
    total_mensual_kwh = sum(float(a.get("consumo_mensual_promedio_kwh") or 0.0) for a in areas)
    total_costo_mes_usd = sum(float(a.get("costo_energia_mensual_estimado_usd") or 0.0) for a in areas)
    total_costo_mes_pen = sum(float(a.get("costo_energia_mensual_estimado_pen") or 0.0) for a in areas)
    max_pico_global = max((float(a.get("pico_maximo_kw") or 0.0) for a in areas), default=0.0)

    # Intentar vincular el nodo raíz con una etiqueta del plano (ej. Suministro / Media Tensión / Subestación)
    root_match = _match_label_to_name(
        [
            "Tablero General",
            "Suministro",
            "Subestacion",
            "Transformador",
            str(meta.get("punto_suministro") or ""),
        ],
        plan_labels,
        threshold=0.65,
    )
    if root_match:
        bloques_con_plano += 1
    else:
        bloques_con_respaldo += 1

    # Primero construimos Nivel 1 (Tableros/Áreas) y Nivel 2 (Subcargas)
    child_bloques: list[dict[str, Any]] = []
    edge_counter = 1

    for area in areas:
        area_raw = str(area.get("area_tablero", "Tablero"))
        feeders = top_feeders_by_tablero.get(area_raw, [])
        match_area = _match_label_to_name([area_raw, *feeders], plan_labels, threshold=0.55)
        if match_area:
            bloques_con_plano += 1
        else:
            bloques_con_respaldo += 1

        categoria = _classify_category(area_raw)
        nombre_amigable = _build_friendly_name(area_raw, categoria, nivel=1)
        area_id = _unique_id("tablero", area_raw)

        consumo_periodo = round(float(area.get("consumo_periodo_kwh") or 0.0), 2)
        consumo_mensual = round(float(area.get("consumo_mensual_promedio_kwh") or 0.0), 2)
        participacion = round(float(area.get("participacion_pct") or 0.0), 2)
        costo_mes_usd = round(float(area.get("costo_energia_mensual_estimado_usd") or 0.0), 2)
        costo_mes_pen = round(float(area.get("costo_energia_mensual_estimado_pen") or (costo_mes_usd * fx)), 2)
        costo_periodo_usd = round(consumo_periodo * costo_kwh_usd, 2)
        pico_kw = round(float(area.get("pico_maximo_kw") or 0.0), 2)
        fp_val = area.get("factor_potencia_mediano")
        fp_med = round(float(fp_val), 3) if fp_val is not None else None

        area_hp_events = hp_by_tablero.get(area_raw, [])
        area_phantom = phantom_by_tablero.get(area_raw)
        area_standby = standby_by_tablero.get(area_raw)
        has_sub_fp = area_raw in severe_sub_fp_tableros

        estado, puntaje, alertas = _evaluate_traffic_light(
            hp_events=area_hp_events,
            phantom_info=area_phantom,
            standby_info=area_standby,
            fp_mediano=fp_med,
            has_severe_sub_fp=has_sub_fp,
        )
        recomendacion = _build_plain_recommendation(
            categoria=categoria,
            estado=estado,
            hp_events=area_hp_events,
            phantom_info=area_phantom,
            standby_info=area_standby,
            fp_mediano=fp_med,
            has_severe_sub_fp=has_sub_fp,
        )

        child_bloques.append(
            {
                "id": area_id,
                "nivel": 1,
                "tipo_nodo": "tablero",
                "nombre_amigable": nombre_amigable,
                "nombre_tecnico": area_raw,
                "categoria": categoria,
                "icono": categoria,
                "consumo_total_kwh": consumo_periodo,
                "consumo_mensual_kwh": consumo_mensual,
                "participacion_pct": participacion,
                "costo_estimado_usd": costo_mes_usd,
                "costo_estimado_pen": costo_mes_pen,
                "costo_periodo_estimado_usd": costo_periodo_usd,
                "pico_maximo_kw": pico_kw,
                "factor_potencia": fp_med,
                "estado": estado,
                "puntaje_riesgo": puntaje,
                "alertas_resumen": alertas,
                "recomendacion": recomendacion,
                "origen_vinculacion": "plano_unifilar" if match_area else "respaldo_sensores",
                "etiqueta_plano": match_area["etiqueta_plano"] if match_area else None,
                "coordenadas_plano": {"x": match_area["x"], "y": match_area["y"]} if match_area else None,
                "posicion": None,
            }
        )

        conexiones.append(
            {
                "id": f"edge_{edge_counter}",
                "origen": root_id,
                "destino": area_id,
                "flujo_mensual_kwh": consumo_mensual,
                "participacion_pct": participacion,
                "estado": estado,
            }
        )
        edge_counter += 1

        # Subcargas principales (Nivel 2) dentro del tablero
        for sub in area.get("principales_subcargas", []):
            sensor_raw = str(sub.get("sensor", "Subcarga"))
            match_sub = _match_label_to_name([sensor_raw], plan_labels, threshold=0.58)
            if match_sub:
                bloques_con_plano += 1
            else:
                bloques_con_respaldo += 1

            sub_cat = _classify_category(sensor_raw, parent_category=categoria)
            sub_friendly = _build_friendly_name(
                sensor_raw,
                sub_cat,
                nivel=2,
                parent_friendly=nombre_amigable,
            )
            sub_id = _unique_id("equipo", f"{area_raw}_{sensor_raw}")

            sub_mensual_kwh = round(float(sub.get("consumo_mensual_promedio_kwh") or 0.0), 2)
            pq = pq_stats.get((area_raw, sensor_raw), {})
            sub_periodo_kwh = pq.get("consumo_periodo_kwh", round(sub_mensual_kwh * meses_periodo, 2))
            sub_pico_kw = round(float(sub.get("pico_max_kw") or pq.get("pico_max_kw") or 0.0), 2)
            sub_costo_mes_usd = round(sub_mensual_kwh * costo_kwh_usd, 2)
            sub_costo_mes_pen = round(sub_costo_mes_usd * fx, 2)
            sub_costo_periodo_usd = round(sub_periodo_kwh * costo_kwh_usd, 2)
            sub_pct_planta = round((sub_mensual_kwh / total_mensual_kwh * 100.0), 2) if total_mensual_kwh > 0 else 0.0

            sub_fp = pq.get("fp_mediano")
            if sub_fp is None and (area_raw, sensor_raw) in low_fp_by_sensor:
                sub_fp = round(float(low_fp_by_sensor[(area_raw, sensor_raw)]["fp_mediano"]), 3)

            sub_hp = hp_by_sensor.get((area_raw, sensor_raw), [])
            sub_phantom = phantom_by_sensor.get((area_raw, sensor_raw))
            sub_standby = standby_by_sensor.get((area_raw, sensor_raw))

            sub_estado, sub_puntaje, sub_alertas = _evaluate_traffic_light(
                hp_events=sub_hp,
                phantom_info=sub_phantom,
                standby_info=sub_standby,
                fp_mediano=sub_fp,
            )
            sub_rec = _build_plain_recommendation(
                categoria=sub_cat,
                estado=sub_estado,
                hp_events=sub_hp,
                phantom_info=sub_phantom,
                standby_info=sub_standby,
                fp_mediano=sub_fp,
            )

            child_bloques.append(
                {
                    "id": sub_id,
                    "nivel": 2,
                    "tipo_nodo": "subcarga",
                    "nombre_amigable": sub_friendly,
                    "nombre_tecnico": sensor_raw,
                    "categoria": sub_cat,
                    "icono": sub_cat,
                    "consumo_total_kwh": sub_periodo_kwh,
                    "consumo_mensual_kwh": sub_mensual_kwh,
                    "participacion_pct": sub_pct_planta,
                    "costo_estimado_usd": sub_costo_mes_usd,
                    "costo_estimado_pen": sub_costo_mes_pen,
                    "costo_periodo_estimado_usd": sub_costo_periodo_usd,
                    "pico_maximo_kw": sub_pico_kw,
                    "factor_potencia": sub_fp,
                    "estado": sub_estado,
                    "puntaje_riesgo": sub_puntaje,
                    "alertas_resumen": sub_alertas,
                    "recomendacion": sub_rec,
                    "origen_vinculacion": "plano_unifilar" if match_sub else "respaldo_sensores",
                    "etiqueta_plano": match_sub["etiqueta_plano"] if match_sub else None,
                    "coordenadas_plano": {"x": match_sub["x"], "y": match_sub["y"]} if match_sub else None,
                    "posicion": None,
                }
            )

            conexiones.append(
                {
                    "id": f"edge_{edge_counter}",
                    "origen": area_id,
                    "destino": sub_id,
                    "flujo_mensual_kwh": sub_mensual_kwh,
                    "participacion_pct": round((sub_mensual_kwh / consumo_mensual * 100.0), 2) if consumo_mensual > 0 else 0.0,
                    "estado": sub_estado,
                }
            )
            edge_counter += 1

    # 5. Construir nodo raíz (Suministro Principal) resumiendo el estado global
    l1_bloques = [b for b in child_bloques if b["nivel"] == 1]
    max_l1_score = max((b["puntaje_riesgo"] for b in l1_bloques), default=0)
    if any(b["estado"] == "rojo" for b in l1_bloques):
        root_estado: EstadoSemaforo = "rojo"
    elif any(b["estado"] == "amarillo" for b in l1_bloques):
        root_estado = "amarillo"
    else:
        root_estado = "verde"

    ahorro_mes_usd = float(resumen.get("ahorro_mensual_estimado_usd") or 0.0)
    ahorro_mes_pen = float(resumen.get("ahorro_mensual_estimado_pen") or (ahorro_mes_usd * fx))
    gasto_boleta_usd = float(resumen.get("gasto_mensual_vigente_boleta_usd") or total_costo_mes_usd)
    gasto_boleta_pen = float(resumen.get("gasto_mensual_vigente_boleta_pen") or (gasto_boleta_usd * fx))

    root_alertas: list[str] = []
    if anomalias.get("resumen_conteos", {}).get("total_picos_en_hora_punta", 0) > 0:
        root_alertas.append("Picos en horario caro (18:00–22:59)")
    if anomalias.get("resumen_conteos", {}).get("total_horas_fantasma_nocturno", 0) > 0:
        root_alertas.append("Consumo fantasma de madrugada")
    if float(calidad.get("penalidad_reactiva_inductiva_mensual_promedio_usd") or 0.0) > 0:
        root_alertas.append("Multa por energía reactiva")

    if ahorro_mes_usd > 0:
        root_rec = (
            f"Tu instalación puede ahorrar ~USD {ahorro_mes_usd:,.2f}/mes (S/ {ahorro_mes_pen:,.2f}/mes) "
            "atendiendo primero los bloques marcados en rojo y amarillo."
        )
    else:
        root_rec = "Tu instalación opera de manera balanceada. Continúa monitoreando tus picos horarios."

    suministro_label = f"Suministro {meta['punto_suministro']}" if meta.get("punto_suministro") else "Acometida Principal"
    fps_l1 = [b["factor_potencia"] for b in l1_bloques if b["factor_potencia"] is not None]
    root_fp = round(sum(fps_l1) / len(fps_l1), 3) if fps_l1 else None

    root_bloque: dict[str, Any] = {
        "id": root_id,
        "nivel": 0,
        "tipo_nodo": "general",
        "nombre_amigable": "Tablero General (Suministro Principal)",
        "nombre_tecnico": suministro_label,
        "categoria": "energia",
        "icono": "energia",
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
        "alertas_resumen": root_alertas,
        "recomendacion": root_rec,
        "origen_vinculacion": "plano_unifilar" if root_match else "respaldo_sensores",
        "etiqueta_plano": root_match["etiqueta_plano"] if root_match else None,
        "coordenadas_plano": {"x": root_match["x"], "y": root_match["y"]} if root_match else None,
        "posicion": None,
    }

    bloques = [root_bloque, *child_bloques]
    _ensure_unique_friendly_names(bloques)
    _assign_layout_positions(bloques, conexiones)

    conteo_semaforo = {
        "verde": sum(1 for b in bloques if b["estado"] == "verde"),
        "amarillo": sum(1 for b in bloques if b["estado"] == "amarillo"),
        "rojo": sum(1 for b in bloques if b["estado"] == "rojo"),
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
            "archivo_plano": resolved_plan.name if resolved_plan else None,
            "nota_plano": nota_plano,
            "coincidencias_plano": {
                "etiquetas_extraidas": len(plan_labels),
                "bloques_vinculados_con_plano": bloques_con_plano,
                "bloques_con_respaldo_sensores": bloques_con_respaldo,
            },
        },
        "resumen_semaforo": {
            "total_bloques": len(bloques),
            "total_conexiones": len(conexiones),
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
    return payload


if __name__ == "__main__":
    result = run_parser_unifilar()
    res = result["resumen_semaforo"]
    print(f"[PARSER UNIFILAR OK] Mapa de calor guardado en {DEFAULT_OUTPUT_PATH}")
    print(f"  Fuente topología: {result['metadata']['fuente_topologia']} ({result['metadata']['nota_plano']})")
    print(
        f"  Bloques: {res['total_bloques']} (rojo={res['rojo']}, amarillo={res['amarillo']}, verde={res['verde']}) | "
        f"Conexiones: {res['total_conexiones']}"
    )
