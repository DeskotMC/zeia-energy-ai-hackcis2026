"""Chatbot Híbrido Inteligente de Zeia Energy AI (Gemini 2.5 Flash + Respaldo Local TF-IDF).

Características clave:
- Carga GEMINI_API_KEY automáticamente desde `.env` (vía `python-dotenv`) o variable de entorno,
  y acepta opcionalmente una `api_key` enviada desde el panel web (guardada solo en localStorage).
- Lee siempre desde disco los 3 JSON más recientes de la empresa cargada:
  * data/processed/diagnostico_empresa.json
  * data/processed/mapa_calor.json
  * data/processed/tarifa_actual.json
  * (opcional) data/processed/consumo_horario.parquet para detallar sensores inactivos.
- Si hay clave de Gemini: usa `gemini-2.5-flash` devolviendo JSON estructurado:
  `{"respuesta": "...", "sugerencias": ["...", "...", "..."]}` en español natural, cálido y
  conciso (3-4 líneas, sin símbolos ni Markdown) para lectura fluida por voz neuronal.
- Si NO hay clave o la API devuelve error: cae silenciosamente al motor local TF-IDF + similitud
  coseno (Scikit-Learn) con intenciones conversacionales (saludos, agradecimientos, identidad),
  detección dinámica de tableros/áreas, comparaciones y consultas de boletas/tarifas, devolviendo
  siempre 3 `sugerencias` dinámicas para los botones rápidos del frontend.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.app.database import (
    append_chat_message,
    build_chat_db_context,
    get_chat_history,
    get_connection,
    get_report_json,
    init_db,
)
from backend.app.ingesta import DEFAULT_OUTPUT_PATH as PARQUET_PATH
from backend.app.motor_ml import DEFAULT_OUTPUT_PATH as DIAGNOSTICO_PATH
from backend.app.parser_recibo import DEFAULT_OUTPUT_PATH as TARIFA_PATH
from backend.app.parser_unifilar import DEFAULT_OUTPUT_PATH as MAPA_CALOR_PATH

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

RolUsuario = Literal["gerente", "ingeniero"]
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def _norm(text: str) -> str:
    """Normaliza texto en español: minúsculas, sin tildes y espacios limpios."""
    nfkd = unicodedata.normalize("NFKD", text.strip().lower())
    no_accents = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", no_accents).strip()


def _strip_markdown(text: str) -> str:
    """Elimina Markdown y símbolos raros para lectura natural y limpia en chat + voz."""
    s = str(text or "")
    s = re.sub(r"```[\s\S]*?```", " ", s)
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"\*(.*?)\*", r"\1", s)
    s = re.sub(r"_(.*?)_", r"\1", s)
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = re.sub(r"(?m)^\s*[-*•#]+\s+", "", s)
    s = re.sub(r"[#*_`~]", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _fmt_usd(val: Any) -> str:
    try:
        return f"USD {float(val):,.2f}"
    except (TypeError, ValueError):
        return "USD 0.00"


def _fmt_pen(val: Any) -> str:
    try:
        return f"S/ {float(val):,.2f}"
    except (TypeError, ValueError):
        return "S/ 0.00"


def _fmt_num(val: Any, dec: int = 1) -> str:
    try:
        return f"{float(val):,.{dec}f}"
    except (TypeError, ValueError):
        return "0"


# =============================================================================
# CORPUS NLP EN ESPAÑOL (ENTRENADO EN MEMORIA CON TF-IDF + COSINE SIMILARITY)
# =============================================================================
INTENT_TRAINING_SAMPLES: dict[str, list[str]] = {
    "saludo": [
        "hola",
        "hola como estas",
        "hola zeia",
        "buenos dias",
        "buenas tardes",
        "buenas noches",
        "que tal",
        "hey hola",
        "saludos",
        "como te va",
    ],
    "agradecimiento": [
        "gracias",
        "muchas gracias",
        "mil gracias",
        "te agradezco",
        "genial gracias",
        "perfecto gracias",
        "excelente muy claro",
        "listo gracias",
        "chau",
        "hasta luego",
        "nos vemos",
    ],
    "identidad": [
        "quien eres",
        "como te llamas",
        "que haces",
        "para que sirves",
        "en que me puedes ayudar",
        "como funciona zeia",
        "que puedes responder",
        "ayuda",
    ],
    "comparacion": [
        "compara las areas que mas consumen",
        "diferencia entre los tableros principales",
        "que area gasta mas comparada con las otras",
        "comparar climatizacion versus iluminacion",
        "compara este tablero con el otro",
        "cual consume mas entre dos equipos",
        "versus entre tableros",
    ],
    "gastos": [
        "donde estamos gastando mas dinero",
        "cual es el area de mayor gasto electrico",
        "en que se va mas plata de la luz",
        "que tablero consume mas energia",
        "ranking de consumo por areas y tableros",
        "cuanto pagamos en el recibo mensual",
        "donde se concentra el mayor consumo",
        "cual es el equipo mas caro de operar",
        "desglose de gastos electricos por zona",
        "que porcentaje del consumo tiene cada area",
    ],
    "ahorros": [
        "como reduzco el recibo este mes",
        "como podemos ahorrar dinero en electricidad",
        "cuanto dinero podemos ahorrar al mes y al año",
        "como bajar la factura de luz rapidamente",
        "cual es el plan de ahorro prioritario",
        "donde hay mayor oportunidad de ahorro",
        "que acciones reducen el pago de energia",
        "como recortar costos electricos",
        "palancas de ahorro estimadas",
        "quiero pagar menos luz este mes",
    ],
    "anomalias": [
        "que anomalias se detectaron",
        "que alertas activas tenemos",
        "cuales son los bloques en rojo y amarillo",
        "hay consumo fantasma nocturno o de madrugada",
        "que equipos quedan encendidos en la noche",
        "problemas detectados por inteligencia artificial",
        "errores o desperdicios de energia detectados",
        "que sensores tienen alertas criticas",
        "exceso de consumo fuera de horario",
        "donde hay desperdicio electrico ahora",
    ],
    "horarios_pico": [
        "que pasa en horario pico o hora punta",
        "cuando es mas cara la electricidad",
        "picos de demanda entre 6 pm y 11 pm",
        "eventos de pico atipico en hora punta",
        "como aplicar peak shaving o recorte de picos",
        "cual es nuestra demanda maxima coincidente",
        "a que hora ocurren los picos mas altos",
        "cuanto cuesta cada kw en hora punta",
        "picos de potencia en horario nocturno o tarde",
    ],
    "sensores_inactivos": [
        "hay sensores inactivos en la empresa",
        "que medidores estan apagados o en cero",
        "cuantos sensores no reportan consumo",
        "lista de sensores inactivos o de respaldo",
        "hay algun sensor desconectado o sin lectura",
        "sensores activos versus inactivos",
        "medidores sin actividad electrica",
    ],
    "reactiva_fp": [
        "estamos pagando multas por energia reactiva",
        "que sensores tienen bajo factor de potencia",
        "como eliminar la penalidad por reactiva inductiva",
        "necesitamos un banco de condensadores",
        "problemas de cos phi o calidad de energia",
        "recargos y penalidades en la boleta de luz",
        "donde compensar energia reactiva",
    ],
    "pronostico": [
        "cual es el pronostico para los proximos 7 dias",
        "cuanto vamos a gastar la proxima semana",
        "prediccion de consumo y demanda futura",
        "proyeccion de energia para mañana y esta semana",
        "metricas del modelo predictivo lightgbm",
        "que dia habra mayor pico la proxima semana",
    ],
    "tarifas": [
        "cuanto cuesta el kwh actualmente",
        "cual es la tarifa electrica vigente",
        "subio el precio de la energia en la boleta",
        "datos del contrato potencia contratada y proveedor",
        "variacion de precio de la electricidad",
        "informacion de las boletas o recibos de luz",
        "cuantas boletas se analizaron",
        "historial de recibos y tarifas",
    ],
    "consejos": [
        "dame consejos practicos para ahorrar energia",
        "recomendaciones simples para bajar el consumo",
        "que tips me das para optimizar el negocio",
        "buenas practicas de eficiencia energetica",
        "que deberia hacer primero para mejorar",
        "sugerencias faciles para mi equipo",
    ],
    "unifilar": [
        "cuales son los puntos principales de medicion segun el diagrama unifilar",
        "jerarquia electrica del diagrama unifilar",
        "cuales son los tableros principales y submedidores",
        "alimentadores principales del unifilar",
        "estructura de nodos padre hijo de los tableros",
    ],
    "comparativa_mensual": [
        "por que vario el consumo entre los ultimos meses",
        "comparativa mes a mes de consumo y factura",
        "por que subio o bajo el consumo en julio agosto septiembre",
        "evolucion mensual de energia y boletas",
        "diferencia de consumo entre abril mayo junio julio agosto",
    ],
    "proyeccion_mensual": [
        "cuanto proyectas que consumiremos en septiembre",
        "proyeccion de consumo y costo para septiembre",
        "cuanto vamos a gastar el proximo mes",
        "estimacion mensual por regresion lineal",
        "proyeccion por tablero para el mes siguiente",
    ],
    "resumen": [
        "dame un resumen general de la empresa",
        "como esta el consumo de la planta hoy",
        "resumen ejecutivo del diagnostico",
        "estado general del mapa de calor",
        "diagnostico completo",
    ],
}


class LocalEnergyNLPClassifier:
    """Clasificador NLP 100% local con TfidfVectorizer (palabras + caracteres) y cosine_similarity."""

    def __init__(self) -> None:
        self._labels: list[str] = []
        self._docs: list[str] = []
        for intent, phrases in INTENT_TRAINING_SAMPLES.items():
            for phrase in phrases:
                self._labels.append(intent)
                self._docs.append(_norm(phrase))

        self._word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self._char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._X_word = self._word_vec.fit_transform(self._docs)
        self._X_char = self._char_vec.fit_transform(self._docs)

    def predict_intent(self, query: str) -> tuple[str, float]:
        """Devuelve (intent, confianza) combinando similitud coseno léxica y sub-palabra."""
        q_norm = _norm(query)
        if not q_norm:
            return "saludo", 1.0

        # Reglas limpias de alta precisión para saludos cortos y agradecimientos
        if re.fullmatch(
            r"(hola|holi|buenas|buenos dias|buenas tardes|buenas noches|hey|que tal|saludos|hola zeia|hola como estas|como estas|que tal zeia)[!?. ,]*",
            q_norm,
        ):
            return "saludo", 0.99
        if re.fullmatch(
            r"(gracias|muchas gracias|mil gracias|te agradezco|genial|perfecto|excelente|ok gracias|listo gracias|chau|adios|hasta luego)[!?. ,]*",
            q_norm,
        ):
            return "agradecimiento", 0.99

        qw = self._word_vec.transform([q_norm])
        qc = self._char_vec.transform([q_norm])

        sim_w = cosine_similarity(qw, self._X_word)[0]
        sim_c = cosine_similarity(qc, self._X_char)[0]
        combined = 0.65 * sim_w + 0.35 * sim_c

        best_idx = int(np.argmax(combined))
        best_score = float(combined[best_idx])
        best_intent = self._labels[best_idx]
        return best_intent, round(best_score, 4)


_NLP_CLASSIFIER = LocalEnergyNLPClassifier()


def _match_blocks_tfidf(query: str, mapa: dict[str, Any], top_k: int = 2) -> list[tuple[dict[str, Any], float]]:
    """Detecta dinámicamente 1 o más tableros/equipos mencionados usando coincidencia directa y TF-IDF."""
    bloques = [b for b in mapa.get("bloques", []) if b.get("nivel", 0) > 0]
    if not bloques:
        return []

    q_norm = _norm(query)
    direct_matches: list[tuple[dict[str, Any], float]] = []
    seen_ids: set[str] = set()

    for b in bloques:
        f_norm = _norm(str(b.get("nombre_amigable", "")))
        t_norm = _norm(str(b.get("nombre_tecnico", "")))
        if (len(t_norm) >= 4 and t_norm in q_norm) or (len(f_norm) >= 5 and f_norm in q_norm):
            direct_matches.append((b, 0.99))
            seen_ids.add(str(b.get("id")))

    if len(direct_matches) >= top_k:
        return direct_matches[:top_k]

    corpus: list[str] = []
    for b in bloques:
        text = " ".join(
            [
                str(b.get("nombre_amigable", "")),
                str(b.get("nombre_tecnico", "")),
                str(b.get("categoria", "")),
                str(b.get("etiqueta_plano") or ""),
            ]
        )
        corpus.append(_norm(text))

    word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    try:
        Xw = word_vec.fit_transform(corpus)
        Xc = char_vec.fit_transform(corpus)
        sim_w = cosine_similarity(word_vec.transform([q_norm]), Xw)[0]
        sim_c = cosine_similarity(char_vec.transform([q_norm]), Xc)[0]
        scores = 0.60 * sim_w + 0.40 * sim_c
    except ValueError:
        return direct_matches

    q_nums = set(re.findall(r"\d+", q_norm))
    for i, doc_text in enumerate(corpus):
        b_nums = set(re.findall(r"\d+", doc_text))
        if q_nums and b_nums and not (q_nums & b_nums):
            scores[i] *= 0.25

    ranked_indices = np.argsort(scores)[::-1]
    results = list(direct_matches)
    for idx in ranked_indices:
        b = bloques[int(idx)]
        bid = str(b.get("id"))
        sc = float(scores[int(idx)])
        if bid not in seen_ids and sc >= 0.34:
            results.append((b, round(sc, 4)))
            seen_ids.add(bid)
        if len(results) >= top_k:
            break
    return results


# =============================================================================
# LECTURA DIRECTA DESDE LA BASE DE DATOS `zeia.db` (SIN DEPENDER DE CSV/JSON)
# =============================================================================
def _load_latest_from_db(
    db_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    init_db(db_path)
    diag = get_report_json("diagnostico", db_path=db_path) or {}
    mapa = get_report_json("mapa_calor", db_path=db_path) or {}
    tarifa = get_report_json("tarifa", db_path=db_path) or {}
    db_ctx = build_chat_db_context(db_path=db_path)
    return diag, mapa, tarifa, db_ctx


def _get_inactive_sensors_from_db(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Consulta `series_horarias` en `zeia.db` para listar sensores inactivos (<= 1 kWh)."""
    try:
        init_db(db_path)
        with get_connection(db_path) as conn:
            rows = conn.fetchall_dicts(
                """
                SELECT tablero, sensor,
                       ROUND(COALESCE(SUM(consumo_kwh), 0), 2) AS total_kwh,
                       COUNT(*) AS horas_registradas
                FROM series_horarias
                GROUP BY tablero, sensor
                HAVING COALESCE(SUM(consumo_kwh), 0) <= 1.0
                ORDER BY tablero, sensor
                """
            )
        return [
            {
                "tablero": str(r["tablero"]),
                "sensor": str(r["sensor"]),
                "total_kwh": float(r["total_kwh"] or 0.0),
                "horas_registradas": int(r["horas_registradas"]),
            }
            for r in rows
        ]
    except Exception:
        return []


# =============================================================================
# SUGERENCIAS DINÁMICAS (SIEMPRE 3 PREGUNTAS CONTEXTUALES)
# =============================================================================
def _build_dynamic_suggestions(
    intent: str,
    diag: dict[str, Any],
    mapa: dict[str, Any],
    rol: RolUsuario,
    matched_block: dict[str, Any] | None = None,
) -> list[str]:
    bloques = [b for b in mapa.get("bloques", []) if b.get("nivel", 0) > 0]
    rojos = [b for b in bloques if b.get("estado") == "rojo"]
    top_area = rojos[0]["nombre_amigable"] if rojos else (bloques[0]["nombre_amigable"] if bloques else "el área principal")

    if matched_block is not None:
        nombre = matched_block.get("nombre_amigable") or matched_block.get("nombre_tecnico") or "este tablero"
        if rol == "ingeniero":
            return [
                f"¿Qué picos de potencia tiene {nombre} en hora punta?",
                "¿Qué sensores presentan bajo factor de potencia?",
                "¿Cuál es el pronóstico de demanda para los próximos 7 días?",
            ]
        return [
            f"¿Cómo reduzco el gasto en {nombre}?",
            "¿Qué otras alertas urgentes se detectaron?",
            "¿Cuánto podemos ahorrar este mes en total?",
        ]

    mapping_gerente: dict[str, list[str]] = {
        "saludo": [
            "¿Dónde estamos gastando más dinero?",
            "¿Qué anomalías se detectaron?",
            "¿Cómo reduzco el recibo este mes?",
        ],
        "agradecimiento": [
            "¿Cuál es el pronóstico de la próxima semana?",
            "¿Subió nuestra tarifa eléctrica en las boletas?",
            f"¿Cómo optimizar {top_area}?",
        ],
        "identidad": [
            "¿Dónde estamos gastando más dinero?",
            "¿Qué anomalías se detectaron?",
            "¿Cuánto dinero podemos ahorrar este mes?",
        ],
        "gastos": [
            f"¿Cómo bajamos el consumo de {top_area}?",
            "Compara las áreas que más gastan",
            "¿Qué anomalías o fugas están subiendo la factura?",
        ],
        "ahorros": [
            "¿Qué pasa en el horario más caro del día?",
            "¿Estamos pagando multas por energía reactiva?",
            "¿Cuál es el pronóstico para los próximos 7 días?",
        ],
        "anomalias": [
            "¿Cómo reduzco el recibo este mes?",
            "¿Qué pasa en horario pico de 6 a 11 de la noche?",
            "¿Hay sensores inactivos o sin lecturas?",
        ],
        "tarifas": [
            "¿Cómo reduzco el recibo este mes?",
            "¿Estamos pagando multas por energía reactiva?",
            "¿Dónde estamos gastando más dinero?",
        ],
        "comparacion": [
            f"¿Cómo reducimos el gasto en {top_area}?",
            "¿Qué anomalías se detectaron?",
            "¿Cuál es nuestra tarifa eléctrica actual?",
        ],
    }
    mapping_ingeniero: dict[str, list[str]] = {
        "saludo": [
            "¿Cuál es el ranking de consumo y picos por tablero?",
            "¿Qué anomalías detectó IsolationForest?",
            "¿Qué sensores tienen bajo factor de potencia?",
        ],
        "gastos": [
            "Compara los tableros principales en kWh y kW pico",
            "¿Qué eventos ocurrieron en Hora Punta?",
            "¿Cuál es el pronóstico LightGBM de los próximos 7 días?",
        ],
        "anomalias": [
            "¿Qué sensores tienen bajo factor de potencia?",
            "¿Hay sensores inactivos en la telemetría?",
            "¿Cuánto podemos ahorrar recortando picos en Hora Punta?",
        ],
    }

    if rol == "ingeniero":
        return mapping_ingeniero.get(
            intent,
            [
                "¿Qué anomalías detectó IsolationForest?",
                "¿Qué sensores tienen bajo factor de potencia?",
                "¿Cuál es el pronóstico LightGBM de 7 días?",
            ],
        )
    return mapping_gerente.get(
        intent,
        [
            "¿Dónde estamos gastando más dinero?",
            "¿Cómo reduzco el recibo este mes?",
            "¿Qué anomalías se detectaron?",
        ],
    )


# =============================================================================
# RESPUESTAS LOCALES CONVERSACIONALES Y CONCISAS (3-4 LÍNEAS, SIN MARKDOWN)
# =============================================================================
def _resp_saludo(diag: dict[str, Any], rol: RolUsuario) -> str:
    empresa = diag.get("metadata", {}).get("empresa") or "tu empresa"
    if rol == "ingeniero":
        return (
            f"Hola, soy Zeia, tu asistente de ingeniería energética. "
            f"Ya tengo cargada la telemetría y el plano de {empresa}. "
            f"Puedo revisar picos en hora punta, factor de potencia, anomalías o el pronóstico de siete días. ¿Por dónde empezamos?"
        )
    return (
        f"Hola, qué gusto saludarte. Soy Zeia y ya tengo listos los datos de {empresa}. "
        f"Estoy aquí para mostrarte dónde se va más dinero en tu recibo y cómo empezar a ahorrar de forma sencilla. ¿Qué te gustaría revisar primero?"
    )


def _resp_agradecimiento(diag: dict[str, Any]) -> str:
    empresa = diag.get("metadata", {}).get("empresa") or "tu empresa"
    return (
        f"Con mucho gusto, para eso estoy aquí. "
        f"Cuando quieras seguimos revisando los tableros, boletas o oportunidades de ahorro de {empresa}."
    )


def _resp_identidad(diag: dict[str, Any]) -> str:
    empresa = diag.get("metadata", {}).get("empresa") or "tu empresa"
    return (
        f"Soy Zeia, tu asistente inteligente de ahorro energético. "
        f"Analizo los sensores, las boletas de luz y el plano unifilar de {empresa} para detectar fugas nocturnas, picos caros y multas evitables. "
        f"Pregúntame en lenguaje natural por cualquier tablero, tarifa o recomendación."
    )


def _resp_comparacion(
    diag: dict[str, Any],
    mapa: dict[str, Any],
    matched_blocks: list[tuple[dict[str, Any], float]],
    rol: RolUsuario,
) -> str:
    l1 = sorted(
        [b for b in mapa.get("bloques", []) if b.get("nivel") == 1],
        key=lambda x: -float(x.get("costo_estimado_usd") or 0.0),
    )
    if len(matched_blocks) >= 2:
        b1, b2 = matched_blocks[0][0], matched_blocks[1][0]
    elif len(l1) >= 2:
        b1, b2 = l1[0], l1[1]
    else:
        return _resp_gastos(diag, mapa, rol)

    c1, c2 = float(b1.get("costo_estimado_usd") or 0.0), float(b2.get("costo_estimado_usd") or 0.0)
    k1, k2 = float(b1.get("consumo_mensual_kwh") or 0.0), float(b2.get("consumo_mensual_kwh") or 0.0)
    diff = abs(c1 - c2)
    mayor, menor = (b1, b2) if c1 >= c2 else (b2, b1)

    if rol == "ingeniero":
        return (
            f"Comparativa entre {b1['nombre_amigable']} y {b2['nombre_amigable']}: "
            f"{b1['nombre_amigable']} registra {_fmt_num(k1, 0)} kWh al mes ({_fmt_usd(c1)}, pico {_fmt_num(b1.get('pico_maximo_kw'), 1)} kW), "
            f"mientras {b2['nombre_amigable']} consume {_fmt_num(k2, 0)} kWh al mes ({_fmt_usd(c2)}, pico {_fmt_num(b2.get('pico_maximo_kw'), 1)} kW). "
            f"La brecha mensual es de {_fmt_usd(diff)}, concentrando mayor prioridad en {mayor['nombre_amigable']}."
        )
    return (
        f"Al comparar ambas zonas, {mayor['nombre_amigable']} cuesta {_fmt_usd(max(c1, c2))} al mes frente a {_fmt_usd(min(c1, c2))} en {menor['nombre_amigable']}. "
        f"Eso significa una diferencia de {_fmt_usd(diff)} cada mes. "
        f"Te conviene priorizar los ajustes primero en {mayor['nombre_amigable']} para notar el ahorro más rápido."
    )


def _resp_gastos(diag: dict[str, Any], mapa: dict[str, Any], rol: RolUsuario) -> str:
    meta = diag.get("metadata", {})
    res = diag.get("resumen_ejecutivo", {})
    areas = diag.get("area_mayor_gasto", {}).get("ranking_todas_las_areas", [])
    empresa = meta.get("empresa") or "la empresa actual"
    bloques_l1 = {b.get("nombre_tecnico"): b for b in mapa.get("bloques", []) if b.get("nivel") == 1}

    if not areas:
        return f"Todavía no tengo el desglose de consumo por áreas para {empresa}."

    top = areas[0]
    top_block = bloques_l1.get(top["area_tablero"], {})
    top_friendly = top_block.get("nombre_amigable") or top["area_tablero"]
    second_txt = ""
    if len(areas) > 1:
        sec = areas[1]
        sec_name = (bloques_l1.get(sec["area_tablero"], {}).get("nombre_amigable") or sec["area_tablero"])
        second_txt = f" Le sigue {sec_name} con {sec['participacion_pct']:.1f}% ({_fmt_usd(sec['costo_energia_mensual_estimado_usd'])} al mes)."

    if rol == "ingeniero":
        return (
            f"En {empresa}, el tablero líder es {top['area_tablero']} con {_fmt_num(top['consumo_mensual_promedio_kwh'], 0)} kWh al mes "
            f"({top['participacion_pct']:.1f}% del total, {_fmt_usd(top['costo_energia_mensual_estimado_usd'])} al mes y pico de {_fmt_num(top['pico_maximo_kw'], 1)} kW).{second_txt} "
            f"La boleta mensual consolidada es de {_fmt_usd(res.get('gasto_mensual_vigente_boleta_usd'))} a un costo marginal de {_fmt_usd(res.get('costo_marginal_vigente_kwh_usd'))} por kWh."
        )
    return (
        f"En {empresa}, la mayor parte del dinero se va en {top_friendly}, que representa el {top['participacion_pct']:.1f}% de toda la energía. "
        f"Equivale a unos {_fmt_usd(top['costo_energia_mensual_estimado_usd'])} al mes ({_fmt_pen(top['costo_energia_mensual_estimado_pen'])}), dentro de una factura mensual de {_fmt_usd(res.get('gasto_mensual_vigente_boleta_usd'))}.{second_txt}"
    )


def _resp_ahorros(diag: dict[str, Any], mapa: dict[str, Any], rol: RolUsuario) -> str:
    empresa = diag.get("metadata", {}).get("empresa") or "tu empresa"
    res = diag.get("resumen_ejecutivo", {})
    recs = diag.get("recomendaciones_accionables", [])
    top_rec = recs[0]["titulo"] if recs else "controlar los picos en horario punta y apagar equipos de madrugada"

    if rol == "ingeniero":
        palancas = diag.get("ahorro_estimado", {}).get("desglose_por_palanca", [])
        top_pal = f" La palanca principal es {palancas[0]['palanca']} con {_fmt_usd(palancas[0]['ahorro_mensual_usd'])} al mes." if palancas else ""
        return (
            f"En {empresa} cuantificamos un ahorro directo de {_fmt_usd(res.get('ahorro_mensual_estimado_usd'))} al mes "
            f"({_fmt_usd(res.get('ahorro_anual_estimado_usd'))} al año, equivalente al {res.get('porcentaje_ahorro_sobre_factura_vigente', 0):.1f}% de la factura).{top_pal} "
            f"La acción prioritaria número uno es: {top_rec}."
        )
    return (
        f"En {empresa} detectamos un ahorro directo de {_fmt_usd(res.get('ahorro_mensual_estimado_usd'))} cada mes, "
        f"lo que suma {_fmt_usd(res.get('ahorro_anual_estimado_usd'))} al año. "
        f"El paso más rentable para empezar hoy mismo es {top_rec.lower()}, junto con evitar encendidos pesados entre las 6 y 11 de la noche."
    )


def _resp_anomalias(diag: dict[str, Any], mapa: dict[str, Any], rol: RolUsuario) -> str:
    empresa = diag.get("metadata", {}).get("empresa") or "la empresa"
    conteos = diag.get("anomalias_detectadas", {}).get("resumen_conteos", {})
    cal = diag.get("penalidades_y_calidad_energia", {})
    sem = mapa.get("resumen_semaforo", {})
    rojos = [b["nombre_amigable"] for b in mapa.get("bloques", []) if b.get("nivel", 0) > 0 and b.get("estado") == "rojo"]
    rojos_txt = ", ".join(rojos[:3]) if rojos else "ningún bloque crítico"

    if rol == "ingeniero":
        return (
            f"IsolationForest detectó {_fmt_num(conteos.get('total_horas_fantasma_nocturno'), 0)} horas de consumo fantasma nocturno "
            f"({_fmt_num(conteos.get('exceso_fantasma_nocturno_top_level_kwh_mes'), 0)} kWh al mes) y {_fmt_num(conteos.get('total_picos_en_hora_punta'), 0)} picos atípicos en hora punta. "
            f"En el mapa hay {sem.get('rojo', 0)} bloques en rojo ({rojos_txt}) y penalidad reactiva de {_fmt_usd(cal.get('penalidad_reactiva_inductiva_mensual_promedio_usd'))} al mes."
        )
    return (
        f"En {empresa} encontramos {sem.get('rojo', 0)} zonas en rojo que requieren atención urgente: {rojos_txt}. "
        f"Registramos {_fmt_num(conteos.get('total_picos_en_hora_punta'), 0)} picos caros entre las 6 y 11 de la noche y {_fmt_num(conteos.get('total_horas_fantasma_nocturno'), 0)} horas de consumo innecesario de madrugada. "
        f"Además hay una multa evitable por energía reactiva de {_fmt_usd(cal.get('penalidad_reactiva_inductiva_mensual_promedio_usd'))} al mes."
    )


def _resp_horarios_pico(diag: dict[str, Any], rol: RolUsuario) -> str:
    anom = diag.get("anomalias_detectadas", {})
    cal = diag.get("penalidades_y_calidad_energia", {})
    conteos = anom.get("resumen_conteos", {})
    picos_hp = anom.get("top_picos_atipicos_hora_punta", [])
    top_area = picos_hp[0]["tablero"] if picos_hp else "los equipos principales"

    if rol == "ingeniero":
        return (
            f"En hora punta de 18 a 23 horas detectamos {_fmt_num(conteos.get('total_picos_en_hora_punta'), 0)} picos atípicos, liderados por {top_area}. "
            f"La potencia contratada en hora punta es {_fmt_num(cal.get('potencia_contratada_hp_kw'), 1)} kW frente a una demanda coincidente de {_fmt_num(cal.get('demanda_coincidente_ultimo_mes_kw'), 1)} kW. "
            f"Aplicar recorte de picos y escalonamiento de arranques reduce directamente el cargo por potencia."
        )
    return (
        f"El horario más caro es de 6 de la tarde a 11 de la noche, donde detectamos {_fmt_num(conteos.get('total_picos_en_hora_punta'), 0)} picos fuertes concentrados en {top_area}. "
        f"Si evitas encender aires acondicionados y equipos pesados todos al mismo tiempo en esa franja, bajarás directamente el cobro mensual de potencia."
    )


def _resp_sensores_inactivos(diag: dict[str, Any], rol: RolUsuario, db_path: str | Path | None = None) -> str:
    meta = diag.get("metadata", {})
    activos = int(meta.get("sensores_activos") or 0)
    inactivos_count = int(meta.get("sensores_inactivos") or 0)
    inactive_list = _get_inactive_sensors_from_db(db_path=db_path)

    if inactivos_count == 0 and not inactive_list:
        return f"Todos los medidores están reportando con normalidad: tienes {activos} sensores activos y ninguno inactivo."

    n_inact = max(inactivos_count, len(inactive_list))
    names = ", ".join(f"{s['sensor']} en {s['tablero']}" for s in inactive_list[:3]) if inactive_list else "un circuito de respaldo"
    return (
        f"Actualmente hay {activos} sensores activos y {n_inact} sin consumo registrado: {names}. "
        f"Normalmente corresponde a un circuito de emergencia en espera, aunque conviene confirmar con mantenimiento que el medidor siga en línea."
    )


def _resp_reactiva_fp(diag: dict[str, Any], rol: RolUsuario) -> str:
    cal = diag.get("penalidades_y_calidad_energia", {})
    pen_pen = cal.get("penalidad_reactiva_inductiva_mensual_promedio_pen", 0.0)
    pen_usd = cal.get("penalidad_reactiva_inductiva_mensual_promedio_usd", 0.0)
    low_fp = cal.get("sensores_con_bajo_factor_potencia", [])
    top_names = ", ".join(f"{s['sensor']} con factor {s['fp_mediano']:.2f}" for s in low_fp[:3]) if low_fp else "los tableros de motores y climatización"

    if rol == "ingeniero":
        return (
            f"La penalidad por energía reactiva inductiva promedia {_fmt_pen(pen_pen)} al mes ({_fmt_usd(pen_usd)}). "
            f"Los puntos con factor de potencia por debajo de 0.92 son {top_names}. "
            f"Se recomienda instalar o recalibrar el banco automático de condensadores en dichos tableros."
        )
    return (
        f"En el recibo aparece una multa evitable por energía reactiva de {_fmt_usd(pen_usd)} al mes ({_fmt_pen(pen_pen)}). "
        f"Se concentra principalmente en {top_names}. "
        f"Calibrar o instalar un banco de condensadores elimina esta multa y suele recuperarse en pocos meses."
    )


def _resp_pronostico(diag: dict[str, Any], rol: RolUsuario) -> str:
    pred = diag.get("prediccion_proximos_7_dias", {})
    tot = pred.get("total_7_dias", {})
    met = pred.get("metricas_validacion_7d", {})
    diario = pred.get("pronostico_diario", [])
    if not tot:
        return "Aún no hay pronóstico de siete días generado para esta empresa."

    peak_day = max(diario, key=lambda d: d.get("consumo_estimado_kwh", 0)) if diario else None
    peak_txt = f" El día de mayor consumo será {peak_day['dia_semana']}." if peak_day else ""
    if rol == "ingeniero":
        return (
            f"El modelo LightGBM proyecta {_fmt_num(tot.get('consumo_estimado_kwh'), 0)} kWh para los próximos 7 días "
            f"({_fmt_usd(tot.get('costo_marginal_estimado_usd'))}), con un pico máximo de {_fmt_num(tot.get('pico_maximo_hp_esperado_kw'), 1)} kW en hora punta.{peak_txt} "
            f"La validación alcanzó R cuadrado de {met.get('r2')} y WMAPE de {met.get('wmape_pct')}%."
        )
    return (
        f"Para los próximos siete días proyectamos un gasto en energía de {_fmt_usd(tot.get('costo_marginal_estimado_usd'))} "
        f"({_fmt_pen(tot.get('costo_marginal_estimado_pen'))}, cerca de {_fmt_num(tot.get('consumo_estimado_kwh'), 0)} kWh).{peak_txt} "
        f"Controlando los encendidos de la tarde evitarás sorpresas en la siguiente boleta."
    )


def _resp_tarifas(diag: dict[str, Any], tarifa: dict[str, Any], rol: RolUsuario) -> str:
    meta = diag.get("metadata", {})
    res = diag.get("resumen_ejecutivo", {})
    vig = tarifa.get("tarifa_efectiva_vigente", {})
    n_boletas = int(tarifa.get("cantidad_recibos_procesados") or 1)
    periodo = vig.get("periodo") or meta.get("tarifa_aplicada_periodo") or "vigente"
    var_p = vig.get("variacion_precio_energia_periodo_pct")
    gasto_prom = vig.get("gasto_mensual_promedio_consolidado_usd") or res.get("gasto_mensual_vigente_boleta_usd")

    alza = f" El precio de energía varió un {var_p:+.1f}% a lo largo de las {n_boletas} boletas analizadas." if var_p is not None else f" Se analizaron {n_boletas} boleta(s) del suministro."
    if rol == "ingeniero":
        return (
            f"Tarifa vigente del periodo {periodo} ({meta.get('proveedor_electrico', 'proveedor')}): "
            f"costo marginal de {_fmt_usd(res.get('costo_marginal_vigente_kwh_usd'))} por kWh y demanda en hora punta de {_fmt_usd(vig.get('costo_demanda_hp_con_igv_usd_kw'))} por kW.{alza} "
            f"El gasto consolidado promedio es de {_fmt_usd(gasto_prom)} al mes."
        )
    return (
        f"Según tus {n_boletas} boletas analizadas hasta {periodo}, tu factura promedio es de {_fmt_usd(gasto_prom)} al mes "
        f"y cada kilovatio hora que ahorres te descuenta unos {_fmt_usd(res.get('costo_marginal_vigente_kwh_usd'))} ({_fmt_pen(res.get('costo_marginal_vigente_kwh_pen'))}).{alza}"
    )


def _resp_bloque_especifico(block: dict[str, Any], rol: RolUsuario) -> str:
    estado = (block.get("estado") or "verde").lower()
    alertas = block.get("alertas_resumen") or []
    al_txt = alertas[0] if alertas else "opera dentro de parámetros normales"

    if rol == "ingeniero":
        fp_txt = f"{block['factor_potencia']:.2f}" if block.get("factor_potencia") is not None else "no disponible"
        return (
            f"{block['nombre_amigable']} ({block['nombre_tecnico']}) está en estado {estado}, con {_fmt_num(block.get('consumo_mensual_kwh'), 0)} kWh al mes "
            f"({_fmt_usd(block.get('costo_estimado_usd'))}, pico {_fmt_num(block.get('pico_maximo_kw'), 1)} kW y factor de potencia {fp_txt}). "
            f"Hallazgo principal: {al_txt}. Recomendación: {block.get('recomendacion', '')}"
        )
    return (
        f"En {block['nombre_amigable']} (estado {estado}) se van aproximadamente {_fmt_usd(block.get('costo_estimado_usd'))} al mes "
        f"({_fmt_pen(block.get('costo_estimado_pen'))}), un {block.get('participacion_pct', 0):.1f}% de tu consumo. "
        f"{block.get('recomendacion', '')}"
    )


def _resp_resumen(diag: dict[str, Any], mapa: dict[str, Any], rol: RolUsuario) -> str:
    empresa = diag.get("metadata", {}).get("empresa") or "la empresa cargada"
    res = diag.get("resumen_ejecutivo", {})
    sem = mapa.get("resumen_semaforo", {})
    return (
        f"Resumen de {empresa}: el gasto mensual estimado es de {_fmt_usd(res.get('gasto_mensual_vigente_boleta_usd'))} "
        f"y detectamos un ahorro directo de {_fmt_usd(res.get('ahorro_mensual_estimado_usd'))} al mes ({_fmt_usd(res.get('ahorro_anual_estimado_usd'))} al año). "
        f"En el mapa de calor hay {sem.get('rojo', 0)} zonas en rojo, {sem.get('amarillo', 0)} en amarillo y {sem.get('verde', 0)} en verde."
    )


def _resp_unifilar(db_ctx: dict[str, Any], rol: RolUsuario) -> str:
    unif = db_ctx.get("diagrama_unifilar_jerarquia", {})
    principales = unif.get("puntos_principales_medicion", [])
    submed = unif.get("submedidores_nivel_2", [])
    if not principales:
        return "Todavía no hay nodos unifilares registrados en la base de datos."
    raiz = [p for p in principales if p.get("nivel_jerarquia") == 0]
    n1 = [p for p in principales if p.get("nivel_jerarquia") == 1]
    raiz_txt = (
        f"En el nivel 0 está el {raiz[0]['nombre_amigable']} ({raiz[0]['nombre_tablero']}, pico {raiz[0]['potencia_pico_kw']} kW)."
        if raiz
        else ""
    )
    n1_txt = "; ".join(
        f"{p['nombre_tablero']} ({p['nombre_amigable']}, medidor {p.get('medidor_asociado')}, pico {p['potencia_pico_kw']} kW)"
        for p in n1
    )
    return (
        f"Según el diagrama unifilar guardado en base de datos, existen {len(principales)} puntos principales de medición y {len(submed)} submedidores de nivel 2. "
        f"{raiz_txt} En el nivel 1 operan los alimentadores principales: {n1_txt}. "
        "Esta jerarquía padre e hijo permite totalizar la planta sin doble conteo."
    )


def _resp_comparativa_mensual(db_ctx: dict[str, Any], rol: RolUsuario) -> str:
    meses = db_ctx.get("comparativa_mes_a_mes", [])
    if not meses:
        return "Aún no hay registros mensuales en la base de datos."
    resumen_partes = []
    for m in meses[-4:]:
        bol = m.get("boleta") or {}
        fac_txt = f", factura USD {bol['monto_total_consolidado_usd']:,.2f}" if bol.get("monto_total_consolidado_usd") else ""
        resumen_partes.append(
            f"{m['periodo']}: {m['kwh_total_telemetria']:,.0f} kWh (pico {m['pico_max_kw']:.1f} kW{fac_txt})"
        )
    ultimo = meses[-1]
    motivo = ultimo.get("motivo_variacion") or ""
    return (
        f"Evolución reciente registrada en base de datos: {'; '.join(resumen_partes)}. "
        f"En el último periodo, {motivo}"
    )


def _resp_proyeccion_mensual(db_ctx: dict[str, Any], rol: RolUsuario) -> str:
    proys = db_ctx.get("proyecciones_mensuales", {})
    if not proys:
        return "Aún no hay proyecciones mensuales calculadas en la base de datos."
    target_key = next((k for k in proys if "septiembre" in k.lower() or "setiembre" in k.lower()), next(iter(proys)))
    bucket = proys[target_key]
    tot = bucket.get("total_planta") or {}
    tabs = bucket.get("por_tablero", [])
    tab_txt = ", ".join(f"{t['tablero']} con {t['kwh_proyectado']:,.0f} kWh" for t in tabs[:4])
    return (
        f"Para {target_key} proyectamos un consumo total de {tot.get('kwh_proyectado', 0):,.2f} kWh "
        f"(variación de {tot.get('variacion_pct', 0):+.1f}% respecto a {tot.get('mes_referencia', 'el mes previo')}) "
        f"y un costo total estimado de USD {tot.get('costo_proyectado_usd', 0):,.2f} (S/ {tot.get('costo_proyectado_pen', 0):,.2f}). "
        f"El cálculo usa {tot.get('metodo_calculo', 'regresión lineal')}, distribuido en: {tab_txt}."
    )


# =============================================================================
# CONEXIÓN A GEMINI 2.5 FLASH (MEMORIA CONVERSACIONAL REAL + CONTEXTO DE zeia.db)
# =============================================================================
def _resolve_gemini_api_key(override_key: str | None = None) -> str | None:
    if override_key and override_key.strip():
        return override_key.strip()
    load_dotenv(BASE_DIR / ".env", override=False)
    val = os.getenv("GEMINI_API_KEY")
    return val.strip() if (val and val.strip()) else None


def _parse_gemini_json(raw_text: str) -> tuple[str | None, list[str]]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict) and obj.get("respuesta"):
            resp = _strip_markdown(str(obj["respuesta"]))
            sugs_raw = obj.get("sugerencias") or []
            sugs = [
                _strip_markdown(str(x))
                for x in sugs_raw
                if isinstance(x, str) and x.strip()
            ][:3]
            return resp, sugs
    except Exception:
        pass
    # Si un JSON vino parcialmente truncado, extraer el valor de "respuesta" sin exponer llaves crudas
    m_resp = re.search(r'"respuesta"\s*:\s*"((?:[^"\\]|\\.)*)', cleaned, flags=re.DOTALL)
    if m_resp:
        extracted = m_resp.group(1).replace('\\n', '\n').replace('\\"', '"')
        extracted = _strip_markdown(extracted)
        if extracted:
            return extracted, []
    plain = _strip_markdown(cleaned)
    return (plain if plain else None), []


def _try_gemini_hybrid(
    pregunta: str,
    rol: RolUsuario,
    db_ctx: dict[str, Any],
    historial_db: list[dict[str, Any]] | None = None,
    override_api_key: str | None = None,
) -> tuple[str | None, list[str], str | None]:
    """Llama a gemini-2.5-flash con historial multi-turno (`user` / `model`) y contexto completo de `zeia.db`."""
    api_key = _resolve_gemini_api_key(override_api_key)
    if not api_key:
        return None, [], None

    try:
        from google import genai
        from google.genai import types
    except Exception:
        return None, [], None

    primary_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    candidate_models: list[str] = []
    for m in (
        primary_model,
        "gemini-2.5-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash-lite",
    ):
        if m and m not in candidate_models:
            candidate_models.append(m)

    tone = (
        "Habla como un ingeniero especialista en eficiencia energética y sistemas de potencia: "
        "cita tableros, medidores, kW, kWh, factor de potencia, fechas de anomalías y fórmulas con precisión técnica."
        if rol == "ingeniero"
        else "Habla con tono cálido, ejecutivo y claro para un gerente o dueño de negocio, explicando las causas en dinero, ahorro y decisiones prácticas sin perder rigor en las cifras."
    )

    db_json_str = json.dumps(db_ctx, ensure_ascii=False)
    sys_inst = (
        f"Eres Zeia, el agente de inteligencia energética de Zeia Energy AI. {tone}\n\n"
        "REGLAS CRÍTICAS DE COMPORTAMIENTO:\n"
        "1) RESPONDE CUALQUIER PREGUNTA ABIERTA DEL USUARIO usando ESTRICTAMENTE los datos reales de la base de datos `zeia.db` adjunta abajo. "
        "NUNCA condiciones, restrinjas ni limites las preguntas del usuario a un menú cerrado.\n"
        "2) EXPLICA SIEMPRE EL PORQUÉ detrás de los datos: por qué un mes subió o bajó frente a otro (climatización/HVAC, picos, horas punta, días del mes, alza de tarifa en boleta, multas por energía reactiva), "
        "qué anomalías concretas ocurrieron (fechas, tableros, sensores y causas), cuáles son los puntos principales de medición y jerarquía del diagrama unifilar (`es_punto_medicion_principal`), "
        "y cuánto se proyecta consumir y gastar en septiembre (y en el mes siguiente) explicando claramente el método de regresión lineal y estacionalidad.\n"
        "3) MANTÉN CONTINUIDAD REAL DE LA CONVERSACIÓN usando el historial previo (`user` y `model`). Cuando el usuario haga seguimiento (por ejemplo 'con base en eso', 'y ese tablero', 'profundiza'), conecta directamente con los turnos anteriores.\n"
        "4) Nunca inventes cifras que no estén en la base de datos; si un dato puntual no existe, dilo con honestidad y apoya con los datos reales más cercanos disponibles.\n"
        "5) Escribe en español natural y fluido, sin Markdown crudo (sin asteriscos, sin almohadillas, sin tablas ASCII) para que pueda leerse tanto en el chat como en voz alta por síntesis neuronal. Sé completo y preciso con las cifras solicitadas, pero conciso y bien estructurado (idealmente 1 a 3 párrafos claros, sin rodeos).\n"
        "6) Si el usuario únicamente saluda, salúdalo brevemente como Zeia e invítalo a preguntarte lo que necesite.\n"
        "7) Devuelve SIEMPRE EXCLUSIVAMENTE un JSON válido con este esquema exacto:\n"
        '{"respuesta": "respuesta completa y clara en español natural", "sugerencias": ["pregunta de seguimiento 1", "pregunta de seguimiento 2", "pregunta de seguimiento 3"]}\n\n'
        f"BASE DE DATOS ACTUAL (zeia.db):\n{db_json_str}"
    )

    # Construir `contents` multi-turno con roles `user` y `model`
    contents: list[Any] = []
    for msg in (historial_db or [])[-10:]:
        text = str(msg.get("content") or "").strip()
        if not text:
            continue
        role_raw = str(msg.get("role") or "user").lower()
        gemini_role = "user" if role_raw == "user" else "model"
        contents.append(
            types.Content(
                role=gemini_role,
                parts=[types.Part.from_text(text=text)],
            )
        )

    # Turno actual del usuario
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=pregunta)],
        )
    )

    client = genai.Client(api_key=api_key)
    for model_name in candidate_models:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=sys_inst,
                    temperature=0.3,
                    max_output_tokens=8192,
                    response_mime_type="application/json",
                ),
            )
            raw_txt = (getattr(resp, "text", None) or "").strip()
            if not raw_txt:
                continue
            parsed_resp, parsed_sugs = _parse_gemini_json(raw_txt)
            if parsed_resp:
                return parsed_resp, parsed_sugs, model_name
        except Exception:
            continue
    return None, [], None


# =============================================================================
# FUNCIÓN PRINCIPAL DE RESPUESTA (USADA POR POST /chat)
# =============================================================================
def responder_chat(
    pregunta: str,
    rol: RolUsuario = "gerente",
    historial: list[dict[str, str]] | None = None,
    diagnostico_path: Path = DIAGNOSTICO_PATH,
    mapa_calor_path: Path = MAPA_CALOR_PATH,
    parquet_path: Path = PARQUET_PATH,
    tarifa_path: Path = TARIFA_PATH,
    api_key: str | None = None,
    session_id: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Agente IA conversacional conectado a `zeia.db`:
    - Recupera los últimos 10 mensajes de `historial_chat` para el `session_id`.
    - Construye el contexto completo directamente desde `zeia.db`.
    - Llama a `gemini-2.5-flash` con memoria multi-turno (`user`/`model`) y guarda el turno en `zeia.db`.
    - Si no hay API key o falla la red, usa el respaldo local TF-IDF leyendo igualmente de `zeia.db`.
    """
    pregunta_clean = pregunta.strip()
    if not pregunta_clean:
        raise ValueError("La pregunta no puede estar vacía.")

    active_session_id = (session_id or "").strip() or f"sess_{uuid.uuid4().hex[:12]}"
    diag, mapa, tarifa, db_ctx = _load_latest_from_db(db_path=db_path)

    has_db_data = bool(
        diag
        or mapa
        or db_ctx.get("comparativa_mes_a_mes")
        or db_ctx.get("diagrama_unifilar_jerarquia", {}).get("puntos_principales_medicion")
    )
    if not has_db_data:
        return {
            "respuesta": (
                "Todavía no hay datos de ninguna empresa cargados en la base de datos. "
                "Haz clic en Cargar Nueva Empresa para subir tus archivos CSV, boletas PDF y plano unifilar."
            ),
            "sugerencias": [
                "¿Qué archivos necesito subir?",
                "¿Qué analiza Zeia Energy AI?",
                "¿Cómo funciona el mapa de calor?",
            ],
            "session_id": active_session_id,
            "rol": rol,
            "empresa": None,
            "motor": "nlp_local_tfidf",
            "modelo": "Scikit-Learn TF-IDF + Cosine Similarity",
            "intencion_detectada": "sin_datos",
            "confianza_nlp": 1.0,
            "historial_mensajes_en_bd": 0,
            "generado_en": datetime.now(timezone.utc).isoformat(),
        }

    empresa = (
        db_ctx.get("empresa", {}).get("nombre")
        or diag.get("metadata", {}).get("empresa")
        or mapa.get("metadata", {}).get("empresa")
    )

    # Recuperar últimos 10 mensajes persistidos en `historial_chat` para esta sesión
    historial_db = get_chat_history(active_session_id, limit=10, db_path=db_path)
    if not historial_db and historial:
        historial_db = [
            {"role": "user" if m.get("role") == "user" else "model", "content": str(m.get("content") or "")}
            for m in historial[-10:]
            if m.get("content")
        ]

    # 1. Clasificación local rápida (para analítica y sugerencias de respaldo)
    intent, intent_conf = _NLP_CLASSIFIER.predict_intent(pregunta_clean)
    matched_blocks = _match_blocks_tfidf(pregunta_clean, mapa, top_k=2)
    top_block = matched_blocks[0][0] if matched_blocks else None
    top_block_conf = matched_blocks[0][1] if matched_blocks else 0.0
    fallback_suggestions = _build_dynamic_suggestions(
        intent,
        diag,
        mapa,
        rol,
        matched_block=top_block if top_block_conf >= 0.7 else None,
    )

    # 2. Llamar a Gemini 2.5 Flash con historial multi-turno (`user`/`model`) + contexto completo de `zeia.db`
    gemini_text, gemini_sugs, gemini_model = _try_gemini_hybrid(
        pregunta=pregunta_clean,
        rol=rol,
        db_ctx=db_ctx,
        historial_db=historial_db,
        override_api_key=api_key,
    )
    if gemini_text:
        append_chat_message(active_session_id, "user", pregunta_clean, db_path=db_path)
        append_chat_message(active_session_id, "model", gemini_text, db_path=db_path)

        final_sugs = list(gemini_sugs)
        for s in fallback_suggestions:
            if len(final_sugs) >= 3:
                break
            if s not in final_sugs:
                final_sugs.append(s)
        return {
            "respuesta": gemini_text,
            "sugerencias": final_sugs[:3],
            "session_id": active_session_id,
            "rol": rol,
            "empresa": empresa,
            "motor": "gemini",
            "modelo": gemini_model,
            "intencion_detectada": intent,
            "confianza_nlp": intent_conf,
            "historial_mensajes_en_bd": len(historial_db) + 2,
            "generado_en": datetime.now(timezone.utc).isoformat(),
        }

    # 3. Respaldo local determinista leyendo directamente desde `zeia.db`
    detected_label = intent
    final_conf = intent_conf
    sugs_block: dict[str, Any] | None = None

    if intent == "saludo":
        respuesta = _resp_saludo(diag, rol=rol)
    elif intent == "agradecimiento":
        respuesta = _resp_agradecimiento(diag)
    elif intent == "identidad":
        respuesta = _resp_identidad(diag)
    elif intent == "unifilar":
        respuesta = _resp_unifilar(db_ctx, rol=rol)
    elif intent == "comparativa_mensual":
        respuesta = _resp_comparativa_mensual(db_ctx, rol=rol)
    elif intent == "proyeccion_mensual":
        respuesta = _resp_proyeccion_mensual(db_ctx, rol=rol)
    elif intent == "comparacion":
        respuesta = _resp_comparacion(diag, mapa, matched_blocks, rol=rol)
    elif top_block is not None and (
        top_block_conf >= 0.70
        or (top_block_conf > intent_conf and intent not in {"gastos", "anomalias", "ahorros", "sensores_inactivos", "tarifas"})
    ):
        respuesta = _resp_bloque_especifico(top_block, rol=rol)
        detected_label = f"tablero_especifico:{top_block['nombre_amigable']}"
        final_conf = top_block_conf
        sugs_block = top_block
    elif intent_conf < 0.14:
        if top_block is not None:
            respuesta = _resp_bloque_especifico(top_block, rol=rol)
            detected_label = f"tablero_especifico:{top_block['nombre_amigable']}"
            final_conf = top_block_conf
            sugs_block = top_block
        else:
            respuesta = _resp_resumen(diag, mapa, rol=rol)
            detected_label = "resumen"
    elif intent == "gastos":
        respuesta = _resp_gastos(diag, mapa, rol=rol)
    elif intent == "ahorros" or intent == "consejos":
        respuesta = _resp_ahorros(diag, mapa, rol=rol)
    elif intent == "anomalias":
        respuesta = _resp_anomalias(diag, mapa, rol=rol)
    elif intent == "horarios_pico":
        respuesta = _resp_horarios_pico(diag, rol=rol)
    elif intent == "sensores_inactivos":
        respuesta = _resp_sensores_inactivos(diag, rol=rol, db_path=db_path)
    elif intent == "reactiva_fp":
        respuesta = _resp_reactiva_fp(diag, rol=rol)
    elif intent == "pronostico":
        respuesta = _resp_pronostico(diag, rol=rol)
    elif intent == "tarifas":
        respuesta = _resp_tarifas(diag, tarifa, rol=rol)
    else:
        respuesta = _resp_resumen(diag, mapa, rol=rol)

    respuesta_clean = _strip_markdown(respuesta)
    append_chat_message(active_session_id, "user", pregunta_clean, db_path=db_path)
    append_chat_message(active_session_id, "model", respuesta_clean, db_path=db_path)
    sugerencias = _build_dynamic_suggestions(intent, diag, mapa, rol, matched_block=sugs_block)

    return {
        "respuesta": respuesta_clean,
        "sugerencias": sugerencias[:3],
        "session_id": active_session_id,
        "rol": rol,
        "empresa": empresa,
        "motor": "nlp_local_tfidf",
        "modelo": "Scikit-Learn TF-IDF + Cosine Similarity",
        "intencion_detectada": detected_label,
        "confianza_nlp": final_conf,
        "historial_mensajes_en_bd": len(historial_db) + 2,
        "generado_en": datetime.now(timezone.utc).isoformat(),
    }
