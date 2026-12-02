# ⚡ ZEIA Energy AI

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Polars](https://img.shields.io/badge/Polars-Streaming_ETL-CD792C?style=for-the-badge&logo=polars&logoColor=white)](https://pola.rs/)
[![Three.js](https://img.shields.io/badge/Three.js-3D_Digital_Twin-000000?style=for-the-badge&logo=threedotjs&logoColor=white)](https://threejs.org/)
[![TailwindCSS](https://img.shields.io/badge/TailwindCSS-UI_Responsiva-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![HACK[CIS] UNI 2026](https://img.shields.io/badge/HACK%5BCIS%5D_UNI_2026-Track_1:_Energ%C3%ADa-10B981?style=for-the-badge)](#)

> **Equipo Full Gemini — HACK[CIS] UNI 2026 (Track 1: Energía)**  
> *Transformamos planos eléctricos, boletas de luz y datos de sensores en ahorro real desde el primer recibo.*

**ZEIA Energy AI** es una plataforma SaaS B2B 100% open-source que elimina la ceguera energética en empresas comerciales, retail e industriales. Cruza automáticamente telemetría eléctrica masiva (CSVs de hasta cientos de megabytes), múltiples boletas PDF y el plano unifilar (DXF/PDF) para detectar fugas nocturnas, picos en Hora Punta y penalidades evitables, entregando decisiones inmediatas en una **Vista Ejecutiva 3D**, una **Vista Técnica 2D** y un **Asistente 3D con voz neuronal**.

---

## Características principales

- **Vista Ejecutiva (Mapa de Calor 3D):** Gemelo visual interactivo en Three.js con semáforo de alertas (*Rojo*, *Amarillo* y *Verde*), tarjeta de área seleccionada, evolución mes a mes de boletas PDF y simulador interactivo de ahorro.
- **Vista Técnica (Diagrama Unifilar 2D):** Esquema eléctrico interactivo padre-hijo sin doble conteo, curvas horarias de consumo (`kWh`), potencia pico (`kW`), voltaje (`V`), corriente (`A`) y factor de potencia (`cos φ`), junto con anomalías detectadas por `IsolationForest` y pronóstico de 7 días con `LightGBM`.
- **Motor Universal Multi-Archivo:** Acepta **uno o múltiples CSVs** de telemetría (unidos con `Polars` y calibración física automática `W / kW / MW`), **múltiples boletas PDF** (extracción de tarifas y penalidades con `PyMuPDF`) y el **plano unifilar DXF/PDF** obligatorio (`ezdxf` + respaldo topológico automático).
- **Asistente 3D con Voz Neuronal:** Chatbot híbrido con reconocimiento de voz y síntesis neural natural en español (`edge-tts`), capaz de responder sobre cualquier tablero, gasto, multa o comparación con sugerencias dinámicas.
- **Exportación a PDF y Persistencia Real:** Descarga un reporte ejecutivo en PDF con 1 clic (`jsPDF`), conserva los datos analizados al recargar (`F5`) y permite volver a la empresa de muestra en cualquier momento con **Restaurar Demo**.

---

## Inicio Rápido en Localhost (2 pasos)

La aplicación corre localmente en **`http://127.0.0.1:8001/`** (no requiere instalar Node.js ni configurar claves previas):

1. **Clona el repositorio:**
   ```bash
   git clone https://github.com/DeskotMC/zeia-energy-ai-hackcis2026.git
   cd zeia-energy-ai-hackcis2026
   ```

2. **Inicia el servidor y abre la plataforma:**
   - **En Windows (1 clic):** Haz doble clic en **`iniciar_zeia.bat`** *(crea `.venv`, instala dependencias y abre automáticamente `http://127.0.0.1:8001/`)*.
   - **Desde terminal (Windows / Linux / macOS):**
     ```bash
     python -m venv .venv
     # Windows: .\.venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
     pip install -r backend/requirements.txt
     uvicorn backend.app.main:app --host 0.0.0.0 --port 8001
     ```
     Luego abre **`http://127.0.0.1:8001/`** en tu navegador.

---

## Configuración opcional de IA en la nube (Gemini)

**ZEIA Energy AI funciona 100% offline sin API Keys** gracias a su motor NLP local (`Scikit-Learn TF-IDF + Cosine Similarity`). Si deseas potenciar las respuestas conversacionales del asistente con **Google Gemini**:

- **Opción A (Archivo `.env` local):** Copia `.env.example` como `.env` en la raíz del proyecto y coloca tu clave *(el archivo `.env` está protegido por `.gitignore` y nunca se sube a GitHub)*:
  ```env
  GEMINI_API_KEY=tu_clave_aqui
  ```
- **Opción B (Desde la interfaz web):** Haz clic en el ícono de engranaje (**⚙️**) en el encabezado del chat y pega tu clave (se guarda únicamente en el `localStorage` de tu navegador).

Si no hay clave configurada o no hay conexión con la API, el sistema utiliza automáticamente el respaldo NLP local sin mostrar errores al usuario.

---

## Estructura del proyecto

```text
zeia-energy-ai/
├── backend/
│   ├── app/
│   │   ├── ingesta.py               # ETL multi-CSV con Polars + calibración física automática
│   │   ├── parser_recibo.py         # Extracción multi-boleta PDF (tarifas, peajes, penalidades)
│   │   ├── motor_ml.py              # IsolationForest (anomalías) + LightGBM (pronóstico 7 días)
│   │   ├── parser_unifilar.py       # Lector genérico DXF/PDF -> mapa_calor.json
│   │   ├── nlp_bot.py               # Chatbot híbrido (Gemini + respaldo NLP local TF-IDF)
│   │   └── main.py                  # API REST FastAPI, voz neuronal (/tts) y persistencia
│   └── requirements.txt             # Dependencias Python fijadas
├── frontend/
│   └── index.html                   # Interfaz SPA responsiva (Tailwind + Three.js + Chart.js + jsPDF)
├── data/
│   ├── processed/                   # Diagnóstico, tarifas y mapa de calor activos (listos al clonar)
│   ├── demo_backup/                 # Respaldo de la empresa demo para el botón "Restaurar Demo"
│   └── sample_data.csv              # Muestra ligera de 5,000 filas para pruebas rápidas
├── ZEIA_Presentacion_7_Laminas.pdf  # Presentación oficial del proyecto (7 láminas 16:9)
├── zeia_demo_1min.mp4               # Video demo oficial Full HD 1080p
├── iniciar_zeia.bat                 # Lanzador 1-clic para Windows
├── render.yaml                      # Blueprint gratuito para despliegue en Render
├── .env.example                     # Plantilla segura de variables de entorno
└── .gitignore                       # Protege .env, .venv, cachés y archivos pesados
```

---

## Endpoints principales de la API

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/` | Interfaz web principal (`frontend/index.html`) |
| `POST` | `/upload-and-analyze` | Procesa `data_csv` (1+ CSV), `boletas_pdf` (1+ PDF) y `plano_unifilar` (DXF/PDF obligatorio) |
| `POST` | `/restore-demo` | Restaura la empresa de muestra original desde `data/demo_backup/` |
| `GET` | `/diagnostico` | Diagnóstico ejecutivo, anomalías ML, ahorros y pronóstico de 7 días (`no-store`) |
| `GET` | `/mapa-calor` | Nodos, conexiones y semáforo del Mapa de Calor 3D/2D (`no-store`) |
| `GET` | `/tarifa` | Histórico mensual de boletas PDF y tarifa vigente (`no-store`) |
| `GET` | `/series-tiempo` | Series horarias/diarias por tablero o sensor (`no-store`) |
| `POST` | `/chat` | Asistente conversacional híbrido con 3 sugerencias dinámicas |
| `POST` | `/tts` | Síntesis de voz neuronal en español (`edge-tts` → MP3) |
| `GET` | `/health` | Verificación de estado del servicio |
