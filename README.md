# ⚡ ZEIA Energy AI

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Polars](https://img.shields.io/badge/Polars-Streaming_ETL-CD792C?style=for-the-badge&logo=polars&logoColor=white)](https://pola.rs/)
[![Three.js](https://img.shields.io/badge/Three.js-3D_Heatmap-000000?style=for-the-badge&logo=threedotjs&logoColor=white)](https://threejs.org/)
[![TailwindCSS](https://img.shields.io/badge/TailwindCSS-Responsive_UI-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)

## Qué es ZEIA Energy AI

**ZEIA Energy AI** es una plataforma web open-source de gestión y análisis energético para empresas comerciales, retail e industriales.

Muchas organizaciones pierden dinero cada mes en su recibo de electricidad porque los registros de sus sensores, las boletas eléctricas y los planos unifilares se analizan por separado. ZEIA integra automáticamente esas tres fuentes de información para detectar fugas nocturnas, picos en Hora Punta y penalidades por energía reactiva, traduciendo los hallazgos en visualizaciones claras y recomendaciones concretas de ahorro.

---

## Funcionalidades principales

- **Vista Ejecutiva con Mapa de Calor 3D:** Gemelo interactivo en Three.js que clasifica cada zona por semáforo (*Rojo*: alerta urgente, *Amarillo*: atención, *Verde*: consumo normal), con tarjeta de detalle por área, evolución mensual de boletas y simulador de ahorro.
- **Vista Técnica con Diagrama Unifilar 2D:** Topología eléctrica interactiva padre-hijo sin doble conteo, curvas horarias de consumo (`kWh`), potencia pico (`kW`), voltaje (`V`), corriente (`A`) y factor de potencia (`cos φ`), junto con anomalías detectadas mediante `IsolationForest` y pronóstico de demanda a 7 días con `LightGBM`.
- **Carga Multi-Archivo Universal:** Permite subir uno o múltiples CSVs de sensores (procesados con `Polars` y calibración física automática de `W / kW / MW`), múltiples boletas PDF (extracción tarifaria e histórica con `PyMuPDF`) y el plano unifilar eléctrico en DXF o PDF (`ezdxf`).
- **Exportación de Reporte PDF y Persistencia:** Genera y descarga un reporte ejecutivo en PDF con un clic (`jsPDF`), conserva los análisis realizados al recargar el navegador y permite volver a la empresa de muestra en cualquier momento desde **Restaurar Demo**.
- **Asistente 3D con Voz:** Personaje 3D interactivo con entrada por micrófono, respuestas en lenguaje natural, sugerencias contextuales y síntesis de voz neuronal en español (`edge-tts`).

---

## Cómo ejecutarlo en Localhost

La aplicación se ejecuta localmente en **`http://127.0.0.1:8001/`** (sin necesidad de instalar Node.js ni configurar claves previas):

1. **Clona el repositorio:**
   ```bash
   git clone https://github.com/DeskotMC/zeia-energy-ai-hackcis2026.git
   cd zeia-energy-ai-hackcis2026
   ```

2. **Inicia la aplicación:**
   - **En Windows (1 clic):** Haz doble clic en **`iniciar_zeia.bat`** *(crea `.venv`, instala las dependencias y abre `http://127.0.0.1:8001/` automáticamente)*.
   - **Desde terminal (Windows / Linux / macOS):**
     ```bash
     python -m venv .venv
     # Windows: .\.venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
     pip install -r backend/requirements.txt
     uvicorn backend.app.main:app --host 0.0.0.0 --port 8001
     ```

3. **Abre tu navegador** en **`http://127.0.0.1:8001/`**.

---

## IA Conversacional (Opcional)

El asistente funciona **100% local sin configuración adicional** gracias a su motor NLP integrado (`Scikit-Learn TF-IDF + Cosine Similarity`).

Si deseas potenciar las respuestas conversacionales con Google Gemini de forma opcional:
- **Archivo `.env` local:** Copia `.env.example` como `.env` en la raíz del proyecto y agrega tu clave *(archivo ignorado por Git)*:
  ```env
  GEMINI_API_KEY=tu_clave_aqui
  ```
- **Desde la interfaz web:** Haz clic en el botón de engranaje (**⚙️**) en el encabezado del chat para pegar tu clave (se guarda únicamente en el `localStorage` de tu navegador).

Si no se configura ninguna clave o falla la conexión, el sistema usa automáticamente el motor NLP local sin interrupciones.

---

## Estructura del proyecto

```text
zeia-energy-ai/
├── backend/
│   ├── app/
│   │   ├── ingesta.py          # ETL multi-CSV con Polars y calibración física
│   │   ├── parser_recibo.py    # Extracción multi-boleta PDF con PyMuPDF
│   │   ├── motor_ml.py         # Detección de anomalías (IsolationForest) y pronóstico (LightGBM)
│   │   ├── parser_unifilar.py  # Lectura de planos DXF/PDF -> mapa_calor.json
│   │   ├── nlp_bot.py          # Asistente híbrido (Gemini opcional + respaldo NLP local)
│   │   └── main.py             # API REST FastAPI, voz neuronal (/tts) y persistencia
│   └── requirements.txt        # Dependencias Python
├── frontend/
│   └── index.html              # Interfaz web responsiva (Tailwind + Three.js + Chart.js + jsPDF)
├── data/
│   ├── processed/              # Artefactos JSON de la empresa activa
│   ├── demo_backup/            # Respaldo de muestra para restaurar la demo en 1 clic
│   └── sample_data.csv         # Muestra ligera de 5,000 filas para pruebas rápidas
├── iniciar_zeia.bat            # Script de arranque 1-clic para Windows
├── render.yaml                 # Configuración para despliegue en Render
├── .env.example                # Plantilla de variables de entorno
└── .gitignore                  # Reglas de exclusión de archivos locales y temporales
```
