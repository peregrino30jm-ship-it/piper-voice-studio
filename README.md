# 🎙️ Piper Voice Studio (Qwen3-TTS + Piper TTS)

Aplicación de escritorio para Windows diseñada para **clonar y entrenar voces neuronales personalizadas** en formato **Piper TTS (`.onnx`)** con aceleración GPU NVIDIA RTX, lista para inferencia ultrarrápida en CPU (< 1 s por frase).

Incluye:
- **Instalación y puesta a punto automática** adaptada a tu tarjeta gráfica NVIDIA (RTX 2000 / 3000 / 4000 / 5000).
- **Generación autónoma de los 300 audios de entrenamiento** mediante **Qwen3-TTS (`1.7B-Base` / `0.6B-Base`)** o Fish Speech / OpenAudio S1-mini.
- **Limpieza automática de silencios y normalización** (FFmpeg 22.050 Hz Mono PCM 16-bit).
- **Entrenamiento (Fine-Tuning) en WSL 2** con soporte para **8 idiomas/modelos base** bajo demanda (`es`, `en-us`, `en-gb`, `pt-br`, `fr`, `de`, `it`, `zh`).
- **Exportación a `.onnx` y banco de pruebas acústicas** en tiempo real.
- **Interfaz multilingüe**: Español, English, Português, Français, Deutsch y 中文 (简体).

---

## 📋 Requisitos Previos

Solo necesitas:
1. **Sistema Operativo**: Windows 10 (actualizado) o Windows 11 (64-bit).
2. **Tarjeta Gráfica**: NVIDIA **GeForce RTX** (mínimo 6–8 GB VRAM recomendados; la app ajusta el `batch_size` y CUDA automáticamente según tu GPU).
3. **Drivers NVIDIA** actualizados en Windows.
4. **Espacio libre en disco**: Al menos **15 GB libres** para entornos virtuales y modelos.

Todo lo demás (**Python 3.11**, **CustomTkinter**, **FFmpeg**, **Piper Runtime**, **Qwen3-TTS**, **WSL 2 con Ubuntu**, **PyTorch CUDA** y **monotonic_align**) se descarga e instala automáticamente al abrir la app.
- Si tu equipo no tenía **WSL 2** activado, Windows te pedirá permiso de Administrador (UAC) y, como máximo, **1 reinicio** para habilitar la virtualización.
- *Solución rápida si Ubuntu quedó en WSL 1*: ejecuta en PowerShell (Administrador) `wsl --update` y `wsl --set-version Ubuntu 2` (en Windows 10, si pide actualizar el kernel, usa `https://aka.ms/wsl2kernel`).

---

## 🚀 Inicio Rápido y Primera Instalación

1. Descarga o clona este repositorio en una carpeta sin caracteres especiales (por ejemplo `C:\Proyectos\Piper-Voice-Studio`).
2. Ejecuta **`iniciar_piper_studio.bat`** (o `python app.py`).
   - El lanzador instalará `customtkinter` automáticamente si falta.
3. **Primera puesta a punto automática (Pestaña `1. Diagnóstico de Entorno`)**:
   - La app detectará tu GPU NVIDIA, VRAM y entorno WSL 2.
   - Al detectar componentes pendientes, aparecerá el **Asistente de Puesta a Punto**. Pulsa **Sí** (o el botón naranja **🚀 Descargar e Instalar Todo Automáticamente**).
   - Se te preguntará qué **Modelo Base de idioma** quieres descargar ahora (ocupa ~750 MB y tarda entre 1 y 5 minutos según tu conexión). Puedes elegir uno o pulsar *Omitir por ahora* para descargarlo más tarde bajo demanda en la pestaña de Entrenamiento.
   - El instalador descargará y configurará automáticamente:
     - `ffmpeg.exe` y `piper_bin/piper.exe` (Windows).
     - Python 3.11 aislado + entorno `qwen-tts/venv` con PyTorch CUDA.
     - Repositorio de Piper, `venv-linux` con PyTorch CUDA (`cu118`/`cu124`), parches de compatibilidad y compilación C++ de `monotonic_align` en WSL 2.
   - Cuando termine, sonará una **fanfarria de finalización** y los **13 componentes** aparecerán en verde (`✔ OK`) con el resumen operativo en la terminal derecha.

---

## 🧭 Manual Completo del Flujo de Trabajo

### Paso 1: Generar los 300 Audios de la Voz (Pestaña `2. Dataset y Limpieza`)

Para entrenar una voz natural sin que suene robótica, Piper necesita un dataset de **300 audios cortos** (~25–30 minutos netos) acompañados de un archivo `metadata.csv`.

#### 1.1. Prepara tu audio de referencia
- Consigue un clip limpio de la voz que quieres clonar de entre **10 y 30 segundos** (sin música de fondo, sin eco y sin cortes bruscos).
- Formato recomendado: `.wav` mono PCM 16-bit (22.050 Hz o 44.100 Hz).
- Anota la **transcripción exacta** (palabra por palabra, con puntuación) de lo que dice ese audio de referencia.

#### 1.2. Abre el Generador de Audios (Qwen3-TTS Studio)
1. En la pestaña **2. Dataset y Limpieza**, pulsa **🎙️ Crear Audios con Qwen3 / Fish Speech**.
2. Configura los campos del panel izquierdo:
   - **Motor**: Deja **`Qwen3-TTS 1.7B (Máxima Calidad)`** (usa ~4,7 GB VRAM; si tu GPU tiene menos memoria o buscas más velocidad, usa `Qwen3-TTS 0.6B`). *La primera vez descarga el modelo de HuggingFace automáticamente sin necesidad de token.*
   - **Nombre identificador de la voz**: Escribe un nombre corto sin tildes ni caracteres raros (ej: `mi_locutor`).
   - **Audio de referencia**: Selecciona tu `.wav` limpio de 10–30 segundos.
   - **Carpeta de salida**: Se autocompleta (ej: `...\Voz mi_locutor`). Puedes cambiarla si lo prefieres.
   - **Texto del audio de referencia**: Pega la transcripción exacta de tu audio de referencia.
3. **Carga las 300 frases** en el panel derecho:
   - Puedes usar la plantilla incluida **`300_frases_entrenamiento.txt`** (o crear tu propio `.txt` en UTF-8 con 1 frase por línea en el idioma que vayas a entrenar).
4. Pulsa **▶ Iniciar Generación**.
   - El proceso genera los 300 archivos `.wav` y crea automáticamente `metadata.csv`.
   - **Reanudación segura**: si se interrumpe a medias, vuelve a pulsar **Iniciar Generación** sin marcar *"Sobrescribir"*. Saltará los `.wav` ya creados y continuará donde lo dejó.
   - Al terminar, sonará la fanfarria y podrás cargar el dataset directamente en la pestaña 2.

---

### Paso 2: Validar y Limpiar Silencios (Pestaña `2. Dataset y Limpieza`)

1. Selecciona la carpeta donde se guardaron los 300 audios y `metadata.csv`.
2. Pulsa **Verificar Dataset** para confirmar que no faltan audios ni hay errores de formato en `metadata.csv`.
3. Pulsa **Iniciar Limpieza de Audios**:
   - Convierte todos los `.wav` listados en `metadata.csv` a **22.050 Hz, Mono, PCM 16-bit** y recorta silencios muertos al inicio y final mediante FFmpeg.
   - Guarda el resultado en la subcarpeta `limpios/` y excluye automáticamente cualquier audio de referencia para evitar avisos de archivos sobrantes.

---

### Paso 3: Preprocesar y Entrenar la Voz (Pestaña `3. Entrenamiento`)

1. Verifica los parámetros superiores:
   - **Voz Activa**: Selecciona o escribe el identificador de tu voz.
   - **Épocas Máximas**: Para español (`davefx`), el modelo base parte de la época `9.999`; sumar entre `+1.500` y `+4.000` épocas suele dar el mejor resultado (ej: `11700` a `14000`).
   - **Batch Size**: Recomendado `8` en 8 GB VRAM y `4` en 6 GB VRAM (puedes aplicarlo automáticamente desde la pestaña 1).
2. Selecciona el **Idioma / Modelo Base** que coincida con el idioma de tus 300 frases (`Español`, `English US`, `English UK`, `Português BR`, `Français`, `Deutsch`, `Italiano` o `中文`).
   - Puedes descargarlo antes pulsando **⬇ Descargar Modelo Base** (verás un aviso con el tamaño ~750 MB y el tiempo estimado de 1–5 min) o dejar que se descargue bajo demanda al iniciar el entrenamiento.
   - Cuando ya está disponible, el botón cambia a **✔ Modelo Base Listo**.
3. Pulsa **1. Preprocesar Dataset** y espera a que finalice la fonemización (`dataset.jsonl` y `config.json`).
4. Pulsa **2. Iniciar / Reanudar Entrenamiento**:
   - Se guardan checkpoints automáticamente cada 50 épocas.
   - Puedes detener de forma segura en cualquier momento con **Detener Seguro (Ctrl+C)** y reanudar más tarde desde el último checkpoint.
   - Al terminar, sonará la fanfarria de finalización.

---

### Paso 4: Exportar a ONNX y Probar la Voz (Pestaña `4. Exportar y Probar Voz`)

1. Pulsa **Buscar Checkpoints** y selecciona el checkpoint deseado (normalmente el último guardado).
2. Pulsa **Exportar a ONNX**: generará el archivo `.onnx` y su configuración `.onnx.json` listos para usar en producción.
3. Escribe una frase de prueba, ajusta si quieres los parámetros de calibración acústica y pulsa **▶ Sintetizar y Reproducir**:
   - **`length scale`** (velocidad/ritmo; valor base recomendado: `1.20`).
   - **`noise w`** (articulación fonética; valor base recomendado: `0.95`).
   - **`sentence silence`** (pausa entre frases; valor base recomendado: `0.35s`).

---

## ⚠️ Uso Responsable

Esta herramienta está diseñada para proyectos creativos, accesibilidad, locución y aplicaciones personales (como sistemas de karaoke o asistentes locales). **Clona únicamente voces para las que tengas permiso o consentimiento expreso.** El autor no se hace responsable del uso indebido del software.

## 📄 Licencia

Distribuido bajo licencia **MIT**. Consulta el archivo [LICENSE](LICENSE) para más detalles.
