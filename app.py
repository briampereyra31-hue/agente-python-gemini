"""Agente de Codificación de IA con Python y Gemini (Google AI Studio + Streamlit)."""

import ast
import os
import re
import streamlit as st
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# Configuración de página
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Agente de Codificación IA · Python + Gemini",
    page_icon="🐍",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Instrucciones de sistema por modo del agente
# ---------------------------------------------------------------------------
BASE_INSTRUCTION = (
    "Eres un agente experto de codificación en Python impulsado por Gemini. "
    "Respondes siempre en español con tono técnico claro y preciso. "
    "Tu código Python debe seguir estrictamente PEP 8, usar nombres descriptivos, "
    "incluir docstrings y comentarios breves donde aporten claridad, y preferir "
    "la biblioteca estándar de Python salvo que se soliciten librerías externas. "
    "Nunca inventes funciones ni módulos inexistentes."
)

MODE_INSTRUCTIONS = {
    "Generar código Python": (
        f"{BASE_INSTRUCTION}\n\n"
        "Modo activo: GENERACIÓN DE CÓDIGO.\n"
        "Al responder entrega siempre:\n"
        "1. Código completo y ejecutable en Python dentro de un bloque ```python.\n"
        "2. Explicación concisa paso a paso de cómo funciona.\n"
        "3. Al menos dos casos de prueba o ejemplos de uso."
    ),
    "Depurar y corregir errores": (
        f"{BASE_INSTRUCTION}\n\n"
        "Modo activo: DEPURACIÓN Y CORRECCIÓN.\n"
        "Al recibir código con errores o un traceback:\n"
        "1. Identifica y explica claramente la causa raíz del fallo.\n"
        "2. Entrega el código corregido completo en un bloque ```python.\n"
        "3. Indica qué cambió y cómo prevenir el error en el futuro."
    ),
    "Explicar y optimizar código": (
        f"{BASE_INSTRUCTION}\n\n"
        "Modo activo: EXPLICACIÓN Y OPTIMIZACIÓN.\n"
        "Al recibir un fragmento de código:\n"
        "1. Explica su funcionamiento bloque por bloque en lenguaje claro.\n"
        "2. Analiza su legibilidad y complejidad temporal/espacial.\n"
        "3. Propón una versión optimizada en un bloque ```python si aplica."
    ),
    "Crear pruebas unitarias": (
        f"{BASE_INSTRUCTION}\n\n"
        "Modo activo: PRUEBAS UNITARIAS.\n"
        "Genera una suite completa de pruebas con `unittest` o `pytest` que cubra "
        "casos normales, casos límite y manejo de errores, junto con el comando "
        "exacto para ejecutarlas."
    ),
}

QUICK_PROMPTS = [
    "Crea una función en Python que valide contraseñas seguras y devuelve qué requisitos faltan.",
    "Depura este código:\ndef promedio(lista):\n    total = 0\n    for i in range(len(lista) + 1):\n        total += lista[i]\n    return total / len(lista)",
    "Crea pruebas unitarias con unittest para una calculadora básica con manejo de división por cero.",
]


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def get_api_key() -> str | None:
    """Obtiene la API key desde Streamlit Secrets o variables de entorno."""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    env_key = os.environ.get("GEMINI_API_KEY")
    return env_key.strip() if env_key else None


def validate_python_blocks(markdown_text: str) -> tuple[int, list[str]]:
    """Valida sintácticamente con AST los bloques ```python de la respuesta."""
    blocks = re.findall(r"```python\s*\n(.*?)```", markdown_text, flags=re.DOTALL)
    errors = []
    for idx, code in enumerate(blocks, start=1):
        try:
            ast.parse(code)
        except SyntaxError as exc:
            errors.append(f"Bloque {idx}, línea {exc.lineno}: {exc.msg}")
    return len(blocks), errors


def build_contents(history: list[dict]) -> list[types.Content]:
    """Convierte el historial de chat de Streamlit al formato del SDK google-genai."""
    contents = []
    for msg in history:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=msg["content"])],
            )
        )
    return contents


# ---------------------------------------------------------------------------
# Estado inicial de la sesión
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# ---------------------------------------------------------------------------
# Barra lateral de configuración
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("Configuración del Agente")

    model_name = st.selectbox(
        "Modelo Gemini",
        options=["gemini-3.8-flash", "gemini-3.5-flash-lite"],
        index=0,
        help="Modelos compatibles con el nivel gratuito de Google AI Studio.",
    )

    agent_mode = st.selectbox(
        "Modo de codificación",
        options=list(MODE_INSTRUCTIONS.keys()),
        index=0,
    )

    temperature = st.slider(
        "Creatividad (temperatura)",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.1,
        help="Valores bajos (0.1 - 0.3) producen código más preciso y determinista.",
    )

    st.divider()
    st.subheader("Pruebas rápidas")
    for idx, sample in enumerate(QUICK_PROMPTS):
        label = sample.splitlines()[0][:55] + ("..." if len(sample) > 55 else "")
        if st.button(label, key=f"quick_{idx}", use_container_width=True):
            st.session_state.pending_prompt = sample

    st.divider()
    if st.button("Limpiar conversación", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Cabecera principal
# ---------------------------------------------------------------------------
st.title("🐍 Agente de Codificación IA con Python y Gemini")
st.caption(
    f"Modo actual: **{agent_mode}** · Modelo: `{model_name}` · "
    "Verificación automática de sintaxis Python activada"
)

api_key = get_api_key()
if not api_key:
    st.error(
        "No se encontró `GEMINI_API_KEY`. Configúrala en **Streamlit Cloud → Settings → Secrets** "
        "como `GEMINI_API_KEY = \"TU_CLAVE\"` o como variable de entorno en tu equipo."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Historial de conversación
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("syntax_note"):
            st.caption(msg["syntax_note"])

# ---------------------------------------------------------------------------
# Entrada de usuario y respuesta del agente
# ---------------------------------------------------------------------------
user_input = st.chat_input("Describe el código Python que necesitas, pega un error o pide pruebas...")

if st.session_state.pending_prompt:
    user_input = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Analizando y generando código Python..."):
            try:
                client = genai.Client(api_key=api_key)
                response = client.models.generate_content(
                    model=model_name,
                    contents=build_contents(st.session_state.messages),
                    config=types.GenerateContentConfig(
                        system_instruction=MODE_INSTRUCTIONS[agent_mode],
                        temperature=temperature,
                    ),
                )
                reply_text = response.text or "No se recibió respuesta del modelo."
                st.markdown(reply_text)

                num_blocks, syntax_errors = validate_python_blocks(reply_text)
                syntax_note = ""
                if num_blocks > 0:
                    if not syntax_errors:
                        syntax_note = (
                            f"✅ Verificación AST: {num_blocks} bloque(s) de código Python "
                            "con sintaxis válida."
                        )
                    else:
                        syntax_note = "⚠️ Revisión de sintaxis: " + " | ".join(syntax_errors)
                    st.caption(syntax_note)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": reply_text,
                        "syntax_note": syntax_note,
                    }
                )
            except Exception as exc:
                st.error(f"Error al consultar la API de Gemini: {exc}")
