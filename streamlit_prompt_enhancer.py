# streamlit_prompt_enhancer.py
"""
A Streamlit app that turns a user's Role, Context, and Task into a better
prompt. It outputs the improved prompt in three formats: Plain text,
XML, and JSON. The app asks for the user's OpenAI API key securely
and uses OpenAI's latest **Responses API** for text generation.

Important: The app only returns an *improved prompt*. It does not
execute the prompt.
"""

from __future__ import annotations

import json
import os
from textwrap import dedent
from typing import Dict

import streamlit as st
from openai import OpenAI
from xml.sax.saxutils import escape as xml_escape

# ------------------------- UI SETUP -----------------------------------------
st.set_page_config(page_title="Prompt Enhancer", page_icon="✨", layout="centered")
st.title("✨ Prompt Enhancer (Role • Context • Task)")
st.caption(
    "Builds a clearer, stronger prompt that *always* asks the model to clarify assumptions before responding."
)

# Sidebar: API key input (hidden)
st.sidebar.header("🔐 API Access")
api_key = st.sidebar.text_input(
    "Enter your OpenAI API key",
    type="password",
    help="Your key is only held in memory for this session and is not stored.",
)

# Main inputs
with st.form("prompt_form"):
    col1, col2 = st.columns(2)
    with col1:
        role = st.text_input(
            "Role",
            placeholder="e.g., You are an experienced Python developer",
        )
    with col2:
        context = st.text_input(
            "Context",
            placeholder=(
                "e.g., I am a beginner learning to use AI for coding"
            ),
        )

    task = st.text_area(
        "Task",
        placeholder=(
            "e.g., Help me build a Streamlit app that summarizes CSV files"
        ),
        height=120,
    )

    submitted = st.form_submit_button("Generate Enhanced Prompt ✨")

# ---------------------- HELPER FUNCTIONS ------------------------------------

def instruct_model_input(role: str, context: str, task: str) -> str:
    """Compose a single-string instruction for the Responses API.

    We ask the model to *only* produce an improved prompt, not to execute it.
    The improved prompt must instruct the assistant to clarify assumptions.
    """
    return dedent(
        f"""
        You are a senior prompt-engineering assistant.
        Turn the following inputs into a single **improved prompt** for an LLM.

        Constraints:
        - Output **only** the improved prompt (plain text). Do not include extra commentary.
        - The improved prompt must: (1) be concise but complete, (2) structure the steps the
          assistant should follow, (3) specify inputs/outputs, constraints, tone, and success
          criteria where useful, and (4) **require the assistant to list assumptions and ask any
          clarifying questions before responding**.
        - Do **not** answer the user's task.

        Inputs:
        ROLE: {role.strip() if role else "(none provided)"}
        CONTEXT: {context.strip() if context else "(none provided)"}
        TASK: {task.strip() if task else "(none provided)"}
        """
    ).strip()


def to_xml(enhanced_prompt: str, role: str, context: str, task: str) -> str:
    """Return an XML representation that wraps the improved prompt."""
    return (
        "<enhancedPrompt>\n"
        f"  <role>{xml_escape(role)}</role>\n"
        f"  <context>{xml_escape(context)}</context>\n"
        f"  <task>{xml_escape(task)}</task>\n"
        "  <requirements>Assistant must list assumptions and ask clarifying questions before responding.</requirements>\n"
        f"  <prompt>{xml_escape(enhanced_prompt)}</prompt>\n"
        "</enhancedPrompt>"
    )


def to_json(enhanced_prompt: str, role: str, context: str, task: str) -> str:
    """Return a JSON string that contains the improved prompt and metadata."""
    payload: Dict[str, object] = {
        "role": role,
        "context": context,
        "task": task,
        "requires_clarification": True,
        "enhanced_prompt": enhanced_prompt,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


# ------------------------ GENERATION LOGIC ----------------------------------
model_name = "gpt-4o-mini"  # Small, fast, and recommended for text generation.

if submitted:
    if not api_key:
        st.error("Please enter your OpenAI API key in the sidebar to continue.")
        st.stop()

    if not (role and context and task):
        st.warning("Please fill Role, Context, and Task to get the best result.")

    # Initialize client with the provided key (kept only in memory for this session)
    client = OpenAI(api_key=api_key)

    user_instruction = instruct_model_input(role, context, task)

    with st.spinner("Contacting OpenAI and crafting your improved prompt…"):
        try:
            # Use the latest Responses API
            resp = client.responses.create(
                model=model_name,
                input=user_instruction,
            )

            # Extract the model's text output robustly
            enhanced_prompt = resp.output_text if hasattr(resp, "output_text") else None
            if not enhanced_prompt:
                # Fallback: inspect structured content
                try:
                    enhanced_prompt = resp.responses[0].content[0].text
                except Exception:
                    enhanced_prompt = ""

        except Exception as e:
            st.error(f"OpenAI error: {e}")
            st.stop()

    enhanced_prompt = (enhanced_prompt or "").strip()
    if not enhanced_prompt:
        st.error("No text was returned by the model. Please try again.")
        st.stop()

    # Show outputs in three formats with built-in copy buttons
    st.success("Done! Your improved prompt is ready below.")
    tab1, tab2, tab3 = st.tabs(["Plain text", "XML", "JSON"])

    with tab1:
        st.code(enhanced_prompt, language="markdown")

    with tab2:
        xml_text = to_xml(enhanced_prompt, role, context, task)
        st.code(xml_text, language="xml")

    with tab3:
        json_text = to_json(enhanced_prompt, role, context, task)
        st.code(json_text, language="json")

# ----------------------- FOOTER / HELP --------------------------------------
with st.expander("What does this app do?"):
    st.markdown(
        dedent(
            """
            **This app** converts your Role, Context, and Task into a strong prompt for an LLM.
            It uses OpenAI's **Responses API** to generate only the improved prompt and then
            presents it in three formats. The prompt itself *forces* the assistant to first
            state assumptions and ask clarifying questions before answering, which helps reduce
            misunderstandings and hallucinations.

            *Tip:* Save your favorite Role/Context snippets for reuse.
            """
        )
    )
