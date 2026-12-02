import json
import os
import uuid

import httpx
import streamlit as st


API_BASE_URL = os.getenv("CHAT_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Localmind — Ollama Chat",
    page_icon="✳",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp { background: #101114; color: #eeece8; }
    [data-testid="stSidebar"] { background: #151619; }
    [data-testid="stChatInput"] { border-color: #45483c; }
    .hero { padding: 5vh 0 2vh; text-align: center; }
    .hero-mark { color: #d3f27a; font-size: 34px; }
    .hero h1 { font-size: clamp(2.3rem, 6vw, 3.5rem); letter-spacing: -0.06em; }
    .hero h1 span { color: #d3f27a; }
    .hero p, .caption { color: #99989a; }
    </style>
    """,
    unsafe_allow_html=True,
)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversations" not in st.session_state:
    st.session_state.conversations = []
if "model" not in st.session_state:
    st.session_state.model = os.getenv("OLLAMA_MODEL", "qwen3:8b")


def get_models() -> list[str]:
    response = httpx.get(f"{API_BASE_URL}/models", timeout=12)
    response.raise_for_status()
    payload = response.json()
    return payload["models"]


def render_message(message: dict[str, str]) -> None:
    with st.chat_message(message["role"]):
        if reasoning := message.get("reasoning"):
            with st.status("Model reasoning", state="complete", expanded=False):
                st.markdown(reasoning)
        st.markdown(message["content"])


with st.sidebar:
    st.markdown("## ✳ localmind")
    st.caption("Private chat, powered by your Ollama server")
    st.divider()
    st.markdown("**MODEL**")
    try:
        models = get_models()
        if models:
            default_index = models.index(st.session_state.model) if st.session_state.model in models else 0
            st.session_state.model = st.selectbox("Choose a model", models, index=default_index)
        else:
            st.warning("No models found on the Ollama server.")
    except (httpx.HTTPError, KeyError, ValueError) as error:
        st.warning(f"Could not reach Ollama: {error}")
        st.caption("Check OLLAMA_BASE_URL in the backend environment.")

    if st.button("＋  New chat", use_container_width=True, type="primary"):
        if st.session_state.messages:
            first_user_message = next(
                (item["content"] for item in st.session_state.messages if item["role"] == "user"),
                "New conversation",
            )
            st.session_state.conversations.insert(0, first_user_message[:42])
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("**RECENTS**")
    for title in st.session_state.conversations[:8]:
        st.caption(f"◷  {title}")

    st.divider()
    st.caption(f"Connected through FastAPI · {st.session_state.model}")
    st.caption("Live reasoning is shown when the selected model provides it.")

st.markdown(
    """
    <div class="hero">
      <div class="hero-mark">✳</div>
      <h1>Ideas, meet<br><span>intelligence.</span></h1>
      <p>A private conversation with your local AI.<br>No cloud. No noise. Just possibilities.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not st.session_state.messages:
    suggestions = st.columns(3)
    prompts = [
        "Help me brainstorm a creative project",
        "Explain a complex idea simply",
        "Help me write a thoughtful message",
    ]
    for column, prompt in zip(suggestions, prompts):
        if column.button(prompt, use_container_width=True):
            st.session_state.pending_prompt = prompt
            st.rerun()

for message in st.session_state.messages:
    render_message(message)

prompt = st.chat_input("Ask anything…")
if prompt is None:
    prompt = st.session_state.pop("pending_prompt", None)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    render_message({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        status = st.status("Waiting for model reasoning…", expanded=True)
        with status:
            reasoning_view = st.empty()
        answer_view = st.empty()
        reasoning = ""
        answer = ""

        try:
            with httpx.stream(
                "POST",
                f"{API_BASE_URL}/chat/stream",
                json={
                    "thread_id": st.session_state.thread_id,
                    "message": prompt,
                    "model": st.session_state.model,
                },
                timeout=None,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:].strip())
                    event_type = event.get("type")
                    content = event.get("content", "")

                    if event_type == "reasoning":
                        if not reasoning:
                            status.update(label="Model is thinking…", state="running", expanded=True)
                        reasoning += content
                        reasoning_view.markdown(reasoning + " ▌")
                    elif event_type == "answer":
                        if not answer:
                            status.update(label="Generating answer…", state="running", expanded=True)
                        answer += content
                        answer_view.markdown(answer + " ▌")
                    elif event_type == "error":
                        raise RuntimeError(event.get("message", "The model stream failed."))
                    elif event_type == "done":
                        break

            if reasoning:
                reasoning_view.markdown(reasoning)
                status.update(label="Model reasoning", state="complete", expanded=False)
            else:
                reasoning_view.info("The selected model did not send a separate reasoning trace.")
                status.update(label="No reasoning trace received", state="complete", expanded=False)
            if not answer:
                raise RuntimeError("The model finished without returning answer text.")
            answer_view.markdown(answer)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "reasoning": reasoning}
            )
        except (httpx.HTTPError, json.JSONDecodeError, RuntimeError) as error:
            status.update(label="Model response failed", state="error", expanded=True)
            st.error(f"Couldn't get a response from the chat API: {error}")
