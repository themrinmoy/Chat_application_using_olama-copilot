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
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask anything…")
if prompt is None:
    prompt = st.session_state.pop("pending_prompt", None)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                response = httpx.post(
                    f"{API_BASE_URL}/chat",
                    json={
                        "thread_id": st.session_state.thread_id,
                        "message": prompt,
                        "model": st.session_state.model,
                    },
                    timeout=None,
                )
                response.raise_for_status()
                answer = response.json()["response"]
            except (httpx.HTTPError, KeyError, ValueError) as error:
                answer = f"Couldn't get a response from the chat API: {error}"
                st.error(answer)
            else:
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
