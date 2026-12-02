# Localmind — LangGraph, FastAPI, Streamlit, and Ollama

A chat application with a Streamlit UI, FastAPI backend, and LangGraph conversation workflow. The backend connects to the Ollama server at `http://140.238.231.213:3010` by default and uses `qwen3:8b`.

## Requirements

- Python 3.10+
- An Ollama server reachable by the machine running the FastAPI backend
- The configured Ollama model installed on that server

## Start the app

Run this single command from the project folder:

```sh
./run.sh
```

The script creates `.venv` and installs dependencies on first run, then starts FastAPI and Streamlit together. Open `http://localhost:8501`. Press Ctrl+C in the terminal to stop both services. FastAPI's interactive API documentation is at `http://localhost:8000/docs`.

## Configuration

You can override the defaults before running the script:

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://140.238.231.213:3010` | Base URL of the Ollama API |
| `OLLAMA_MODEL` | `qwen3:8b` | Default model tag |
| `OLLAMA_TIMEOUT` | `180` | Model request timeout in seconds |
| `ALLOWED_ORIGINS` | `http://localhost:8501` | Comma-separated browser origins allowed by FastAPI |

For example:

```sh
OLLAMA_BASE_URL=http://140.238.231.213:3010 OLLAMA_MODEL=qwen3:8b ./run.sh
```

The Streamlit app lists models available on the configured Ollama server. Each new chat gets its own LangGraph thread; chat history is retained in Streamlit's current browser session and in the backend's in-memory checkpointer while the backend process is running. Models that support Ollama's reasoning mode (including the configured `qwen3:8b`) stream their reasoning tokens live in the expanded "Model is thinking…" status panel before the answer. When the response finishes, the panel collapses so only the answer remains visible; expand it to review the trace. The panel shows the trace provided by the model; unsupported models or server configurations may not provide one.

## Network note

The FastAPI process needs network access to Ollama. Keep FastAPI bound to localhost unless you have a reason to expose it, and protect any publicly reachable API with authentication and appropriate network controls.
