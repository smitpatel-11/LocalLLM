
"""
LOCAL LLM ENGINE
Backend: llama.cpp
Model: Qwen3.5 2B Q4_K_M
Hardware: CPU-only, 16GB RAM
"""

import atexit
import shutil
import subprocess
import threading
import time
from pathlib import Path

import requests
from openai import OpenAI

MODEL_REPO = "ggufvault/Qwen3.5-2B-GGUF"
MODEL_QUANT = "Q4_K_M"
MODEL_NAME = f"{MODEL_REPO}:{MODEL_QUANT}"

HOST = "127.0.0.1"
PORT = 9931
BASE_URL = f"http://{HOST}:{PORT}/v1"
HEALTH_URL = f"http://{HOST}:{PORT}/health"

CPU_THREADS = 6
CONTEXT_SIZE = 4096
BATCH_SIZE = 512
PARALLEL_REQUESTS = 1

TEMPERATURE = 0.7
MAX_TOKENS = 512

STARTUP_TIMEOUT = 600
HEALTH_CHECK_INTERVAL = 2

PROJECT_DIR = Path(__file__).resolve().parent
LOG_FILE = PROJECT_DIR / "llm_server.log"

API_KEY = "local"

ENABLE_THINKING = False

client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
    timeout=180.0
)

_server_process = None
_log_handle = None
_startup_lock = threading.Lock()
_initialized = False

def is_server_running():
    """Check whether the local model server is ready."""

    try:
        response = requests.get(
            HEALTH_URL,
            timeout=2
        )

        return response.status_code == 200

    except requests.RequestException:
        return False


def start_server():
    """Start llama.cpp and load the model if needed."""

    global _server_process
    global _log_handle
    global _initialized

    with _startup_lock:

        if is_server_running():
            print("[LLM] Existing server detected.")
            _initialized = True
            return

        llama_path = shutil.which("llama")

        if llama_path is None:
            raise RuntimeError(
                "llama.cpp not found. Install it using:\n"
                "winget install llama.cpp\n"
                "Then restart your terminal."
            )

        command = [
            llama_path,
            "serve",

            "-hf", MODEL_NAME,

            "--host", HOST,
            "--port", str(PORT),

            "-c", str(CONTEXT_SIZE),
            "-t", str(CPU_THREADS),
            "-tb", str(CPU_THREADS),
            "-b", str(BATCH_SIZE),
            "-np", str(PARALLEL_REQUESTS),

            "--jinja",
        ]

        print("[LLM] Starting llama.cpp...")
        print(f"[LLM] Model: {MODEL_NAME}")

        _log_handle = open(
            LOG_FILE,
            "a",
            encoding="utf-8"
        )

        _server_process = subprocess.Popen(
            command,
            cwd=PROJECT_DIR,
            stdout=_log_handle,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW
            if hasattr(subprocess, "CREATE_NO_WINDOW")
            else 0
        )

        start_time = time.time()

        while time.time() - start_time < STARTUP_TIMEOUT:

            if _server_process.poll() is not None:
                raise RuntimeError(
                    "LLM server stopped unexpectedly. "
                    f"Check logs: {LOG_FILE}"
                )

            if is_server_running():
                _initialized = True
                print("[LLM] Model loaded and server ready.")
                return

            time.sleep(HEALTH_CHECK_INTERVAL)

        stop_server()

        raise TimeoutError(
            "LLM startup timed out. Check server logs."
        )

def initialize():
    """
    Initialize once.
    Subsequent calls reuse the existing server.
    """

    global _initialized

    if _initialized and is_server_running():
        return

    start_server()

def generate(
    prompt,
    system_prompt="You are a helpful AI assistant.",
    temperature=TEMPERATURE,
    max_tokens=MAX_TOKENS
):
    """
    Generate a response using the local model.
    Can be called from any Python function.
    """

    initialize()

    response = client.chat.completions.create(
        model=MODEL_NAME,

        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=temperature,
        max_tokens=max_tokens,

        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": ENABLE_THINKING
            }
        }
    )

    return response.choices[0].message.content

def stop_server():
    """Stop only the server process started by this file."""

    global _server_process
    global _log_handle
    global _initialized

    if _server_process is not None:

        if _server_process.poll() is None:
            _server_process.terminate()

            try:
                _server_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                _server_process.kill()
                _server_process.wait()

        _server_process = None

    if _log_handle is not None:
        _log_handle.close()
        _log_handle = None

    _initialized = False


atexit.register(stop_server)


if __name__ == "__main__":

    try:
        initialize()

        print("\nLocal LLM is running.")
        print(f"API: {BASE_URL}")
        print("Press CTRL+C to stop.\n")

        while True:
            time.sleep(1)

    except KeyboardInterrupt:
        print("\n[LLM] Shutting down...")

    finally:
        stop_server()
