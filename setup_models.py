"""
Download, tune and test the local models in llms.toml.

Run once, and again after changing a local model, context or threads.
It is safe to repeat: models you already have are not downloaded again.
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path

import psutil
import requests

from llms import LLM, LLMError, load_levels, local_name

GB = 1e9
SPARE_DISK = 2 * GB


def api(host, method, path, **body):
    response = requests.request(method, host + path, json=body or None, timeout=600)
    if not response.ok:
        sys.exit(f"Ollama error on {path}: {response.text}")
    return response.json() if response.content else {}


def installed(host):
    return {m["name"].lower(): m["size"] for m in api(host, "GET", "/api/tags")["models"]}


def free_disk(host, models):
    """Free space where Ollama keeps its models, which may be on another drive."""
    folder = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama")
    if models:
        modelfile = api(host, "POST", "/api/show", model=next(iter(models)))["modelfile"]
        for line in modelfile.splitlines():
            if line.startswith("FROM ") and Path(line[5:]).is_file():
                folder = Path(line[5:]).parent
    return shutil.disk_usage(folder if folder.exists() else Path.home()).free


def check_disk(model, size, free):
    if size > free - SPARE_DISK:
        sys.exit(f"\nNot enough disk space: {model} needs {size / GB:.1f} GB, {free / GB:.1f} GB is free.")


def show_progress(done, total):
    if sys.stdout.isatty() and total:
        print(f"\r  {done / GB:.1f} / {total / GB:.1f} GB ", end="", flush=True)


def download(host, model, free):
    print("  downloading...")
    if model.startswith("hf.co/"):
        download_hugging_face(host, model, free)
    else:
        with requests.post(host + "/api/pull", json={"model": model}, stream=True, timeout=600) as r:
            for line in r.iter_lines():
                step = json.loads(line)
                if "error" in step:
                    sys.exit(f"\nCould not download {model}: {step['error']}")
                if step.get("total"):
                    check_disk(model, step["total"] - step.get("completed", 0), free)
                    show_progress(step.get("completed", 0), step["total"])
    if sys.stdout.isatty():
        print()


def download_hugging_face(host, model, free):
    """
    Pass the model file from Hugging Face straight to Ollama. Ollama 0.40 cannot
    pull these itself ("no Location header in response").
    """
    repo, _, quant = model.removeprefix("hf.co/").partition(":")
    base = f"https://hf.co/v2/{repo}"
    manifest = requests.get(f"{base}/manifests/{quant or 'latest'}", timeout=60,
                            headers={"User-Agent": "ollama/0.40"})
    if not manifest.ok:
        sys.exit(f"Could not find {model} on Hugging Face: {manifest.text[:200]}")
    file = next(x for x in manifest.json()["layers"] if x["mediaType"].endswith("image.model"))
    digest, size = file["digest"], file["size"]
    check_disk(model, size, free)

    blob = f"{host}/api/blobs/{digest}"
    if requests.head(blob, timeout=60).status_code != 200:
        with requests.get(f"{base}/blobs/{digest}", stream=True, timeout=60) as source:
            source.raise_for_status()

            def chunks():
                done = 0
                for chunk in source.iter_content(4 << 20):
                    done += len(chunk)
                    show_progress(done, size)
                    yield chunk

            # Ollama checks the content against the digest.
            upload = requests.post(blob, data=chunks(), timeout=600)
        if not upload.ok:
            sys.exit(f"\nCould not save {model}: {upload.text}")
    api(host, "POST", "/api/create", model=model, files={"model.gguf": digest}, stream=False)


def fastest_threads(host, model):
    """Time the likely best thread counts, because it differs between CPUs."""
    logical = psutil.cpu_count()
    options = sorted({psutil.cpu_count(logical=False) or logical, logical})
    if len(options) == 1:
        return options[0]

    speeds = {}
    for threads in options:
        for tokens in (1, 48):      # the first call only loads the model
            result = api(host, "POST", "/api/generate", model=model, stream=False,
                         prompt="Explain how a CPU cache works.",
                         options={"num_thread": threads, "num_predict": tokens})
        speeds[threads] = result["eval_count"] / result["eval_duration"] * 1e9
        print(f"  {threads} threads: {speeds[threads]:.1f} tokens/s")
    api(host, "POST", "/api/generate", model=model, keep_alive=0)
    return max(speeds, key=speeds.get)


def test(level):
    """Check that a level can answer and can use a tool."""
    def get_stock(product: str) -> str:
        """Return how many units of a product are in stock."""
        used.append(product)
        return "417 units"

    llm, used = LLM(level), []
    start = time.time()
    try:
        llm("Reply with one word: ready")
        answer = llm("How many units of the product 'lamp' are in stock?", tools=[get_stock])
    except LLMError as error:
        print(f"  {level}: FAILED - {error}")
        return False
    ok = bool(used) and "417" in answer
    print(f"  {level}: {'OK' if ok else 'answers, but tool use FAILED'} ({time.time() - start:.0f}s)")
    return ok


def main():
    levels = load_levels()
    local = {name: cfg for name, cfg in levels.items() if cfg["provider"] == "ollama"}
    threads = {}

    for level, cfg in local.items():
        host, model = cfg["base_url"].removesuffix("/v1"), cfg["model"]
        print(f"\n[{level}] {model}")
        try:
            models = installed(host)
        except requests.ConnectionError:
            sys.exit("Ollama is not running. Start it, or install it from https://ollama.com")

        if model.lower() not in models:
            download(host, model, free_disk(host, models))
            models = installed(host)

        size, free = models[model.lower()], psutil.virtual_memory().available
        print(f"  size {size / GB:.1f} GB, free RAM {free / GB:.1f} GB")
        if size * 1.15 > free:
            print("  WARNING: this may not fit. Close some apps or choose a smaller model.")

        if not cfg["threads"] and host not in threads:
            threads[host] = fastest_threads(host, model)

        tuned = local_name(level, cfg)
        api(host, "POST", "/api/create", model=tuned, stream=False, **{"from": model},
            parameters={"num_ctx": cfg["context"], "num_thread": cfg["threads"] or threads[host]})

        # Remove the versions made by earlier setups. They share the model's files.
        for name in models:
            if name.startswith(f"llms-{level}:") and name != tuned:
                api(host, "DELETE", "/api/delete", model=name)

    print("\nTesting")
    results = [test(level) for level in levels]
    print("\nReady." if all(results) else "\nSome levels need attention, see above.")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
