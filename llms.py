"""
Three LLM levels for agentic workflows. Settings live in llms.toml.

    from llms import easy, mid, hard, LLM

    easy("Is this urgent? ...")                         # text
    easy("Classify this ticket: ...", schema=Ticket)    # a pydantic object
    mid("Save a haiku to haiku.txt", tools=[write_file])  # runs your functions
    hard("Plan this: ...", system="You are an architect.")

    reviewer = LLM("mid", system="You review Python code. List only real bugs.")
    reviewer(code)

A tool is a normal Python function with type hints and a docstring. The model
decides when to call it, so only pass functions you are happy for it to run.
"""

import hashlib
import inspect
import os
import re
import threading
import tomllib
from pathlib import Path

import openai
import requests
from pydantic import ConfigDict, ValidationError, create_model

CONFIG_FILE = Path(os.environ.get("LLMS_CONFIG") or Path(__file__).with_name("llms.toml"))


class LLMError(RuntimeError):
    """The LLM could not produce a usable answer."""


def load_levels():
    """Return {level name: settings}, with the defaults filled in."""
    with open(CONFIG_FILE, "rb") as file:
        config = tomllib.load(file)
    return {
        name: {**config["defaults"], **settings}
        for name, settings in config["levels"].items()
    }


def local_name(level, cfg):
    """
    Name of the tuned model that setup creates in Ollama. It changes with the
    settings built into the model, so a stale setup is noticed, not used.
    """
    key = f"{cfg['model']}|{cfg['context']}|{cfg['threads']}"
    return f"llms-{level}:{hashlib.sha256(key.encode()).hexdigest()[:8]}"


# Local models share one CPU, so local requests run one at a time.
_local_lock = threading.Lock()


class LLM:
    """One level from llms.toml, optionally with its own system prompt and tools."""

    def __init__(self, level, system=None, tools=()):
        levels = load_levels()
        if level not in levels:
            raise LLMError(f"No level '{level}' in {CONFIG_FILE}. Found: {', '.join(levels)}")

        self.level = level
        self.cfg = levels[level]
        self.system = (self.cfg.get("prompt", "") if system is None else system).strip()
        self.tools = list(tools)
        self.is_local = self.cfg["provider"] == "ollama"
        self.model = local_name(level, self.cfg) if self.is_local else self.cfg["model"]
        self._client = None

    def __call__(self, prompt, system=None, schema=None, tools=None,
                 max_tokens=None, temperature=None, max_steps=10):
        """
        prompt     text, or a list of {"role", "content"} messages
        system     replaces the system prompt for this call
        schema     a pydantic model class; returns an instance of it
        tools      Python functions the model may call
        max_steps  how many rounds of tool calls to allow
        """
        tools = {f.__name__: f for f in (self.tools if tools is None else tools)}
        if schema and tools:
            raise ValueError("Use schema or tools in one call, not both.")

        system = self.system if system is None else system
        messages = [{"role": "system", "content": system}] if system else []
        messages += [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt

        options = {
            "max_tokens": max_tokens or self.cfg["max_tokens"],
            "temperature": self.cfg["temperature"] if temperature is None else temperature,
        }
        if self.cfg.get("thinking") is False:
            options["reasoning_effort"] = "none"

        if schema:
            return self._structured(messages, schema, options)
        if tools:
            return self._with_tools(messages, tools, options, max_steps)
        return self._text(self._send(messages, options))

    def _structured(self, messages, schema, options):
        options["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
        }
        for attempt in range(2):
            text = self._text(self._send(messages, options))
            try:
                return schema.model_validate_json(text)
            except ValidationError as error:
                problem = error
                messages = messages + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"That was not valid: {error}\nReturn corrected JSON only."},
                ]
        raise LLMError(f"{self.level} did not match {schema.__name__}: {problem}")

    def _with_tools(self, messages, tools, options, max_steps):
        arg_models = {name: _arguments_model(f) for name, f in tools.items()}
        options["tools"] = [
            {"type": "function", "function": {
                "name": name,
                "description": inspect.getdoc(f) or name,
                "parameters": arg_models[name].model_json_schema(),
            }}
            for name, f in tools.items()
        ]
        for _ in range(max_steps):
            choice = self._send(messages, options)
            calls = choice.message.tool_calls
            if not calls:
                return self._text(choice)

            messages = messages + [{
                "role": "assistant",
                "content": _without_thinking(choice.message.content),
                "tool_calls": [
                    {"id": c.id, "type": "function", "function": {
                        "name": c.function.name, "arguments": c.function.arguments}}
                    for c in calls
                ],
            }]
            for call in calls:
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": _run_tool(call.function, tools, arg_models),
                })
        raise LLMError(f"{self.level} did not finish within {max_steps} steps.")

    def _send(self, messages, options):
        """Send one request and return the model's reply."""
        self._check_length(messages, options)
        try:
            if self.is_local:
                with _local_lock:
                    self._free_ram()
                    response = self._request(messages, options)
            else:
                response = self._request(messages, options)
        except openai.NotFoundError as error:
            hint = "Run: python setup_models.py" if self.is_local else "Check model and base_url."
            raise LLMError(f"Model for '{self.level}' not found. {hint}") from error
        except openai.APITimeoutError as error:
            raise LLMError(f"{self.level} took over {self.cfg['timeout']}s.") from error
        except (openai.APIConnectionError, requests.ConnectionError) as error:
            hint = "Is the Ollama app running?" if self.is_local else ""
            raise LLMError(f"Cannot reach {self.cfg['base_url']}. {hint}") from error
        except openai.APIStatusError as error:
            raise LLMError(f"{self.level} failed ({error.status_code}): {error.message}") from error
        return response.choices[0]

    def _request(self, messages, options):
        if self._client is None:
            key = "ollama"
            if not self.is_local:
                key = os.environ.get(self.cfg["api_key_env"])
                if not key:
                    raise LLMError(f"Set the environment variable {self.cfg['api_key_env']}.")
            self._client = openai.OpenAI(
                base_url=self.cfg["base_url"], api_key=key, timeout=self.cfg["timeout"],
                max_retries=0 if self.is_local else 2,
            )
        return self._client.chat.completions.create(
            model=self.model, messages=messages, **options
        )

    def _text(self, choice):
        text = _without_thinking(choice.message.content)
        if choice.finish_reason == "length":
            raise LLMError(f"{self.level} ran out of tokens. Raise max_tokens. Got: {text[-200:]!r}")
        if not text:
            raise LLMError(f"{self.level} returned an empty answer.")
        return text

    def _check_length(self, messages, options):
        """Stop before the model silently drops the start of a long input."""
        size = sum(len(str(m.get("content", ""))) + len(str(m.get("tool_calls", ""))) for m in messages)
        tokens = size // 4 + options["max_tokens"]      # about 4 characters per token
        if tokens > self.cfg["context"]:
            raise LLMError(
                f"Too long for {self.level}: about {tokens} tokens including the answer, "
                f"limit {self.cfg['context']}. Send less text or raise context in llms.toml."
            )

    def _free_ram(self):
        """Unload our other local models when one of them must run alone."""
        host = self.cfg["base_url"].removesuffix("/v1")
        alone = {f"llms-{n}" for n, c in load_levels().items() if c.get("alone")}
        me = self.model.split(":")[0]
        for model in requests.get(host + "/api/ps", timeout=10).json()["models"]:
            other = model["name"].split(":")[0]
            if other.startswith("llms-") and other != me and (me in alone or other in alone):
                requests.post(host + "/api/generate", timeout=60,
                              json={"model": model["name"], "keep_alive": 0})


def _without_thinking(text):
    """Some models put their private reasoning in the answer. Remove it."""
    return re.sub(r"^\s*<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def _arguments_model(function):
    """Describe a function's parameters as a pydantic model."""
    fields = {
        name: (
            str if p.annotation is p.empty else p.annotation,
            ... if p.default is p.empty else p.default,
        )
        for name, p in inspect.signature(function, eval_str=True).parameters.items()
    }
    return create_model(function.__name__, __config__=ConfigDict(extra="forbid"), **fields)


def _run_tool(call, tools, arg_models):
    """Run one tool. Errors go back to the model so it can correct itself."""
    if call.name not in tools:
        return f"ERROR: no tool named {call.name}. Available: {', '.join(tools)}"
    try:
        args = arg_models[call.name].model_validate_json(call.arguments or "{}")
        result = tools[call.name](**{name: getattr(args, name) for name in type(args).model_fields})
        return "Done." if result is None else str(result)
    except Exception as error:
        return f"ERROR: {type(error).__name__}: {error}"


easy: LLM
mid: LLM
hard: LLM


def __getattr__(name):
    """Create each level the first time it is used: from llms import easy"""
    if not name.startswith("_") and name in load_levels():
        globals()[name] = LLM(name)
        return globals()[name]
    raise AttributeError(f"No level '{name}' in {CONFIG_FILE}")
