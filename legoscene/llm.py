"""OpenAI-compatible chat client for the MANSION planning interfaces."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

from openai import BadRequestError, DefaultHttpxClient, OpenAI

from .progress import archive_llm_request, message, step

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class OpenAIWrapper:
    def __init__(self, config_path: str | Path = "config/llm.json") -> None:
        path = Path(config_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        config = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("LLM config must be a JSON object")
        for name in ("base_url", "model", "api_key"):
            if not isinstance(config.get(name), str) or not config[name].strip():
                raise ValueError(f"Fill in '{name}' in the LLM config file: {path}")
        endpoint = urlsplit(config["base_url"])
        if endpoint.scheme not in ("http", "https") or not endpoint.netloc:
            raise ValueError("LLM base_url must be an HTTP or HTTPS URL")

        self.model_name = config["model"]
        # Defaults follow MANSION's LLM configuration.
        self.max_tokens = config.get("max_tokens", 20000)
        if type(self.max_tokens) is not int or self.max_tokens <= 0:
            raise ValueError("LLM max_tokens must be a positive integer")
        self.temperature = 0.3
        self.thinking = config.get("thinking")
        if self.thinking not in (None, "enabled", "disabled"):
            raise ValueError("LLM thinking must be enabled or disabled")
        self._client_kwargs = {
            "base_url": config["base_url"],
            "api_key": config["api_key"],
            "timeout": 200.0,
            "max_retries": 3,
        }
        self._client = None

    @property
    def client(self):
        if self._client is None:
            endpoint = urlsplit(self._client_kwargs["base_url"])
            proxies = getproxies()
            proxy = proxies.get(endpoint.scheme)
            # HTTPX parses unused ALL_PROXY too; retain the effective HTTPS/HTTP proxy.
            if proxy and urlsplit(proxies.get("all", "")).scheme == "socks":
                mounts = {f"all://{endpoint.hostname}": None} if proxy_bypass(endpoint.hostname) else {}
                self._client = OpenAI(**self._client_kwargs, http_client=DefaultHttpxClient(proxy=proxy, mounts=mounts))
            else:
                self._client = OpenAI(**self._client_kwargs)
        return self._client

    def chat(self, messages, stop=None, *, max_tokens=None, temperature=None, json_mode=False) -> str:
        reasoning = any(name in self.model_name.lower() for name in ("gpt-5", "o1-", "o3-"))
        token_parameter = "max_completion_tokens" if reasoning else "max_tokens"
        params = {
            "model": self.model_name,
            "messages": messages,
            token_parameter: self.max_tokens if max_tokens is None else min(max_tokens, self.max_tokens),
        }
        if json_mode:
            params["response_format"] = {"type": "json_object"}
        if not reasoning:
            params["temperature"] = self.temperature if temperature is None else temperature
            if stop:
                params["stop"] = stop
        if self.thinking is not None:
            params["extra_body"] = {"thinking": {"type": self.thinking}}

        archive = archive_llm_request(params)
        with step(f"LLM 请求（{self.model_name}）", heartbeat=True, level="DEBUG") as task:
            task.update("等待模型响应")
            try:
                response = self.client.chat.completions.create(**params)
            except BadRequestError as exc:
                # Retain MANSION's compatibility retry for completion-token models.
                if "max_tokens" not in str(exc) or "max_completion_tokens" not in str(exc):
                    raise
                message("参数兼容重试：改用 max_completion_tokens")
                params["max_completion_tokens"] = params.pop("max_tokens", self.max_tokens)
                if "temperature" in str(exc):
                    params.pop("temperature", None)
                response = self.client.chat.completions.create(**params)
            text = response.choices[0].message.content
            if text is None:
                raise ValueError("LLM returned no text content")
            if archive is not None:
                archive.with_suffix(".response.txt").write_text(text, encoding="utf-8")
            message(f"LLM 响应已返回，{len(text)} 字符", level="DEBUG")
        return text
