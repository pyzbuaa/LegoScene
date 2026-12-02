import json
from types import SimpleNamespace

import pytest

from legoscene import llm


@pytest.mark.parametrize("bypass", [False, True])
def test_unused_malformed_socks_proxy_does_not_break_https_proxy(tmp_path, monkeypatch, bypass):
    path = tmp_path / "llm.json"
    path.write_text(json.dumps({"base_url": "https://example.com/v1", "model": "test", "api_key": "test"}))
    for name in ("ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "socks://127.0.0.1:7897")
    for name in ("HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:7897")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "example.com" if bypass else "")
    wrapper = llm.OpenAIWrapper(path)
    client = wrapper.client
    if bypass:
        import httpx
        assert client._client._transport_for_url(httpx.URL("https://example.com/v1")) is client._client._transport
    client.close()


@pytest.mark.parametrize("config", [
    [], {}, {"base_url": "https://example.com/v1", "model": "model"},
    {"base_url": "https://example.com/v1", "model": "", "api_key": "test"},
    {"base_url": "invalid", "model": "model", "api_key": "test"},
    {"base_url": "https://example.com/v1", "model": 123, "api_key": "test"},
])
def test_invalid_llm_config(tmp_path, config):
    path = tmp_path / "llm.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        llm.OpenAIWrapper(path)


@pytest.mark.parametrize("model,token_parameter", [
    ("test-model", "max_tokens"), ("gpt-5-test", "max_completion_tokens"),
])
def test_llm_request_uses_file_config_and_non_null_defaults(tmp_path, monkeypatch, model, token_parameter):
    path = tmp_path / "llm.json"
    path.write_text(json.dumps({
        "base_url": "https://example.com/v1", "model": model, "api_key": "test-key",
    }))
    monkeypatch.setattr(llm, "PROJECT_ROOT", tmp_path)
    calls = []
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))])
    def create(**kwargs):
        calls.append(kwargs)
        return response
    client = llm.OpenAIWrapper("llm.json")
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert client.chat([{"role": "user", "content": "hello"}], max_tokens=None, temperature=None) == "{}"
    assert calls[0]["model"] == model
    assert calls[0][token_parameter] == 20000
    assert client._client_kwargs["base_url"] == "https://example.com/v1"
    assert client._client_kwargs["api_key"] == "test-key"
    if token_parameter == "max_completion_tokens":
        assert "temperature" not in calls[0]
        assert "max_tokens" not in calls[0]
    else:
        assert calls[0]["temperature"] == 0.3


def test_llm_token_budget_from_config(tmp_path):
    path = tmp_path / "llm.json"
    path.write_text(json.dumps({
        "base_url": "https://example.com/v1", "model": "test-model", "api_key": "test-key",
        "max_tokens": 16384,
    }))
    calls = []
    def create(**kwargs):
        assert kwargs["max_tokens"] <= 16384, "service rejects max_tokens above 16384"
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))])
    client = llm.OpenAIWrapper(path)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert client.chat([{"role": "user", "content": "hello"}]) == "{}"
    assert calls[0]["max_tokens"] == 16384
    assert client.chat([{"role": "user", "content": "repair"}], max_tokens=1200) == "{}"
    assert calls[1]["max_tokens"] == 1200
    assert client.chat([{"role": "user", "content": "topology"}], max_tokens=20000) == "{}"
    assert calls[2]["max_tokens"] == 16384


@pytest.mark.parametrize("budget", [0, -1, "16384", True])
def test_invalid_token_budget(tmp_path, budget):
    path = tmp_path / "llm.json"
    path.write_text(json.dumps({
        "base_url": "https://example.com/v1", "model": "test-model", "api_key": "test-key",
        "max_tokens": budget,
    }))
    with pytest.raises(ValueError, match="max_tokens"):
        llm.OpenAIWrapper(path)


def test_llm_thinking_option(tmp_path):
    path = tmp_path / "llm.json"
    config = {"base_url": "https://example.com/v1", "model": "kimi-k2.6", "api_key": "test",
              "thinking": "disabled"}
    path.write_text(json.dumps(config))
    client = llm.OpenAIWrapper(path)
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))])
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert client.chat([{"role": "user", "content": "hello"}]) == "{}"
    assert calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}
    config["thinking"] = "invalid"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="thinking"):
        llm.OpenAIWrapper(path)


@pytest.mark.parametrize("json_mode", [False, True])
def test_llm_json_object_mode(tmp_path, json_mode):
    path = tmp_path / "llm.json"
    path.write_text(json.dumps({"base_url": "https://example.com/v1", "model": "test", "api_key": "test"}))
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))])
    client = llm.OpenAIWrapper(path)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert json.loads(client.chat([{"role": "user", "content": "Return JSON."}], json_mode=json_mode)) == {"ok": True}
    assert calls[0].get("response_format") == ({"type": "json_object"} if json_mode else None)
