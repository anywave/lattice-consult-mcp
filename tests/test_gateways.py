"""Offline contract tests for explicitly selected chat gateways."""
import asyncio
import json

import httpx
import pytest

from lattice_consult_mcp.ensemble import consult_ensemble
from lattice_consult_mcp.providers import load_all


@pytest.fixture(autouse=True)
def offline_registry(monkeypatch):
    # Jan probes /models synchronously during load_all().
    monkeypatch.setattr(httpx, "get", lambda *args, **kwargs: httpx.Response(503))


@pytest.fixture
def gateways(monkeypatch):
    monkeypatch.setenv("LATTICE_CHEAPER_INFERENCE_API_KEY", " first ")
    monkeypatch.setenv("LATTICE_FREEAI_API_KEY", "second")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unused.invalid")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    providers = load_all()
    return {name: providers[name] for name in ("cheaper_inference", "freeai")}


def mock_http(monkeypatch, handler):
    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(handler), **kw),
    )


@pytest.mark.parametrize("name, url, key, model, cost", [
    ("cheaper_inference", "https://api.cheaperinference.com/v1/chat/completions",
     "first", "deepseek-v4.1-flash", 0.000123),
    ("freeai", "https://www.freeai.com/api/v1/chat/completions",
     "second", "auto/chat:free", 0.0),
])
def test_gateway_request(monkeypatch, gateways, name, url, key, model, cost):
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            "billing": {"billed_cost_usd": "0.000123"},
        })

    mock_http(monkeypatch, handler)
    result = asyncio.run(gateways[name].consult("system", "hello", max_tokens=12, timeout_s=3))
    assert result.ok and result.response == "ok"
    assert (result.provider, result.model) == (name, model)
    assert (result.tokens_in, result.tokens_out, result.cost_usd) == (5, 2, cost)
    [request] = sent
    assert str(request.url) == url
    assert request.headers["authorization"] == f"Bearer {key}"
    assert request.headers.get("x-ci-model-lock") == ("1" if name == "cheaper_inference" else None)
    assert request.extensions["timeout"]["read"] == 3
    assert json.loads(request.content) == {
        "model": model, "max_tokens": 12,
        "messages": [{"role": "system", "content": "system"}, {"role": "user", "content": "hello"}],
    }


def test_only_lattice_keys_enable_gateways(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    monkeypatch.setenv("CHEAPER_INFERENCE_API_KEY", "ambient")
    monkeypatch.setenv("FREEAI_API_KEY", "ambient")
    monkeypatch.delenv("LATTICE_CHEAPER_INFERENCE_API_KEY", raising=False)
    monkeypatch.setenv("LATTICE_FREEAI_API_KEY", "  ")
    providers = load_all()
    for name in ("freeai", "cheaper_inference"):
        assert not providers[name].config.available
        assert not asyncio.run(providers[name].consult("", "hello")).ok


def test_ensemble_requires_explicit_selection_and_cloud_permission(monkeypatch, gateways):
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    mock_http(monkeypatch, handler)
    for tier, selected in [("any", None), ("cloud_ok", None),
                           ("opt_out_only", list(gateways)), ("local_only", list(gateways))]:
        result = asyncio.run(consult_ensemble(gateways, "hello", selected=selected, privacy_tier=tier))
        assert result.providers_consulted == []
        assert len(result.providers_skipped) == 2
    assert not sent
    result = asyncio.run(consult_ensemble(gateways, "hello", selected=["freeai"]))
    assert result.providers_consulted == ["freeai"]
    assert len(sent) == 1


@pytest.mark.parametrize("status", [200, 401, 429])
def test_gateway_errors_are_isolated(monkeypatch, gateways, status):
    mock_http(monkeypatch, lambda req: httpx.Response(status, json={"error": "private"}))
    result = asyncio.run(gateways["freeai"].consult("", "hello", model="auto/coding:free"))
    assert not result.ok and result.model == "auto/coding:free"
    assert "private" not in result.error


def test_one_timeout_does_not_discard_the_other_answer(monkeypatch, gateways):
    def handler(request):
        if request.url.host == "www.freeai.com":
            raise httpx.ReadTimeout("private")
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "answer"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10},
        })

    mock_http(monkeypatch, handler)
    result = asyncio.run(consult_ensemble(
        gateways, "hello", selected=list(gateways), privacy_tier="cloud_ok",
    ))
    assert result.providers_consulted == ["cheaper_inference"]
    assert len(result.providers_failed) == 1
    assert "private" not in result.providers_failed[0]
    assert result.total_cost_usd == round((100 * 0.07425 + 10 * 0.297) / 1_000_000, 6)


@pytest.mark.parametrize("reason", ["length", "content_filter"])
def test_partial_answer_is_excluded_but_its_charge_is_counted(monkeypatch, gateways, reason):
    mock_http(monkeypatch, lambda req: httpx.Response(200, json={
        "choices": [{"message": {"content": "partial"}, "finish_reason": reason}],
        "billing": {"billed_cost_usd": "0.000200"},
    }))
    result = asyncio.run(consult_ensemble(gateways, "hello", selected=["cheaper_inference"]))
    assert not result.providers_consulted
    assert len(result.providers_failed) == 1
    assert "partial" not in result.synthesized_response
    assert result.total_cost_usd == 0.0002


@pytest.mark.parametrize("extra, expected", [({"cost": 0.012}, 0.012), ({}, 0.0), ({"cost": "NaN"}, 0.0)])
def test_override_does_not_use_default_model_rates(monkeypatch, gateways, extra, expected):
    def handler(request):
        assert json.loads(request.content)["model"] == "gpt-4.1-mini"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 10, **extra},
        })

    mock_http(monkeypatch, handler)
    result = asyncio.run(gateways["cheaper_inference"].consult("", "hello", model="gpt-4.1-mini"))
    assert result.ok and result.cost_usd == expected


def test_redirects_are_not_followed(monkeypatch, gateways):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(307, headers={"location": "https://other.invalid/"})

    mock_http(monkeypatch, handler)
    result = asyncio.run(gateways["freeai"].consult("", "hello"))
    assert not result.ok and len(requests) == 1
