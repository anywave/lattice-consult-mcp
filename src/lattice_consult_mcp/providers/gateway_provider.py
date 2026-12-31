"""Text-only Chat Completions adapters for explicitly selected gateways."""
import math
import time

import httpx

from .base import LatticeProvider, ProviderConfig, SingleResponse, env_config


class _ChatGateway(LatticeProvider):
    base_url: str
    key_env: str

    @classmethod
    def build_config(cls) -> ProviderConfig:
        cfg = env_config(cls.name, cls.key_env, cls.default_model, base_url_default=cls.base_url)
        cfg.api_key = (cfg.api_key or "").strip() or None
        if not cfg.api_key:
            cfg.available = False
            cfg.skip_reason = f"{cls.key_env} not set"
        return cfg

    def _headers(self, key: str) -> dict:
        return {"Authorization": f"Bearer {key}"}

    def _cost(self, data: dict, result: SingleResponse) -> float:
        return 0.0

    async def consult(self, system, prompt, model=None, max_tokens=2048, timeout_s=60.0) -> SingleResponse:
        result = SingleResponse(provider=self.name, model=model or self.default_model, response="")
        if self.config.name != self.name or not self.config.available or not self.config.api_key:
            result.error = self.config.skip_reason or f"{self.name} not configured"
            return result

        start = time.monotonic()
        try:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=False) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(self.config.api_key),
                    json={"model": result.model, "messages": messages, "max_tokens": max_tokens},
                )
            response.raise_for_status()
            data = response.json()
            usage = data.get("usage") or {}
            result.tokens_in = int(usage.get("prompt_tokens") or 0)
            result.tokens_out = int(usage.get("completion_tokens") or 0)
            result.cost_usd = self._cost(data, result)
            choice = (data.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content")
            if data.get("error") or choice.get("finish_reason") not in (None, "stop"):
                result.error = "Incomplete chat completion"
            elif not isinstance(text, str) or not text.strip():
                result.error = "No text in completion"
            else:
                result.response = text
        except httpx.HTTPStatusError as exc:
            result.error = f"HTTP {exc.response.status_code}"
        except Exception as exc:
            # Do not pass upstream bodies, request headers or prompts to other callers.
            result.error = f"{self.name}: {type(exc).__name__}"
        result.latency_ms = int((time.monotonic() - start) * 1000)
        return result


class CheaperInferenceProvider(_ChatGateway):
    name = "cheaper_inference"
    base_url = "https://api.cheaperinference.com/v1"
    key_env = "LATTICE_CHEAPER_INFERENCE_API_KEY"
    default_model = "deepseek-v4.1-flash"

    @classmethod
    def build_config(cls) -> ProviderConfig:
        cfg = super().build_config()
        # Default model estimates from the public catalog (2026-12-31).
        cfg.cost_in_per_mtok = 0.07425
        cfg.cost_out_per_mtok = 0.297
        return cfg

    def _headers(self, key: str) -> dict:
        return {**super()._headers(key), "x-ci-model-lock": "1"}

    def _cost(self, data: dict, result: SingleResponse) -> float:
        billing = data.get("billing") or {}
        usage = data.get("usage") or {}
        for amount in (billing.get("billed_cost_usd"), usage.get("cost")):
            try:
                cost = float(amount)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(cost) and cost >= 0:
                return cost
        if result.model == self.default_model:
            return self.estimate_cost(result.tokens_in, result.tokens_out)
        # No rate for an arbitrary model override. Leave unknown charges out of the total.
        return 0.0


class FreeAIProvider(_ChatGateway):
    name = "freeai"
    base_url = "https://www.freeai.com/api/v1"
    key_env = "LATTICE_FREEAI_API_KEY"
    default_model = "auto/chat:free"
