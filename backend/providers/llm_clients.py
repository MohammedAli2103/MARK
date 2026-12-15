"""
Unified Provider Clients for Mark:
- OllamaClient: Local Orchestrator (Qwen 2.5 7B) and Local Executor (Qwen 3.5 4B)
- GeminiFlashClient: Free-tier Gemini Flash with strict fail-safe local fallback
- VerifierClient: Existing free-tier Groq (and optional free-only Grok) verifier with local fallback
"""

from dataclasses import dataclass, field
import json
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional
from urllib.request import Request, urlopen

import httpx

from backend.model_router.lifecycle import ModelLifecycleError, model_lifecycle_manager
from backend.performance.profiler import inference_gate
from backend.providers.cost_guard import cost_guard

logger = logging.getLogger("Mark.Providers")


def _load_env_once() -> None:
    try:
        from backend.msie.config import _load_env_file
        _load_env_file()
    except Exception:
        pass


_load_env_once()


@dataclass
class LLMCallResult:
    text: str
    model_used: str
    provider: str
    requested_model: str
    used_fallback: bool = False
    fallback_reason: str = ""
    reduced_capabilities: bool = False
    latency_sec: float = 0.0
    ttft_sec: float = 0.0
    prompt_eval_sec: float = 0.0
    eval_sec: float = 0.0
    tokens_per_second: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_estimated: bool = False
    cost_tier: str = "free_local"
    quota_error: bool = False
    error: str = ""
    cancelled: bool = False

    def to_meta(self) -> Dict[str, Any]:
        return {
            "model_used": self.model_used,
            "provider": self.provider,
            "requested_model": self.requested_model,
            "used_fallback": self.used_fallback,
            "fallback_reason": self.fallback_reason,
            "reduced_capabilities": self.reduced_capabilities,
            "latency_sec": round(self.latency_sec, 4),
            "ttft_sec": round(self.ttft_sec, 4),
            "prompt_eval_sec": round(self.prompt_eval_sec, 4),
            "eval_sec": round(self.eval_sec, 4),
            "tokens_per_second": round(self.tokens_per_second, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "tokens_estimated": self.tokens_estimated,
            "cost_tier": self.cost_tier,
            "quota_error": self.quota_error,
            "cancelled": self.cancelled,
        }


class OllamaClient:
    """Local Ollama client with GPU serialization and model availability detection."""

    def __init__(self, base_url: Optional[str] = None):
        raw_url = base_url or os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
        self.chat_url = raw_url
        self.base_url = raw_url.split("/api/")[0].rstrip("/")
        self._installed_models_cache: Optional[List[str]] = None
        self._cache_time: float = 0.0

    def list_installed_models(self, force_refresh: bool = False) -> List[str]:
        now = time.monotonic()
        if not force_refresh and self._installed_models_cache is not None and (now - self._cache_time) < 60.0:
            return self._installed_models_cache
        try:
            req = Request(f"{self.base_url}/api/tags", headers={"User-Agent": "Mark-Client/1.0"})
            with urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                names = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
                self._installed_models_cache = names
                self._cache_time = now
                return names
        except Exception:
            return self._installed_models_cache or []

    def resolve_model(self, preferred: str, fallbacks: Optional[List[str]] = None) -> str:
        installed = self.list_installed_models()
        if not installed:
            return preferred
        if preferred in installed:
            return preferred
        # Prefix match e.g. qwen2.5:7b -> qwen2.5-coder:7b
        for fb in (fallbacks or []):
            if fb in installed:
                return fb
        return installed[0]

    def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        options: Optional[Dict[str, Any]] = None,
        think: bool = False,
        keep_alive: str = "5m",
        stream_callback: Optional[Callable[[str], None]] = None,
        timeout: float = 120.0,
        json_format: bool = False,
        unload_after: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> LLMCallResult:
        t0 = time.perf_counter()
        t_first: Optional[float] = None
        eff_opts = dict(options or {"temperature": 0.2, "num_ctx": 8192, "num_predict": 1024})
        num_ctx = int(eff_opts.get("num_ctx", 8192))
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": callable(stream_callback),
            "think": think,
            "keep_alive": "0" if unload_after else keep_alive,
            "options": eff_opts,
        }
        if json_format:
            payload["format"] = "json"

        req = Request(
            self.chat_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        prompt_tok = 0
        eval_tok = 0
        prompt_eval_sec = 0.0
        eval_sec = 0.0
        text = ""
        cancelled = False

        def _run_http() -> None:
            nonlocal prompt_tok, eval_tok, prompt_eval_sec, eval_sec, text, t_first, cancelled
            with inference_gate.guard(timeout=max(timeout, 120.0)):
                if callable(stream_callback):
                    chunks: List[str] = []
                    with urlopen(req, timeout=timeout) as resp:
                        for raw_line in resp:
                            if cancel_event is not None and cancel_event.is_set():
                                cancelled = True
                                try:
                                    resp.close()
                                except Exception:
                                    pass
                                break
                            if not raw_line:
                                continue
                            chunk = json.loads(raw_line.decode("utf-8"))
                            piece = chunk.get("message", {}).get("content", "")
                            if piece:
                                if t_first is None:
                                    t_first = time.perf_counter()
                                chunks.append(piece)
                                stream_callback(piece)
                            if chunk.get("done"):
                                prompt_tok = int(chunk.get("prompt_eval_count", 0))
                                eval_tok = int(chunk.get("eval_count", 0))
                                prompt_eval_sec = float(chunk.get("prompt_eval_duration", 0)) / 1e9
                                eval_sec = float(chunk.get("eval_duration", 0)) / 1e9
                    text = "".join(chunks).strip()
                else:
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        return
                    with urlopen(req, timeout=timeout) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    t_first = time.perf_counter()
                    text = data.get("message", {}).get("content", "").strip()
                    prompt_tok = int(data.get("prompt_eval_count", 0))
                    eval_tok = int(data.get("eval_count", 0))
                    prompt_eval_sec = float(data.get("prompt_eval_duration", 0)) / 1e9
                    eval_sec = float(data.get("eval_duration", 0)) / 1e9

        try:
            if model_lifecycle_manager.thread_holds_model(model):
                _run_http()
            else:
                with model_lifecycle_manager.use_model(
                    model_name=model,
                    purpose="ollama_chat",
                    num_ctx=num_ctx,
                    keep_alive=keep_alive,
                    unload_after=unload_after,
                    lock_timeout=max(timeout, 120.0),
                    cancel_event=cancel_event,
                ):
                    _run_http()

            elapsed = time.perf_counter() - t0
            ttft = (t_first - t0) if t_first is not None else elapsed
            tps = (eval_tok / eval_sec) if (eval_tok > 0 and eval_sec > 0) else 0.0
            cost_guard.record_usage("ollama", prompt_tok + eval_tok)
            if cancelled:
                return LLMCallResult(
                    text=text,
                    model_used=f"ollama:{model}",
                    provider="ollama",
                    requested_model=model,
                    latency_sec=elapsed,
                    ttft_sec=ttft,
                    prompt_eval_sec=prompt_eval_sec,
                    eval_sec=eval_sec,
                    tokens_per_second=tps,
                    prompt_tokens=prompt_tok,
                    completion_tokens=eval_tok,
                    cost_tier="free_local",
                    error="Cancelled by user",
                    cancelled=True,
                )
            return LLMCallResult(
                text=text,
                model_used=f"ollama:{model}",
                provider="ollama",
                requested_model=model,
                latency_sec=elapsed,
                ttft_sec=ttft,
                prompt_eval_sec=prompt_eval_sec,
                eval_sec=eval_sec,
                tokens_per_second=tps,
                prompt_tokens=prompt_tok,
                completion_tokens=eval_tok,
                tokens_estimated=(prompt_tok == 0 and eval_tok == 0),
                cost_tier="free_local",
            )
        except ModelLifecycleError as mle:
            elapsed = time.perf_counter() - t0
            return LLMCallResult(
                text="",
                model_used=f"ollama:{model}",
                provider="ollama",
                requested_model=model,
                latency_sec=elapsed,
                ttft_sec=elapsed,
                cost_tier="free_local",
                error=str(mle),
                cancelled=(mle.category == "CANCELLED"),
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            return LLMCallResult(
                text="",
                model_used=f"ollama:{model}",
                provider="ollama",
                requested_model=model,
                latency_sec=elapsed,
                ttft_sec=elapsed,
                cost_tier="free_local",
                error=str(exc),
            )


class GeminiFlashClient:
    """
    Gemini Flash client restricted strictly to free-tier access.
    Never uses paid tiers. On missing key or quota exhaustion, transparently
    falls back to local Ollama and marks reduced_capabilities=True.
    """

    def __init__(self, ollama: Optional[OllamaClient] = None):
        self.ollama = ollama or ollama_client
        raw_model = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"
        if raw_model.startswith(("gemini-2.5-", "gemini-2.0-", "gemini-1.5-")):
            logger.warning("Deprecated Gemini model %s configured; substituting gemini-3.8-flash.", raw_model)
            raw_model = "gemini-3.8-flash"
        self.model = raw_model
        self.fallback_local_model = os.environ.get("GEMINI_FALLBACK_LOCAL_MODEL", "qwen3.5:4b").strip()
        self.free_flash_candidates: List[str] = list(dict.fromkeys([
            self.model,
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
        ]))

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
        json_mode: bool = False,
        timeout: float = 20.0,
    ) -> LLMCallResult:
        t0 = time.perf_counter()
        est_tok = max(100, (len(prompt) + len(system_prompt)) // 4)
        allowed, reason = cost_guard.can_use("gemini", estimated_tokens=est_tok)

        if not allowed:
            return self._local_fallback(
                prompt=prompt,
                system_prompt=system_prompt,
                reason=f"Gemini free-tier unavailable: {reason}",
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                json_mode=json_mode,
                quota_error=("limit" in reason.lower() or "cap" in reason.lower() or "circuit" in reason.lower()),
            )

        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        gen_cfg: Dict[str, Any] = {
            "temperature": temperature,
            # Gemini 3.x Flash models count thinking tokens inside maxOutputTokens; ensure headroom.
            "maxOutputTokens": max(max_output_tokens, 1024),
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        body: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        last_err_reason = "Gemini unavailable"
        try:
            with httpx.Client(timeout=timeout) as client:
                for candidate_model in self.free_flash_candidates:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{candidate_model}:generateContent?key={api_key}"
                    resp = client.post(url, json=body)

                    if resp.status_code in (401, 403, 429):
                        cost_guard.record_quota_error("gemini", resp.status_code, resp.text)
                        return self._local_fallback(
                            prompt=prompt,
                            system_prompt=system_prompt,
                            reason=f"Gemini free-tier HTTP {resp.status_code}",
                            temperature=temperature,
                            max_output_tokens=max_output_tokens,
                            json_mode=json_mode,
                            quota_error=True,
                        )

                    if resp.status_code in (404, 503):
                        last_err_reason = f"Gemini HTTP {resp.status_code} on {candidate_model}"
                        continue

                    if resp.status_code != 200:
                        last_err_reason = f"Gemini HTTP {resp.status_code} on {candidate_model}"
                        break

                    data = resp.json()
                    candidates = data.get("candidates", [])
                    parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
                    text = "".join(p.get("text", "") for p in parts if isinstance(p.get("text"), str)).strip()
                    if not text:
                        last_err_reason = f"Gemini empty content on {candidate_model}"
                        continue

                    usage = data.get("usageMetadata", {})
                    p_tok = int(usage.get("promptTokenCount", est_tok))
                    c_tok = int(usage.get("candidatesTokenCount", max(1, len(text) // 4)))
                    cost_guard.record_usage("gemini", p_tok + c_tok)
                    elapsed = time.perf_counter() - t0
                    return LLMCallResult(
                        text=text,
                        model_used=f"gemini:{candidate_model}",
                        provider="gemini_free_tier",
                        requested_model=self.model,
                        latency_sec=elapsed,
                        ttft_sec=elapsed,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        tokens_estimated=("promptTokenCount" not in usage),
                        cost_tier="free_tier_api",
                    )

            return self._local_fallback(
                prompt=prompt,
                system_prompt=system_prompt,
                reason=last_err_reason,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                json_mode=json_mode,
            )
        except Exception as exc:
            return self._local_fallback(
                prompt=prompt,
                system_prompt=system_prompt,
                reason=f"Gemini connection error: {exc}",
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                json_mode=json_mode,
            )

    def _local_fallback(
        self,
        prompt: str,
        system_prompt: str,
        reason: str,
        temperature: float,
        max_output_tokens: int,
        json_mode: bool,
        quota_error: bool = False,
    ) -> LLMCallResult:
        local_model = self.ollama.resolve_model(self.fallback_local_model, ["qwen3.5:4b", "qwen2.5-coder:7b"])
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": prompt})

        res = self.ollama.chat(
            model=local_model,
            messages=msgs,
            options={
                "temperature": temperature,
                "num_ctx": 16384,
                "num_predict": min(max_output_tokens, 4096),
            },
            think=False,
            json_format=json_mode,
            timeout=90.0,
        )
        res.requested_model = f"gemini:{self.model}"
        res.used_fallback = True
        res.fallback_reason = reason
        res.reduced_capabilities = True
        res.quota_error = quota_error
        res.model_used = f"ollama:{local_model} (local_fallback)"
        return res


class VerifierClient:
    """
    Verification LLM client preferring existing free-tier Groq integration
    (or optional verified free-only xAI Grok), with safe local Ollama fallback.
    """

    def __init__(self, ollama: Optional[OllamaClient] = None):
        self.ollama = ollama or ollama_client
        self.groq_model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b").strip()
        self.xai_model = os.environ.get("XAI_MODEL", "grok-3-mini").strip()
        self.fallback_local_model = os.environ.get("VERIFIER_FALLBACK_LOCAL_MODEL", "qwen3.5:4b").strip()

    def verify(
        self,
        prompt: str,
        system_prompt: str = "",
        json_mode: bool = True,
        max_tokens: int = 1200,
    ) -> LLMCallResult:
        t0 = time.perf_counter()
        est_tok = max(150, (len(prompt) + len(system_prompt)) // 4)

        # 1. Existing Groq free-tier integration
        allowed_groq, groq_reason = cost_guard.can_use("groq", estimated_tokens=est_tok)
        if allowed_groq:
            try:
                from groq import Groq
                from backend.msie.config import msie_config
                from backend.msie.usage_manager import usage_manager
                from backend.msie.security import SecretRedactor

                can_msie, msie_reason = usage_manager.can_make_request(estimated_tokens=est_tok, is_optional=False)
                if can_msie and msie_config.GROQ_API_KEY:
                    clean_p, _ = SecretRedactor.redact(prompt)
                    clean_s, _ = SecretRedactor.redact(system_prompt)
                    client = Groq(api_key=msie_config.GROQ_API_KEY, timeout=15.0)
                    kwargs: Dict[str, Any] = {
                        "model": self.groq_model,
                        "messages": [
                            {"role": "system", "content": clean_s or "You are a rigorous verifier."},
                            {"role": "user", "content": clean_p},
                        ],
                        "temperature": 0.1,
                        "max_tokens": max_tokens,
                    }
                    if json_mode:
                        kwargs["response_format"] = {"type": "json_object"}
                    comp = client.chat.completions.create(**kwargs)
                    p_tok = int(getattr(getattr(comp, "usage", None), "prompt_tokens", est_tok))
                    c_tok = int(getattr(getattr(comp, "usage", None), "completion_tokens", 200))
                    usage_manager.record_success(p_tok, c_tok)
                    cost_guard.record_usage("groq", p_tok + c_tok)
                    text = (comp.choices[0].message.content or "").strip()
                    elapsed = time.perf_counter() - t0
                    return LLMCallResult(
                        text=text,
                        model_used=f"groq:{self.groq_model}",
                        provider="groq_free_tier",
                        requested_model=self.groq_model,
                        latency_sec=elapsed,
                        ttft_sec=elapsed,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        cost_tier="free_tier_api",
                    )
                else:
                    groq_reason = msie_reason
            except Exception as exc:
                err_str = str(exc)
                status = 429 if "429" in err_str or "rate" in err_str.lower() else None
                cost_guard.record_quota_error("groq", status, err_str)
                groq_reason = err_str

        # 2. Optional xAI Grok only if explicitly free-tier verified
        allowed_xai, _ = cost_guard.can_use("xai", estimated_tokens=est_tok)
        if allowed_xai:
            xai_key = os.environ.get("XAI_API_KEY", "").strip()
            try:
                with httpx.Client(timeout=15.0) as client:
                    resp = client.post(
                        "https://api.x.ai/v1/chat/completions",
                        headers={"Authorization": f"Bearer {xai_key}"},
                        json={
                            "model": self.xai_model,
                            "messages": [
                                {"role": "system", "content": system_prompt or "You are a rigorous verifier."},
                                {"role": "user", "content": prompt},
                            ],
                            "temperature": 0.1,
                            "max_tokens": max_tokens,
                        },
                    )
                if resp.status_code == 200:
                    data = resp.json()
                    text = data["choices"][0]["message"]["content"].strip()
                    usage = data.get("usage", {})
                    p_tok = int(usage.get("prompt_tokens", est_tok))
                    c_tok = int(usage.get("completion_tokens", 200))
                    cost_guard.record_usage("xai", p_tok + c_tok)
                    elapsed = time.perf_counter() - t0
                    return LLMCallResult(
                        text=text,
                        model_used=f"xai:{self.xai_model}",
                        provider="xai_free_tier",
                        requested_model=self.xai_model,
                        latency_sec=elapsed,
                        ttft_sec=elapsed,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        cost_tier="free_tier_api",
                    )
                else:
                    cost_guard.record_quota_error("xai", resp.status_code, resp.text)
            except Exception as exc:
                cost_guard.record_quota_error("xai", None, str(exc))

        # 3. Fail-safe local fallback
        local_model = self.ollama.resolve_model(self.fallback_local_model, ["qwen3.5:4b", "qwen2.5-coder:7b"])
        res = self.ollama.chat(
            model=local_model,
            messages=[
                {"role": "system", "content": system_prompt or "You are a rigorous verifier."},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.1, "num_ctx": 8192, "num_predict": max_tokens},
            think=False,
            json_format=json_mode,
            timeout=60.0,
        )
        res.requested_model = f"groq:{self.groq_model}"
        res.used_fallback = True
        res.fallback_reason = f"External verifier unavailable ({groq_reason})"
        res.reduced_capabilities = True
        res.model_used = f"ollama:{local_model} (local_fallback)"
        return res


ollama_client = OllamaClient()
gemini_client = GeminiFlashClient(ollama_client)
verifier_client = VerifierClient(ollama_client)
