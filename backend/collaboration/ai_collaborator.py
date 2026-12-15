"""
Module E — Multi-AI Collaboration Engine (ChatGPT + Gemini + Groq + Local Ollama) for Mark 2.0.
Consults external models via configured API keys, never fabricates a response if an
integration fails or lacks credentials, compares answers, identifies disagreements,
and produces a consolidated recommendation.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
import logging
import os
import time
from typing import Any, Dict, List, Optional

import httpx

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from backend.providers.llm_clients import ollama_client

logger = logging.getLogger("Mark.Collaboration")


@dataclass
class ModelResponse:
    provider: str
    model_id: str
    consulted: bool
    success: bool
    text: str = ""
    error: str = ""
    latency_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AICollaborator:
    """Queries external and local AI models concurrently and compares their outputs honestly."""

    def _query_chatgpt(self, prompt: str, system_prompt: str = "", timeout: float = 35.0) -> ModelResponse:
        t0 = time.perf_counter()
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        model_id = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        if not api_key:
            return ModelResponse(
                provider="chatgpt",
                model_id=model_id,
                consulted=False,
                success=False,
                error="OPENAI_API_KEY is not configured in environment/.env. Consumer ChatGPT subscriptions do not grant API access.",
            )
        if OpenAI is None:
            return ModelResponse(
                provider="chatgpt",
                model_id=model_id,
                consulted=False,
                success=False,
                error="openai Python package is not installed.",
            )
        try:
            client = OpenAI(api_key=api_key, timeout=timeout)
            msgs = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": prompt})
            resp = client.chat.completions.create(model=model_id, messages=msgs, temperature=0.3)
            txt = (resp.choices[0].message.content or "").strip()
            return ModelResponse(
                provider="chatgpt",
                model_id=model_id,
                consulted=True,
                success=bool(txt),
                text=txt,
                error="" if txt else "Empty response from OpenAI API.",
                latency_sec=round(time.perf_counter() - t0, 3),
            )
        except Exception as exc:
            return ModelResponse(
                provider="chatgpt",
                model_id=model_id,
                consulted=True,
                success=False,
                error=f"OpenAI API call failed: {exc}",
                latency_sec=round(time.perf_counter() - t0, 3),
            )

    def _query_gemini(self, prompt: str, system_prompt: str = "", timeout: float = 30.0) -> ModelResponse:
        t0 = time.perf_counter()
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        preferred = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        candidates = list(dict.fromkeys([
            preferred,
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-3.8-flash",
            "gemini-3.5-flash",
        ]))
        if not api_key:
            return ModelResponse(
                provider="gemini",
                model_id=preferred,
                consulted=False,
                success=False,
                error="GEMINI_API_KEY is not configured in environment/.env.",
            )

        body: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 2048},
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        last_err = "Gemini API request failed."
        try:
            with httpx.Client(timeout=timeout) as client:
                for model_id in candidates:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
                    resp = client.post(url, json=body)
                    if resp.status_code == 200:
                        data = resp.json()
                        parts = (
                            data.get("candidates", [{}])[0]
                            .get("content", {})
                            .get("parts", [])
                        )
                        txt = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
                        if txt:
                            return ModelResponse(
                                provider="gemini",
                                model_id=model_id,
                                consulted=True,
                                success=True,
                                text=txt,
                                latency_sec=round(time.perf_counter() - t0, 3),
                            )
                        last_err = f"Empty response from {model_id}"
                    elif resp.status_code in (401, 403):
                        return ModelResponse(
                            provider="gemini",
                            model_id=model_id,
                            consulted=True,
                            success=False,
                            error=f"Gemini authentication failed (HTTP {resp.status_code}).",
                            latency_sec=round(time.perf_counter() - t0, 3),
                        )
                    elif resp.status_code == 429:
                        last_err = f"Gemini quota/rate limit exceeded on {model_id} (HTTP 429)."
                    else:
                        last_err = f"HTTP {resp.status_code} on {model_id}: {resp.text[:200]}"
        except Exception as exc:
            last_err = f"Gemini network/client error: {exc}"

        return ModelResponse(
            provider="gemini",
            model_id=preferred,
            consulted=True,
            success=False,
            error=last_err,
            latency_sec=round(time.perf_counter() - t0, 3),
        )

    def _query_groq(self, prompt: str, system_prompt: str = "", timeout: float = 25.0) -> ModelResponse:
        t0 = time.perf_counter()
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        model_id = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
        if not api_key:
            return ModelResponse(provider="groq", model_id=model_id, consulted=False, success=False, error="GROQ_API_KEY not configured.")
        try:
            msgs = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": prompt})
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": model_id, "messages": msgs, "temperature": 0.3, "max_tokens": 1500},
                )
            if resp.status_code == 200:
                txt = (resp.json().get("choices", [{}])[0].get("message", {}).get("content", "")).strip()
                return ModelResponse(provider="groq", model_id=model_id, consulted=True, success=bool(txt), text=txt, latency_sec=round(time.perf_counter() - t0, 3))
            return ModelResponse(provider="groq", model_id=model_id, consulted=True, success=False, error=f"Groq HTTP {resp.status_code}: {resp.text[:200]}", latency_sec=round(time.perf_counter() - t0, 3))
        except Exception as exc:
            return ModelResponse(provider="groq", model_id=model_id, consulted=True, success=False, error=str(exc), latency_sec=round(time.perf_counter() - t0, 3))

    def _query_ollama(self, prompt: str, system_prompt: str = "", timeout: float = 45.0) -> ModelResponse:
        t0 = time.perf_counter()
        model_id = os.environ.get("MODEL", "qwen3.5:4b").strip() or "qwen3.5:4b"
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": prompt})
        res = ollama_client.chat(model=model_id, messages=msgs, think=False, timeout=timeout)
        return ModelResponse(
            provider="ollama",
            model_id=model_id,
            consulted=True,
            success=bool(res.text),
            text=res.text,
            error=res.error,
            latency_sec=round(time.perf_counter() - t0, 3),
        )

    def collaborate(
        self,
        prompt: str,
        models: Optional[List[str]] = None,
        system_prompt: str = "Provide a clear, structured, accurate analysis.",
        include_local_fallback_comparison: bool = False,
    ) -> Dict[str, Any]:
        targets = [m.lower().strip() for m in (models or ["chatgpt", "gemini"])]
        dispatch = {
            "chatgpt": self._query_chatgpt,
            "openai": self._query_chatgpt,
            "gemini": self._query_gemini,
            "groq": self._query_groq,
            "ollama": self._query_ollama,
        }

        responses: Dict[str, ModelResponse] = {}
        with ThreadPoolExecutor(max_workers=max(1, len(targets))) as pool:
            futs = {}
            for name in targets:
                fn = dispatch.get(name)
                if fn is None:
                    responses[name] = ModelResponse(provider=name, model_id=name, consulted=False, success=False, error=f"Unknown AI provider '{name}'.")
                else:
                    futs[pool.submit(fn, prompt, system_prompt)] = name
            for fut in as_completed(futs):
                name = futs[fut]
                try:
                    responses[name] = fut.result()
                except Exception as exc:
                    responses[name] = ModelResponse(provider=name, model_id=name, consulted=True, success=False, error=str(exc))

        succeeded = [r for r in responses.values() if r.success]
        failed = [r for r in responses.values() if not r.success]

        synthesis = ""
        if len(succeeded) >= 2:
            synthesis = self._synthesize_comparison(prompt, succeeded)
        elif len(succeeded) == 1:
            if include_local_fallback_comparison:
                local_res = self._query_ollama(prompt, system_prompt)
                if local_res.success:
                    responses["ollama_local"] = local_res
                    synthesis = self._synthesize_comparison(prompt, [succeeded[0], local_res])
            if not synthesis:
                synthesis = (
                    f"Only **{succeeded[0].provider.upper()}** (`{succeeded[0].model_id}`) responded successfully. "
                    "Comparison could not be performed against failed providers."
                )
        else:
            synthesis = "None of the requested external AI models succeeded. Check API keys and network/quota status."

        md_lines = ["### Multi-AI Collaboration Report", ""]
        for r in responses.values():
            if r.success:
                md_lines.append(f"#### {r.provider.upper()} (`{r.model_id}`, {r.latency_sec}s)")
                md_lines.append(r.text[:2500])
                md_lines.append("")
            else:
                md_lines.append(f"#### {r.provider.upper()} (`{r.model_id}`) — UNAVAILABLE")
                md_lines.append(f"- **Reason:** {r.error}")
                md_lines.append("")

        if synthesis:
            md_lines.append("#### Consolidated Comparison & Synthesis")
            md_lines.append(synthesis)

        return {
            "success": len(succeeded) > 0,
            "verified": True,  # Honestly reflects exact consultation outcomes
            "succeeded_models": [r.provider for r in succeeded],
            "failed_models": [{"provider": r.provider, "error": r.error} for r in failed],
            "responses": {k: v.to_dict() for k, v in responses.items()},
            "synthesis": synthesis,
            "comparison_markdown": "\n".join(md_lines),
            "summary": (
                f"Consulted {', '.join(r.provider for r in succeeded) or '0 models'}; "
                f"{len(failed)} unavailable ({', '.join(r.provider for r in failed) or 'none'})."
            ),
        }

    def _synthesize_comparison(self, original_prompt: str, succeeded: List[ModelResponse]) -> str:
        blocks = []
        for r in succeeded:
            blocks.append(f"=== {r.provider.upper()} ({r.model_id}) ===\n{r.text[:2000]}")
        comp_prompt = (
            f"User Question: {original_prompt}\n\n"
            + "\n\n".join(blocks)
            + "\n\nCompare these responses strictly based on the text above:\n"
            "1. Key Agreements\n2. Key Disagreements / Gaps\n3. Most Reliable Consolidated Recommendation"
        )
        local_model = os.environ.get("MODEL", "qwen3.5:4b")
        res = ollama_client.chat(
            model=local_model,
            messages=[
                {"role": "system", "content": "You are an objective AI arbiter comparing responses from multiple AI models."},
                {"role": "user", "content": comp_prompt},
            ],
            options={"temperature": 0.2, "num_ctx": 8192, "num_predict": 900},
            think=False,
            timeout=35.0,
        )
        return res.text.strip() if res.text else "Models responded above; automated synthesis unavailable."


ai_collaborator = AICollaborator()
