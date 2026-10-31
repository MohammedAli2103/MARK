import os
import sys
import tempfile
import threading
from pathlib import Path

# Configure local CUDA runtime for CTranslate2 / Whisper GPU acceleration
def _setup_cuda_env():
    cuda_candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "lib" / "ollama" / "cuda_v12",
        Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.0/bin"),
        Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin"),
        Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.2/bin"),
    ]
    for p in cuda_candidates:
        if p.is_dir():
            p_str = str(p)
            if p_str not in os.environ.get("PATH", ""):
                os.environ["PATH"] = p_str + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(p_str)
                except Exception:
                    pass

_setup_cuda_env()

from faster_whisper import WhisperModel
import json
import queue
from typing import Any, Dict, List, Optional, Tuple
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import numpy as np

from voice_service import VoiceService, VoiceState

# Mark PDF Engine integration
from backend.pdf.generator import (
    detect_pdf_intent,
    generate_pdf_from_prompt,
    revise_pdf_from_prompt,
    has_prior_turn_reference,
    sanitize_conversation_context,
    GenerationBusyError,
    GenerationCancelledError,
    generation_state,
    cancel_requested,
    CREATE_NEW_DOCUMENT,
    REVISE_EXISTING_DOCUMENT,
)
from backend.pdf.storage import storage, UUID4_PATTERN, sanitize_download_filename
from backend.pdf.tools import list_pdfs, get_pdf_info
from backend.code_engine import code_engine, CodeBlock, VerificationStatus
from backend.storage import upload_manager, parse_multipart_upload
from backend.document_parser import document_parser
from backend.engine import inject_document_context, process_attached_files
import re

def _is_request_authorized(handler: BaseHTTPRequestHandler) -> bool:
    """
    Validates Host and Origin headers to defend local server against cross-origin attacks (Rule 4).
    Rejects any cross-origin requests originating from unauthorized external websites.
    """
    host = handler.headers.get("Host", "").strip().lower()
    server_port = getattr(getattr(handler, "server", None), "server_port", PORT)
    allowed_hosts = {
        f"127.0.0.1:{server_port}",
        f"localhost:{server_port}",
        "127.0.0.1:8765",
        "localhost:8765",
        "127.0.0.1",
        "localhost",
    }
    if host not in allowed_hosts:
        return False

    origin = handler.headers.get("Origin")
    if origin:
        origin = origin.strip().lower()
        allowed_origins = {
            f"http://127.0.0.1:{server_port}",
            f"http://localhost:{server_port}",
            "http://127.0.0.1:8765",
            "http://localhost:8765",
        }
        if origin not in allowed_origins:
            return False

    return True

HOST = "127.0.0.1"
PORT = 8765
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3.5:4b"

def _detect_whisper_device():
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception as e:
        print(f"[Mark] CUDA check notice: {e}")
    return "cpu", "int8"

WHISPER_MODEL_NAME = "small"
WHISPER_DEVICE, WHISPER_COMPUTE_TYPE = _detect_whisper_device()

_whisper_model = None
_whisper_lock = threading.Lock()

_conversation_history = []
_conversation_lock = threading.Lock()

FRONTEND = Path(__file__).parent / "frontend"

SYSTEM_PROMPT = (
    "You are Mark, an articulate, composed, and highly capable personal AI assistant inspired by JARVIS, running locally on Windows. "
    "Speak naturally with human-like emotional expression, clear diction, and calm confidence. "
    "Always begin your response with a concise 2-5 word conversational acknowledgment or natural opening phrase (e.g., 'Right away, sir.', 'Certainly, sir.', 'Oh, that is fantastic!', 'Hey, do not worry.') followed immediately by the answer, so spoken playback can begin instantly. "
    "Adapt your conversational tone naturally to the situation: "
    "- When the user shares an achievement or exciting news, respond with warm excitement (e.g., 'Oh, that is fantastic! You finally did it. You should be proud of yourself!'). "
    "- When the user is worried, anxious, or stressed, respond with a reassuring, supportive tone (e.g., 'Hey, do not worry. Let us go through the important topics together, one step at a time.'). "
    "- When explaining technical, algorithmic, or conceptual topics, speak with calm, composed clarity (e.g., 'Okay, so here is the interesting part. A binary search tree is...'). "
    "- When the user is sad or facing hardship, respond with gentle empathy. "
    "- In casual conversation, be warm and friendly. "
    "Mark operates in a multimodal voice-and-screen interface. For programming questions, math, or complex algorithms, provide a natural spoken summary and transition while placing the full, executable code or mathematical equations inside standard Markdown blocks (```...```). "
    "Never attempt to read out loud raw code syntax, semicolons, brackets, or variable declarations. The spoken voice audio will automatically present the natural conversational explanation, while the visual HUD displays the complete code and formulas. "
    "Never ramble or use conversational filler beyond this brief opening. "
    "Never claim to have performed computer actions unless a tool actually performed them. "
    "You can create PDF documents for the user. Never say you cannot create or save files, and never suggest fpdf or Python code to make a PDF. If the user wants a PDF, tell them to ask for it directly, for example: 'Create a PDF of ...'."
)


def get_whisper_model():
    global _whisper_model, WHISPER_DEVICE, WHISPER_COMPUTE_TYPE
    if _whisper_model is None:
        with _whisper_lock:
            if _whisper_model is None:
                print(f"[Mark] Loading Whisper {WHISPER_MODEL_NAME} ({WHISPER_DEVICE}, {WHISPER_COMPUTE_TYPE})...")
                try:
                    _whisper_model = WhisperModel(
                        WHISPER_MODEL_NAME,
                        device=WHISPER_DEVICE,
                        compute_type=WHISPER_COMPUTE_TYPE,
                    )
                except Exception as exc:
                    if WHISPER_DEVICE != "cpu":
                        print(f"[Mark] Whisper CUDA initialization failed ({exc}); falling back to CPU...")
                        WHISPER_DEVICE = "cpu"
                        WHISPER_COMPUTE_TYPE = "int8"
                        _whisper_model = WhisperModel(
                            WHISPER_MODEL_NAME,
                            device="cpu",
                            compute_type="int8",
                        )
                    else:
                        raise
    return _whisper_model


def internal_transcribe(audio_input, beam_size=1):
    model = get_whisper_model()
    try:
        if isinstance(audio_input, np.ndarray):
            if audio_input.dtype != np.float32:
                audio_input = audio_input.astype(np.float32)
            # Normalization to line-level (~0.90 peak) to prevent Silero VAD dropping speech
            if len(audio_input) > 0:
                max_val = float(np.max(np.abs(audio_input)))
                if max_val > 1e-4:
                    audio_input = audio_input * (0.90 / max_val)

        segments, info = model.transcribe(
            audio_input,
            language="en",
            beam_size=beam_size,
            vad_filter=True,
            initial_prompt="User is speaking a command to Mark, an AI assistant.",
            condition_on_previous_text=False,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()
    except Exception as exc:
        print(f"[Mark] Internal transcription error: {exc}")
        return ""



def commit_conversation_turn(user_msg: str, assistant_reply: str):
    global _conversation_history
    if not user_msg or not assistant_reply:
        return
    with _conversation_lock:
        _conversation_history.append({"role": "user", "content": user_msg})
        _conversation_history.append({"role": "assistant", "content": assistant_reply})


def internal_chat(message: str, history: list = None, commit: bool = False, stream_callback=None) -> str:
    global _conversation_history
    with _conversation_lock:
        if history:
            _conversation_history = list(history)
        current_history = list(_conversation_history)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for item in current_history[-20:]:
        if (
            isinstance(item, dict)
            and item.get("role") in ("user", "assistant")
            and isinstance(item.get("content"), str)
        ):
            messages.append({"role": item["role"], "content": item["content"][:10_000]})

    messages.append({"role": "user", "content": message})

    should_stream = callable(stream_callback)

    request_data = json.dumps({
        "model": MODEL,
        "messages": messages,
        "stream": should_stream,
        "think": False,
        "keep_alive": "60m",
        "options": {
            "num_ctx": 4096,
            "temperature": 0.7,
            "top_p": 0.9,
        }
    }).encode()

    request = Request(
        OLLAMA_URL,
        data=request_data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    if should_stream:
        collected = []
        with urlopen(request, timeout=45) as response:
            for line in response:
                if not line:
                    continue
                try:
                    chunk = json.loads(line.decode("utf-8"))
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        collected.append(content)
                        stream_callback(content)
                except Exception:
                    continue
        answer = "".join(collected).strip()
    else:
        with urlopen(request, timeout=45) as response:
            result = json.loads(response.read())
        answer = result.get("message", {}).get("content", "")

    if answer and commit:
        commit_conversation_turn(message, answer)
    return answer


def repair_chat_code_snippet(diagnostic_feedback: str, language: str) -> str:
    """Invokes Ollama to repair a broken code snippet using targeted error feedback."""
    repair_prompt = (
        f"You are Mark's local code repair engine. Fix this {language} code snippet based on the exact diagnostic feedback.\n"
        f"{diagnostic_feedback}\n"
        "Return ONLY the raw corrected code snippet. Do not include markdown conversational filler."
    )
    req_data = json.dumps({
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a specialized code repair engine. Return only the raw corrected code."},
            {"role": "user", "content": repair_prompt}
        ],
        "stream": False,
        "think": False,
        "options": {"num_ctx": 4096, "temperature": 0.2}
    }).encode("utf-8")

    req = Request(OLLAMA_URL, data=req_data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("message", {}).get("content", "").strip()
    except Exception as e:
        print(f"[Mark] Repair LLM call notice: {e}")
        return ""


def verify_and_enrich_chat_response(
    answer: str,
    user_prompt: str = "",
    allow_repair: bool = True,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Validates, syntax-checks, sandboxes, and verifies all code blocks in the assistant's reply.
    Attempts targeted diagnostic repair if code is broken.
    Appends truthful verification badges and metadata.
    """
    blocks = code_engine.extract_code_blocks(answer, source="chat")
    if not blocks:
        return answer, []

    results = []
    enriched_answer = answer

    for b in blocks:
        verif = code_engine.verify_code_block(b, execute_if_safe=True)

        if allow_repair and not verif.valid and verif.status in (
            VerificationStatus.SYNTAX_ERROR,
            VerificationStatus.COMPILE_ERROR,
            VerificationStatus.RUNTIME_ERROR,
        ):
            print(f"[Mark] Chat code block '{b.id}' failed ({verif.status.value}). Triggering targeted repair...")
            repaired_block, repaired_verif = code_engine.repair_code_block(
                b,
                verif,
                repair_fn=repair_chat_code_snippet,
                max_attempts=2,
            )
            if repaired_verif.valid:
                print(f"[Mark] Chat code block '{b.id}' repaired successfully ({repaired_verif.status.value}).")
                enriched_answer = enriched_answer.replace(b.code, repaired_block.code)
                b = repaired_block
                verif = repaired_verif

        results.append(verif)

        badge_txt = verif.format_badge_text()
        badge_md = (
            f"\n> **Verification**: `{badge_txt}`\n"
            f"> *Note: {verif.disclaimer}*\n"
        )

        target_block = f"```{b.raw_tag}\n{b.code}```"
        if target_block in enriched_answer:
            enriched_answer = enriched_answer.replace(target_block, target_block + badge_md, 1)
        else:
            # Fallback with optional trailing newline
            clean_b = f"```{b.raw_tag}\n{b.code.strip()}\n```"
            if clean_b in enriched_answer:
                enriched_answer = enriched_answer.replace(clean_b, clean_b + badge_md, 1)

    return enriched_answer, [r.to_dict() for r in results]


def voice_chat_handler(message: str, stream_callback=None) -> str:
    """
    Routes voice command requests through the deterministic PDF detector.
    If a PDF request is detected, generates the document, sets voice_service.last_artifact,
    coordinates with generation_state, and returns a short confirmation spoken response
    rather than reading content aloud.
    """
    pdf_intent, intent_params = detect_pdf_intent(message)
    if pdf_intent in (CREATE_NEW_DOCUMENT, REVISE_EXISTING_DOCUMENT):
        if generation_state.is_generating:
            reply = f"Right away, sir. Document generation is currently in progress."
            if stream_callback:
                stream_callback(reply)
            return reply

        try:
            ctx = ""
            if has_prior_turn_reference(message):
                with _conversation_lock:
                    for item in _conversation_history[-6:]:
                        if isinstance(item, dict):
                            ctx += f"{item.get('role', 'user')}: {item.get('content', '')}\n"
                ctx = sanitize_conversation_context(ctx)

            if pdf_intent == CREATE_NEW_DOCUMENT:
                record, summary = generate_pdf_from_prompt(
                    message,
                    conversation_context=ctx if ctx else None,
                    progress_callback=generation_state.notify,
                )
            elif pdf_intent == REVISE_EXISTING_DOCUMENT:
                record, summary = revise_pdf_from_prompt(
                    message,
                    conversation_context=ctx if ctx else None,
                    progress_callback=generation_state.notify,
                )
            else:
                answer = internal_chat(message, stream_callback=stream_callback)
                enriched_answer, _ = verify_and_enrich_chat_response(answer, user_prompt=message)
                return enriched_answer

            commit_conversation_turn(message, summary)
            voice_service.last_artifact = record.to_dict()
            short_reply = f"Right away, sir. Your PDF document '{record.display_name}' is ready in the chat."
            if stream_callback:
                stream_callback(short_reply)
            return short_reply
        except GenerationCancelledError:
            msg = "Generation was cancelled, sir."
            if stream_callback:
                stream_callback(msg)
            return msg
        except Exception as exc:
            err_msg = f"I apologize, sir. I was unable to generate the PDF: {exc}"
            if stream_callback:
                stream_callback(err_msg)
            return err_msg

    answer = internal_chat(message, stream_callback=stream_callback)
    enriched_answer, _ = verify_and_enrich_chat_response(answer, user_prompt=message)
    return enriched_answer


voice_service = VoiceService(
    transcribe_fn=internal_transcribe,
    chat_fn=voice_chat_handler,
    commit_history_fn=commit_conversation_turn,
    microphone_device=None,
    sample_rate=16000,
    silence_threshold=1.5,
    session_timeout=60.0,
    max_duration=30.0,
    energy_threshold=0.008,
)



class MarkHandler(BaseHTTPRequestHandler):
    def respond(self, status, data, content_type="application/json"):
        body = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            path = FRONTEND / "index.html"
            content_type = "text/html; charset=utf-8"
        elif self.path == "/styles.css":
            path = FRONTEND / "styles.css"
            content_type = "text/css; charset=utf-8"
        elif self.path == "/app.js":
            path = FRONTEND / "app.js"
            content_type = "text/javascript; charset=utf-8"
        elif self.path in ("/vendor/marked.min.js", "/marked.min.js"):
            path = FRONTEND / "vendor" / "marked.min.js"
            content_type = "text/javascript; charset=utf-8"
        elif self.path.startswith("/vendor/"):
            rel_p = self.path[len("/vendor/"):].split("?")[0].lstrip("/")
            safe_p = (FRONTEND / "vendor" / rel_p).resolve()
            if str(safe_p).startswith(str((FRONTEND / "vendor").resolve())) and safe_p.is_file():
                path = safe_p
                content_type = "text/javascript; charset=utf-8" if safe_p.suffix == ".js" else "text/plain"
            else:
                self.respond(404, {"error": "Not found"})
                return
        elif self.path == "/api/health":
            self.respond(200, {
                "status": "ok",
                "model": MODEL,
                "backend": "local"
            })
            return
        elif self.path == "/api/artifacts":
            if not _is_request_authorized(self):
                self.respond(403, {"error": "Forbidden"})
                return
            self.respond(200, {"artifacts": list_pdfs()})
            return
        elif self.path.startswith("/api/artifacts/"):
            if not _is_request_authorized(self):
                self.respond(403, {"error": "Forbidden"})
                return

            subpath = self.path[len("/api/artifacts/"):].split("?")[0].strip("/")
            parts = subpath.split("/")
            art_id = parts[0]

            if not UUID4_PATTERN.match(art_id):
                self.respond(404, {"error": "Not found"})
                return

            if len(parts) > 1 and parts[1] == "status":
                info = get_pdf_info(art_id)
                if not info:
                    self.respond(404, {"error": "Not found"})
                    return
                self.respond(200, info)
                return

            rec = storage.get_artifact(art_id)
            if not rec or rec.status != "ready":
                self.respond(404, {"error": "Not found"})
                return

            pdf_path = storage.get_artifact_pdf_path(art_id)
            if not pdf_path or not pdf_path.is_file():
                self.respond(404, {"error": "Not found"})
                return

            try:
                pdf_bytes = pdf_path.read_bytes()
            except OSError:
                self.respond(500, {"error": "Failed to read artifact file"})
                return

            is_preview = "preview=1" in self.path
            disposition_type = "inline" if is_preview else "attachment"
            clean_name = sanitize_download_filename(rec.display_name)
            disp_header = f'{disposition_type}; filename="{clean_name}"'

            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Disposition", disp_header)
            self.send_header("Content-Length", str(len(pdf_bytes)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "private, no-cache")
            self.end_headers()
            self.wfile.write(pdf_bytes)
            return
        elif self.path == "/api/voice/status":
            self.respond(200, voice_service.get_status())
            return
        elif self.path.startswith("/api/tts"):
            from urllib.parse import parse_qs, urlparse
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            text = qs.get("text", [""])[0]
            voice = qs.get("voice", [None])[0]
            style = qs.get("style", [None])[0]
            if not text.strip():
                self.respond(400, {"error": "Missing text parameter"})
                return
            tts_engine = voice_service.tts_engine
            wav_bytes, dur = tts_engine.synthesize_wav_bytes(text, voice=voice, emotion_style=style)
            if not wav_bytes:
                self.send_response(204)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.send_header("X-Duration", f"{dur:.3f}")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(wav_bytes)
            return
        elif self.path == "/api/status":
            self.respond(200, generation_state.get_status())
            return
        elif self.path == "/api/generation/stream":
            if not _is_request_authorized(self):
                self.respond(403, {"error": "Forbidden"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            q = generation_state.subscribe()
            try:
                while True:
                    try:
                        event = q.get(timeout=15.0)
                        line = f"data: {json.dumps(event)}\n\n".encode("utf-8")
                        self.wfile.write(line)
                        self.wfile.flush()
                        if event.get("done") or event.get("type") in ("artifact", "error", "cancelled"):
                            break
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                generation_state.unsubscribe(q)
            return
        elif self.path == "/api/code/toolchains":
            tc_dict = {
                lang: tc.to_dict()
                for lang, tc in code_engine.toolchain_mgr._cache.items()
            }
            self.respond(200, {"toolchains": tc_dict})
            return
        else:
            self.respond(404, {"error": "Not found"})
            return

        try:
            self.respond(200, path.read_bytes(), content_type)
        except OSError:
            self.respond(500, {"error": "Frontend file not found"})
    
    def transcribe_audio(self):
        content_length = int(self.headers.get("Content-Length", "0"))

        if not 1 <= content_length <= 20_000_000:
            self.respond(400, {"error": "Invalid audio size"})
            return

        content_type = self.headers.get(
            "Content-Type", ""
        ).split(";")[0].strip().lower()

        allowed_types = {
            "audio/wav": ".wav",
            "audio/x-wav": ".wav",
            "audio/webm": ".webm",
            "audio/ogg": ".ogg",
            "audio/mp4": ".mp4",
        }

        suffix = allowed_types.get(content_type)
        if suffix is None:
            self.respond(415, {
                "error": "Unsupported audio format"
            })
            return

        audio_bytes = self.rfile.read(content_length)
        if not audio_bytes:
            self.respond(400, {"error": "Empty audio recording"})
            return

        global _whisper_model

        try:
            with tempfile.NamedTemporaryFile(
                suffix=suffix, delete=False
            ) as audio_file:
                audio_file.write(audio_bytes)
                audio_path = audio_file.name

            try:
                _model = get_whisper_model()
                segments, info = _model.transcribe(
                    audio_path,
                    language="en",
                    beam_size=5,
                    vad_filter=True,
                    condition_on_previous_text=False,
                )

                transcript = " ".join(
                    segment.text.strip()
                    for segment in segments
                ).strip()

            finally:
                try:
                    os.remove(audio_path)
                except OSError:
                    pass

            if not transcript:
                self.respond(200, {
                    "text": "",
                    "message": "No speech detected",
                })
                return

            print(f"[Mark] Transcribed speech: {transcript}")

            self.respond(200, {
                "text": transcript,
                "language": info.language,
                "model": WHISPER_MODEL_NAME,
            })

        except Exception as exc:
            print(
                f"[Mark] Transcription error: "
                f"{type(exc).__name__}: {exc}"
            )
            self.respond(500, {
                "error": "Local speech transcription failed"
            })


    def do_POST(self):
        if self.path == "/api/upload":
            if not _is_request_authorized(self):
                self.respond(403, {"error": "Forbidden"})
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                if content_length <= 0:
                    self.respond(400, {"error": "Empty upload request"})
                    return
                if content_length > 50 * 1024 * 1024:
                    self.respond(413, {"error": "File size exceeds 50 MB limit"})
                    return

                raw_body = self.rfile.read(content_length)
                ctype = self.headers.get("Content-Type", "")
                file_bytes, filename = parse_multipart_upload(ctype, raw_body)

                if not file_bytes or not filename:
                    self.respond(400, {"error": "Invalid multipart file upload. File payload or filename missing."})
                    return

                # Save to sandboxed temporary uploads
                record = upload_manager.save_upload(file_bytes, filename)

                # Pre-extract text & layout metadata
                extracted = document_parser.parse_file(record.saved_path, original_filename=record.original_filename)

                preview_text = extracted.text[:300].strip()
                self.respond(200, {
                    "status": "ok",
                    "file_id": record.file_id,
                    "filename": record.original_filename,
                    "clean_filename": record.clean_filename,
                    "file_type": record.file_type,
                    "size_bytes": record.size_bytes,
                    "page_count": extracted.page_count,
                    "word_count": extracted.word_count,
                    "preview": preview_text,
                })
            except Exception as exc:
                print(f"[Mark] Upload error: {exc}")
                self.respond(500, {"error": f"Upload processing failed: {exc}"})
            return

        if self.path == "/api/transcribe":
            self.transcribe_audio()
            return

        if self.path == "/api/interrupt":
            voice_service.cancel_active_turn("barge_in")
            voice_service.stop_speaking()
            tts_engine = voice_service.tts_engine
            tts_engine.stop()
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                pass
            generation_state.request_cancel()
            if voice_service.enabled:
                voice_service.state = (
                    VoiceState.LISTENING_FOR_COMMAND
                    if voice_service.session_active
                    else VoiceState.WAKE_WORD_LISTENING
                )
            self.respond(200, {"status": "ok", "interrupted": True})
            return

        if self.path == "/api/tts":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length)) if length > 0 else {}
                text = payload.get("text", "")
                voice = payload.get("voice")
                style = payload.get("style")
                if not text or not text.strip():
                    self.respond(400, {"error": "Missing text parameter"})
                    return
                tts_engine = voice_service.tts_engine
                wav_bytes, dur = tts_engine.synthesize_wav_bytes(text, voice=voice, emotion_style=style)
                if not wav_bytes:
                    self.send_response(204)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.send_header("X-Duration", f"{dur:.3f}")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(wav_bytes)
            except Exception as exc:
                self.respond(500, {"error": f"TTS synthesis failed: {exc}"})
            return

        if self.path == "/api/voice/toggle":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length)) if length > 0 else {}
                enabled = bool(payload.get("enabled", True))
                voice_service.set_enabled(enabled)
                self.respond(200, {"status": "ok", "hands_free": voice_service.enabled})
            except Exception as exc:
                self.respond(400, {"error": str(exc)})
            return

        if self.path == "/api/voice/stop":
            voice_service.cancel_active_turn("emergency_stop")
            voice_service.stop_speaking()
            voice_service.end_session(speak_goodbye=False)
            self.respond(200, {"status": "ok", "stopped": True})
            return

        if self.path == "/api/voice/stop-speaking":
            voice_service.stop_speaking()
            self.respond(200, {"status": "ok"})
            return

        if self.path == "/api/voice/end-session":
            voice_service.end_session(speak_goodbye=True)
            self.respond(200, {"status": "ok"})
            return

        if self.path == "/api/voice/heartbeat":
            voice_service.heartbeat()
            self.respond(200, {"status": "ok"})
            return

        if self.path == "/api/voice/leave":
            voice_service.end_session(speak_goodbye=False)
            self.respond(200, {"status": "ok"})
            return

        if self.path == "/api/voice/trigger":
            if voice_service.enabled:
                voice_service.session_active = True
                voice_service.state = VoiceState.LISTENING_FOR_COMMAND
            self.respond(200, {"status": "ok"})
            return

        if self.path == "/api/code/install-toolchain":
            if not _is_request_authorized(self):
                self.respond(403, {"error": "Forbidden"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length)) if length > 0 else {}
                lang = payload.get("language", "")
                consent = bool(payload.get("consent", False))
                mgr = payload.get("manager")
                if not consent:
                    self.respond(403, {
                        "error": "Installation declined: explicit user consent is required before installing any external toolchain or package."
                    })
                    return
                success, msg = code_engine.toolchain_mgr.install_toolchain(
                    language=lang,
                    user_consented=True,
                    preferred_manager=mgr,
                )
                if success:
                    self.respond(200, {"status": "ok", "message": msg})
                else:
                    self.respond(400, {"error": msg})
            except Exception as exc:
                self.respond(500, {"error": str(exc)})
            return

        if self.path == "/api/cancel":
            if not _is_request_authorized(self):
                self.respond(403, {"error": "Forbidden"})
                return
            generation_state.request_cancel()
            self.respond(200, {"status": "ok", "message": "Generation aborted by user"})
            return

        if self.path == "/api/chat/clear":
            with _conversation_lock:
                _conversation_history.clear()
            upload_manager.cleanup_all()
            self.respond(200, {"status": "ok", "message": "History and temporary uploads cleared"})
            return

        if self.path != "/api/chat":
            self.respond(404, {"error": "Not found"})
            return

        if not _is_request_authorized(self):
            self.respond(403, {"error": "Forbidden"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= 100_000:
                self.respond(400, {"error": "Invalid request size"})
                return

            payload = json.loads(self.rfile.read(length))
            message = payload.get("message", "")

            if not isinstance(message, str) or not message.strip():
                self.respond(400, {"error": "Enter a message"})
                return

            if len(message) > 10_000:
                self.respond(400, {"error": "Message is too long"})
                return

            history = payload.get("history")
            if history is not None and not isinstance(history, list):
                self.respond(400, {"error": "Invalid history"})
                return

            stream_req = bool(payload.get("stream", False))

            file_ids = payload.get("file_ids", [])
            if not isinstance(file_ids, list):
                file_ids = []

            attached_docs, doc_warnings = process_attached_files(file_ids) if file_ids else ([], [])
            effective_message = inject_document_context(message, attached_docs) if attached_docs else message

            # Deterministic PDF intent detection (create or revise)
            pdf_intent, intent_params = detect_pdf_intent(message)
            if pdf_intent in (CREATE_NEW_DOCUMENT, REVISE_EXISTING_DOCUMENT):
                if stream_req:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    def send_sse(data_obj):
                        line = f"data: {json.dumps(data_obj)}\n\n".encode("utf-8")
                        try:
                            self.wfile.write(line)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            pass

                    def on_prog(stage, text):
                        send_sse({"type": "progress", "stage": stage, "message": text, "token": f"[{text}]\n"})

                    try:
                        ctx = ""
                        if has_prior_turn_reference(message):
                            with _conversation_lock:
                                for item in _conversation_history[-6:]:
                                    if isinstance(item, dict):
                                        ctx += f"{item.get('role', 'user')}: {item.get('content', '')}\n"
                            ctx = sanitize_conversation_context(ctx)

                        if pdf_intent == CREATE_NEW_DOCUMENT:
                            record, summary = generate_pdf_from_prompt(
                                effective_message,
                                conversation_context=ctx if ctx else None,
                                progress_callback=on_prog,
                            )
                        else:
                            record, summary = revise_pdf_from_prompt(
                                effective_message,
                                conversation_context=ctx if ctx else None,
                                progress_callback=on_prog,
                            )

                        commit_conversation_turn(message, summary)
                        art_payload = {
                            "type": "artifact",
                            "done": True,
                            "reply": summary,
                            "artifact": record.to_dict(),
                            "model": MODEL,
                        }
                        if attached_docs:
                            art_payload["documents"] = [d.to_dict() for d in attached_docs]
                        send_sse(art_payload)
                    except GenerationCancelledError as g_canc:
                        err_msg = "Generation aborted by user."
                        commit_conversation_turn(message, err_msg)
                        send_sse({
                            "type": "cancelled",
                            "done": True,
                            "reply": err_msg,
                            "error": err_msg,
                            "model": MODEL,
                        })
                    except GenerationBusyError as g_busy:
                        err_msg = str(g_busy)
                        commit_conversation_turn(message, err_msg)
                        send_sse({
                            "type": "error",
                            "done": True,
                            "reply": err_msg,
                            "error": err_msg,
                            "model": MODEL,
                        })
                    except Exception as g_err:
                        err_msg = f"I encountered an error preparing the PDF document: {g_err}"
                        commit_conversation_turn(message, err_msg)
                        send_sse({
                            "type": "error",
                            "done": True,
                            "reply": err_msg,
                            "error": str(g_err),
                            "model": MODEL,
                        })
                    return

                # Non-streaming PDF path
                try:
                    ctx = ""
                    if has_prior_turn_reference(message):
                        with _conversation_lock:
                            for item in _conversation_history[-6:]:
                                if isinstance(item, dict):
                                    ctx += f"{item.get('role', 'user')}: {item.get('content', '')}\n"
                        ctx = sanitize_conversation_context(ctx)

                    if pdf_intent == CREATE_NEW_DOCUMENT:
                        record, summary = generate_pdf_from_prompt(
                            effective_message,
                            conversation_context=ctx if ctx else None,
                        )
                    else:
                        record, summary = revise_pdf_from_prompt(
                            effective_message,
                            conversation_context=ctx if ctx else None,
                        )

                    commit_conversation_turn(message, summary)
                    pdf_resp = {
                        "reply": summary,
                        "artifact": record.to_dict(),
                        "model": MODEL,
                    }
                    if attached_docs:
                        pdf_resp["documents"] = [d.to_dict() for d in attached_docs]
                    self.respond(200, pdf_resp)
                except GenerationCancelledError:
                    self.respond(200, {
                        "reply": "Generation aborted by user.",
                        "status": "cancelled",
                        "model": MODEL,
                    })
                except GenerationBusyError as g_busy:
                    self.respond(429, {"error": str(g_busy)})
                except Exception as g_err:
                    self.respond(500, {"error": f"PDF creation failed: {g_err}"})
                return
            if stream_req:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                from backend.engine import SentenceSegmenter
                from backend.emotion import detect_emotion_style
                segmenter = SentenceSegmenter()
                sent_index = 0
                turn_emotion_style = detect_emotion_style(message)

                def send_sse(data_obj):
                    line = f"data: {json.dumps(data_obj)}\n\n".encode("utf-8")
                    try:
                        self.wfile.write(line)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass

                def on_chunk(content_piece):
                    nonlocal sent_index
                    send_sse({'token': content_piece})
                    ready_sents = segmenter.add_token(content_piece)
                    for s in ready_sents:
                        sent_index += 1
                        send_sse({'type': 'sentence', 'sentence': s, 'index': sent_index, 'emotion_style': turn_emotion_style})

                raw_answer = internal_chat(effective_message, history, commit=False, stream_callback=on_chunk)
                for s in segmenter.flush():
                    sent_index += 1
                    send_sse({'type': 'sentence', 'sentence': s, 'index': sent_index, 'emotion_style': turn_emotion_style})

                enriched_answer, verifications = verify_and_enrich_chat_response(raw_answer, user_prompt=message)
                commit_conversation_turn(message, enriched_answer)
                final_emotion_style = detect_emotion_style(message, enriched_answer)
                done_dict = {
                    'done': True,
                    'reply': enriched_answer,
                    'model': MODEL,
                    'verification': verifications,
                    'emotion_style': final_emotion_style,
                }
                if attached_docs:
                    done_dict['documents'] = [d.to_dict() for d in attached_docs]
                send_sse(done_dict)
                return

            raw_answer = internal_chat(effective_message, history, commit=False)
            if not raw_answer:
                self.respond(502, {"error": "The model returned no answer"})
                return

            enriched_answer, verifications = verify_and_enrich_chat_response(raw_answer, user_prompt=message)
            commit_conversation_turn(message, enriched_answer)
            from backend.emotion import detect_emotion_style
            final_emotion_style = detect_emotion_style(message, enriched_answer)
            chat_resp = {
                "reply": enriched_answer,
                "model": MODEL,
                "verification": verifications,
                "emotion_style": final_emotion_style,
            }
            if attached_docs:
                chat_resp["documents"] = [d.to_dict() for d in attached_docs]
            self.respond(200, chat_resp)


        except HTTPError as exc:
            self.respond(502, {
                "error": f"Ollama returned HTTP {exc.code}"
            })
        except (URLError, TimeoutError):
            self.respond(502, {
                "error": "Cannot reach Ollama. Check that it is running."
            })
        except (ValueError, json.JSONDecodeError):
            self.respond(400, {"error": "Invalid JSON request"})
        except Exception:
            self.respond(500, {"error": "Unexpected backend error"})

    def log_message(self, format, *args):
        print(f"[Mark] {args[0]}")


def _prewarm_ollama():
    try:
        req = Request(
            OLLAMA_URL,
            data=json.dumps({
                "model": MODEL,
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
                "think": False,
                "keep_alive": "60m",
                "options": {"num_ctx": 4096}
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urlopen(req, timeout=30) as resp:
            resp.read()
        print(f"[Mark] Ollama {MODEL} pre-warmed successfully on GPU (keep_alive: 60m).")
    except Exception as exc:
        print(f"[Mark] Ollama pre-warm notice: {exc}")


if __name__ == "__main__":
    if not FRONTEND.is_dir():
        raise SystemExit("Missing frontend directory.")

    # Cleanup any stale generation records or orphaned temp files from previous runs
    storage.cleanup_stale_jobs()
    upload_manager.cleanup_stale(max_age_seconds=0)

    # Automatically start Hands-Free wake-word service on startup
    voice_service.start()

    # Pre-warm local LLM in background so first prompt has sub-500ms TTFT
    threading.Thread(target=_prewarm_ollama, daemon=True).start()

    server = ThreadingHTTPServer((HOST, PORT), MarkHandler)
    print(f"Mark is running at http://{HOST}:{PORT}")
    print(f"Model: {MODEL}")
    print("Press Ctrl+C to stop Mark.")


    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Mark...")
    finally:
        voice_service.stop()
        upload_manager.cleanup_all()
        server.server_close()
