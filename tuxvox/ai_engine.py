# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Embedded CPU-only ``llama.cpp`` inference engine for TuxVox Local AI Cleaning.

Implements:
  - Lazy ``llama_cpp`` import (zero startup/RAM impact when Local AI is OFF)
  - Cold Start / Dump (default) and Keep Warm with Idle Timeout lifecycle
  - Safe abort-before-unload ``eject()`` (never unloads while C++ decode runs)
  - True mid-generation ``Stop AI`` cancellation, generation-only timeout, and
    mid-stream ``LOOP_ABORTED`` repetition detection
  - Retry sampling variation even when configured temperature is 0.0
  - Dedicated in-memory AI Diagnostic Log buffer
"""

from __future__ import annotations

import gc
import importlib.util
import os
import random
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

from tuxvox.ai_safeguards import (
    AIVerdict,
    RepetitionLoopDetector,
    evaluate_ai_output,
    wrap_user_input,
)
from tuxvox.config import DEFAULT_BROOM_SYSTEM_PROMPT
from tuxvox.logger import logger
from tuxvox.models import ModelManager, get_ai_model_display_name
from tuxvox.sentence_splitter import reconstruct_text, split_sentences_smart

STRIP_COMMENTARY_SUFFIX: str = (
    "IMPORTANT: Output ONLY the final text itself. Start directly with the first "
    "word of the text—no introductory labels, no commentary, no quotation marks, "
    "and nothing else."
)


@dataclass
class AIEngineResult:
    """Complete result and diagnostics for a single local AI pass."""

    verdict: str
    final_text: str
    raw_output: str
    original_text: str
    similarity: float = 0.0
    load_time_sec: float = 0.0
    gen_time_sec: float = 0.0
    chunk_count: int = 1
    chunk_index: int = 1
    template_name: str = "embedded-gguf"
    model_name: str = ""
    reason: str = ""
    error_message: str = ""


def is_llama_cpp_available() -> bool:
    """Return ``True`` if ``llama_cpp`` is importable in this Python environment."""
    return importlib.util.find_spec("llama_cpp") is not None


def detect_template_name(llama_obj: Any, model_id: str) -> str:
    """Infer a concise human-readable chat template label from GGUF metadata."""
    meta = getattr(llama_obj, "metadata", None) or {}
    arch = str(meta.get("general.architecture", "")).lower()
    tmpl = str(meta.get("tokenizer.chat_template", "")).lower()
    low_id = model_id.lower()

    if "granite" in arch or "granite" in low_id or "<|start_of_role|>" in tmpl:
        return "granite"
    if "gemma" in arch or "gemma" in low_id or "<start_of_turn>" in tmpl:
        return "gemma"
    if "lfm" in arch or "lfm" in low_id:
        return "lfm2/chatml"
    if "qwen" in arch or "qwen" in low_id or "<|im_start|>" in tmpl:
        return "chatml/qwen"
    if "<|start_header_id|>" in tmpl:
        return "llama3"
    if tmpl:
        return "embedded-gguf"
    return arch or "default"


class AIEngine:
    """Thread-safe embedded ``llama.cpp`` proofreading engine."""

    def __init__(
        self,
        model_manager: ModelManager | None = None,
        lifecycle_mode: str = "cold_start",
        idle_timeout_sec: int = 300,
    ) -> None:
        self._model_manager = model_manager or ModelManager()
        cpu_count = os.cpu_count() or 2
        self._default_threads = max(1, min(8, cpu_count // 2 or 1))

        self._state_lock = threading.RLock()
        self._infer_lock = threading.Lock()

        self._llama: Any = None
        self._loaded_model_id: str | None = None
        self._loaded_n_ctx: int = 0
        self._loaded_threads: int = 0

        self._lifecycle_mode: str = "keep_warm" if lifecycle_mode == "keep_warm" else "cold_start"
        self._idle_timeout_sec: int = max(15, int(idle_timeout_sec))
        self._idle_timer: threading.Timer | None = None

        self._active_cancel: threading.Event | None = None
        self._is_running: bool = False
        self._on_status_change: Callable[[], None] | None = None

        # Dedicated AI Diagnostic Log ring buffer (for Settings → AI Settings → View/Copy Log)
        self._ai_log: deque[str] = deque(maxlen=200)

    # ------------------------------------------------------------------
    # Properties & Callbacks
    # ------------------------------------------------------------------

    @property
    def model_manager(self) -> ModelManager:
        return self._model_manager

    @property
    def is_loaded(self) -> bool:
        with self._state_lock:
            return self._llama is not None

    @property
    def loaded_model_id(self) -> str | None:
        with self._state_lock:
            return self._loaded_model_id

    @property
    def is_running(self) -> bool:
        with self._state_lock:
            return self._is_running

    def set_on_status_change(self, callback: Callable[[], None] | None) -> None:
        """Register callback invoked when model loads, unloads, or ejects."""
        self._on_status_change = callback

    def _emit_status_change(self) -> None:
        cb = self._on_status_change
        if cb is not None:
            try:
                cb()
            except Exception as exc:
                logger.debug("AIEngine status callback error: %s", exc)

    # ------------------------------------------------------------------
    # AI Diagnostic Log
    # ------------------------------------------------------------------

    def get_ai_diagnostic_log(self) -> str:
        """Return the dedicated AI diagnostic log as a single formatted string."""
        with self._state_lock:
            return "\n\n".join(self._ai_log)

    def clear_ai_diagnostic_log(self) -> None:
        with self._state_lock:
            self._ai_log.clear()

    def format_diagnostic_block(self, res: AIEngineResult) -> str:
        """Format a single run for both the AI Hacker Terminal and AI Diagnostic Log."""
        ts = datetime.now().strftime("%H:%M:%S")
        sim_str = f"{res.similarity * 100:.0f}%" if res.similarity > 0 else "n/a"
        chunks_str = (
            f"{res.chunk_index}/{res.chunk_count}" if res.chunk_count > 1 else f"{res.chunk_count}"
        )
        header = (
            f"[{ts}] {res.model_name or 'AI'} | "
            f"load: {res.load_time_sec:.2f}s | gen: {res.gen_time_sec:.2f}s | "
            f"chunks: {chunks_str} | template: {res.template_name}\n"
            f"verdict: {res.verdict} (similarity: {sim_str})"
        )
        if res.reason:
            header += f" — {res.reason}"
        if res.error_message:
            header += f"\nerror: {res.error_message}"

        parts = [
            header,
            "--- RAW OUTPUT ---",
            res.raw_output if res.raw_output else "(empty)",
            "--- FINAL OUTPUT ---",
            res.final_text if res.final_text else "(none)",
        ]
        return "\n".join(parts)

    def _append_ai_log(self, res: AIEngineResult) -> None:
        block = self.format_diagnostic_block(res)
        with self._state_lock:
            self._ai_log.append(block)

    # ------------------------------------------------------------------
    # Lifecycle & Safe Abort-Before-Unload Eject
    # ------------------------------------------------------------------

    def configure_lifecycle(self, mode: str, idle_timeout_sec: int = 300) -> None:
        """Update AI memory lifecycle (``'cold_start'`` or ``'keep_warm'``)."""
        need_eject = False
        with self._state_lock:
            self._lifecycle_mode = "keep_warm" if mode == "keep_warm" else "cold_start"
            self._idle_timeout_sec = max(15, int(idle_timeout_sec))
            if self._lifecycle_mode == "cold_start" and not self._is_running:
                need_eject = self._llama is not None
            elif self._lifecycle_mode == "keep_warm" and self._llama is not None:
                self._schedule_idle_unload()
        if need_eject:
            self.eject()

    def cancel_current(self) -> None:
        """Signal any in-flight AI generation to abort immediately (Stop AI)."""
        with self._state_lock:
            if self._active_cancel is not None:
                self._active_cancel.set()
                logger.info("AI generation cancel requested (Stop AI).")

    def eject(self) -> None:
        """Safely abort any active generation, wait for worker exit, then unload RAM."""
        self.cancel_current()
        with self._infer_lock:
            self._unload_unlocked()

    def finish_session(self) -> None:
        """Enforce Cold Start / Keep Warm policy after a multi-sentence stepper ends."""
        with self._state_lock:
            lifecycle = self._lifecycle_mode
            has_model = self._llama is not None

        if lifecycle == "cold_start":
            self.eject()
        elif has_model:
            with self._state_lock:
                self._schedule_idle_unload()

    def _unload_unlocked(self) -> None:
        """Unload cached ``Llama`` instance. Caller MUST hold ``_infer_lock``."""
        was_loaded = False
        llama_ref = None
        with self._state_lock:
            self._cancel_idle_timer()
            if self._llama is not None:
                was_loaded = True
                llama_ref = self._llama
                self._llama = None
                self._loaded_model_id = None
                self._loaded_n_ctx = 0
                self._loaded_threads = 0
        if was_loaded:
            try:
                close_fn = getattr(llama_ref, "close", None)
                if callable(close_fn):
                    close_fn()
            except Exception as exc:
                logger.debug("Llama close warning: %s", exc)
            del llama_ref
            gc.collect()
            logger.info("AI model unloaded. gc.collect() called.")
            self._emit_status_change()

    def _cancel_idle_timer(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_unload(self) -> None:
        self._cancel_idle_timer()
        timer = threading.Timer(self._idle_timeout_sec, self._on_idle_timeout)
        timer.daemon = True
        timer.start()
        self._idle_timer = timer

    def _on_idle_timeout(self) -> None:
        logger.info("AI model idle timeout reached (%ds) — ejecting.", self._idle_timeout_sec)
        self.eject()

    # ------------------------------------------------------------------
    # Model Loading
    # ------------------------------------------------------------------

    def _build_llama(self, model_path: str, n_ctx: int, n_threads: int) -> Any:
        """Instantiate ``llama_cpp.Llama`` CPU-only (isolated for clean unit mocking)."""
        from llama_cpp import Llama

        return Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=0,  # Strictly CPU-only
            n_threads=n_threads,
            verbose=False,
        )

    def _ensure_loaded_unlocked(
        self,
        model_id: str,
        n_ctx: int,
        n_threads: int,
    ) -> tuple[Any, float]:
        """Ensure *model_id* is loaded with at least *n_ctx*. Caller holds ``_infer_lock``."""
        with self._state_lock:
            self._cancel_idle_timer()
            if (
                self._llama is not None
                and self._loaded_model_id == model_id
                and self._loaded_n_ctx >= n_ctx
                and self._loaded_threads == n_threads
            ):
                logger.debug("Reusing warm AI model: %s", model_id)
                return self._llama, 0.0

        # Unload any mismatched cached model first
        self._unload_unlocked()

        model_path = self._model_manager.resolve_ai_model_path(model_id)
        if not model_path:
            raise FileNotFoundError(
                f"AI model '{get_ai_model_display_name(model_id)}' is not installed."
            )

        logger.info(
            "Loading local AI model '%s' (n_ctx=%d, threads=%d)...",
            get_ai_model_display_name(model_id),
            n_ctx,
            n_threads,
        )
        t0 = time.monotonic()
        llama_obj = self._build_llama(model_path=model_path, n_ctx=n_ctx, n_threads=n_threads)
        load_time = time.monotonic() - t0
        logger.info("AI model loaded in %.2fs", load_time)

        with self._state_lock:
            self._llama = llama_obj
            self._loaded_model_id = model_id
            self._loaded_n_ctx = n_ctx
            self._loaded_threads = n_threads

        self._emit_status_change()
        return llama_obj, load_time

    # ------------------------------------------------------------------
    # Inference (Broom Proofreading & Custom Prompts)
    # ------------------------------------------------------------------

    def run_broom(
        self,
        text: str,
        model_id: str,
        profile: dict[str, Any] | None = None,
        is_retry: bool = False,
        wrapper_mode: str = "broom",
        keep_warm_override: bool = False,
        chunk_index: int = 1,
        chunk_count: int = 1,
        on_stage: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> AIEngineResult:
        """Run a single local AI proofreading pass on *text* with full safeguards."""
        prof = profile or {}
        system_prompt = (prof.get("system_prompt") or DEFAULT_BROOM_SYSTEM_PROMPT).strip()
        return self._run_inference(
            text=text,
            model_id=model_id,
            system_prompt=system_prompt,
            profile=prof,
            default_temp=0.2,
            default_sim=0.70,
            is_retry=is_retry,
            wrapper_mode=wrapper_mode,
            strip_intro_labels=(wrapper_mode == "broom"),
            keep_warm_override=keep_warm_override,
            chunk_index=chunk_index,
            chunk_count=chunk_count,
            on_stage=on_stage,
            on_token=on_token,
        )

    def run_custom_prompt(
        self,
        text: str,
        model_id: str,
        prompt_text: str,
        profile: dict[str, Any] | None = None,
        is_retry: bool = False,
        on_stage: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> AIEngineResult:
        """Run a user-defined Custom Prompt using the neutral fenced wrapper.

        When ``profile.get("strip_commentary", True)`` is enabled, appends the
        recency-effect output-only guardrail at runtime without altering the
        saved prompt or applying risky generic phrase regex strippers.
        """
        prof = profile or {}
        sys_prompt = (prompt_text or "").strip()
        if prof.get("strip_commentary", True):
            sys_prompt = f"{sys_prompt}\n\n{STRIP_COMMENTARY_SUFFIX}"

        return self._run_inference(
            text=text,
            model_id=model_id,
            system_prompt=sys_prompt,
            profile=prof,
            default_temp=0.6,
            default_sim=0.0,
            is_retry=is_retry,
            wrapper_mode="custom",
            strip_intro_labels=False,
            keep_warm_override=False,
            chunk_index=1,
            chunk_count=1,
            on_stage=on_stage,
            on_token=on_token,
        )

    def run_broom_auto(
        self,
        text: str,
        model_id: str,
        profile: dict[str, Any] | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> AIEngineResult:
        """Non-interactive Auto-Groom respecting ``proofreading_scope``."""
        prof = profile or {}
        scope = prof.get("proofreading_scope") or "sentence"
        if scope != "sentence":
            return self.run_broom(
                text=text,
                model_id=model_id,
                profile=prof,
                is_retry=False,
                on_stage=on_stage,
                on_token=on_token,
            )

        segments = split_sentences_smart(text)
        if len(segments) <= 1:
            return self.run_broom(
                text=text,
                model_id=model_id,
                profile=prof,
                is_retry=False,
                on_stage=on_stage,
                on_token=on_token,
            )

        replacements: dict[int, str] = {}
        raw_blocks: list[str] = []
        total_load = 0.0
        total_gen = 0.0
        template_name = "embedded-gguf"
        model_display = get_ai_model_display_name(model_id)
        cancelled = False

        try:
            for idx, seg in enumerate(segments):
                res = self.run_broom(
                    text=seg.text,
                    model_id=model_id,
                    profile=prof,
                    is_retry=False,
                    keep_warm_override=True,
                    chunk_index=idx + 1,
                    chunk_count=len(segments),
                    on_stage=on_stage,
                    on_token=on_token,
                )
                total_load += res.load_time_sec
                total_gen += res.gen_time_sec
                template_name = res.template_name
                raw_blocks.append(f"[{idx + 1}/{len(segments)}] {res.raw_output}")

                if res.verdict == AIVerdict.CANCELLED:
                    cancelled = True
                    break
                if res.verdict == AIVerdict.ACCEPTED and res.final_text.strip():
                    replacements[idx] = res.final_text.strip()
        finally:
            self.finish_session()

        if cancelled:
            return AIEngineResult(
                verdict=AIVerdict.CANCELLED,
                final_text="",
                raw_output="\n".join(raw_blocks),
                original_text=text,
                load_time_sec=total_load,
                gen_time_sec=total_gen,
                chunk_count=len(segments),
                chunk_index=len(segments),
                template_name=template_name,
                model_name=model_display,
                reason="Stopped by user (Stop AI).",
            )

        if not replacements:
            return AIEngineResult(
                verdict=AIVerdict.NO_CHANGES,
                final_text=text.strip(),
                raw_output="\n".join(raw_blocks),
                original_text=text,
                similarity=1.0,
                load_time_sec=total_load,
                gen_time_sec=total_gen,
                chunk_count=len(segments),
                chunk_index=len(segments),
                template_name=template_name,
                model_name=model_display,
                reason="No changes needed across all sentences.",
            )

        reconstructed = reconstruct_text(text, segments, replacements)
        from tuxvox.ai_safeguards import compute_similarity

        sim = compute_similarity(text, reconstructed)
        return AIEngineResult(
            verdict=AIVerdict.ACCEPTED,
            final_text=reconstructed,
            raw_output="\n".join(raw_blocks),
            original_text=text,
            similarity=sim,
            load_time_sec=total_load,
            gen_time_sec=total_gen,
            chunk_count=len(segments),
            chunk_index=len(segments),
            template_name=template_name,
            model_name=model_display,
            reason=f"Auto-Groomed {len(replacements)} of {len(segments)} sentence(s).",
        )

    def _run_inference(
        self,
        text: str,
        model_id: str,
        system_prompt: str,
        profile: dict[str, Any],
        default_temp: float,
        default_sim: float,
        is_retry: bool,
        wrapper_mode: str,
        strip_intro_labels: bool,
        keep_warm_override: bool,
        chunk_index: int,
        chunk_count: int,
        on_stage: Callable[[str], None] | None,
        on_token: Callable[[str], None] | None,
    ) -> AIEngineResult:
        """Core single-pass embedded llama.cpp inference with full safeguards."""
        prof = profile
        model_display = get_ai_model_display_name(model_id)

        if not text or not text.strip():
            res = AIEngineResult(
                verdict=AIVerdict.EMPTY_OUTPUT,
                final_text="",
                raw_output="",
                original_text=text or "",
                chunk_count=chunk_count,
                chunk_index=chunk_index,
                model_name=model_display,
                reason="Input text is empty.",
            )
            self._append_ai_log(res)
            return res

        # Resolve profile parameters
        base_temp = float(prof.get("temperature", default_temp))
        sim_threshold = float(prof.get("similarity_threshold", default_sim))
        thinking_mode = bool(prof.get("thinking_mode", False))
        base_ctx = int(prof.get("context_window", 2048))
        eff_n_ctx = max(base_ctx, 3072) if thinking_mode else max(base_ctx, 1024)
        timeout_sec = max(5.0, min(900.0, float(prof.get("timeout_sec", 120))))

        adv_enabled = bool(prof.get("advanced_enabled", False))
        adv = prof.get("advanced") or {}
        top_p = float(adv.get("top_p", 0.95)) if adv_enabled else 0.95
        top_k = int(adv.get("top_k", 40)) if adv_enabled else 40
        min_p = float(adv.get("min_p", 0.05)) if adv_enabled else 0.05
        repeat_penalty = float(adv.get("repeat_penalty", 1.1)) if adv_enabled else 1.1
        adv_max_tokens = int(adv.get("max_tokens", 0)) if adv_enabled else 0
        adv_threads = int(adv.get("threads", 0)) if adv_enabled else 0
        n_threads = adv_threads if adv_threads > 0 else self._default_threads

        # Retry varies sampling even if configured temperature is 0.0
        eff_temp = max(base_temp, 0.35) if is_retry else base_temp
        eff_seed = random.randint(1, 2_147_483_646) if is_retry else None

        # Estimate max_tokens cleanly if auto (0)
        if adv_max_tokens > 0:
            eff_max_tokens = min(adv_max_tokens, max(128, eff_n_ctx - 128))
        else:
            est_tokens = max(32, len(text) // 3)
            if thinking_mode:
                eff_max_tokens = min(max(256, eff_n_ctx - 256), max(1024, est_tokens * 3 + 512))
            else:
                eff_max_tokens = min(
                    max(128, eff_n_ctx - 256), max(256, int(est_tokens * 2.2) + 128)
                )

        # Dual-mode Qwen3 non-thinking hint (at runtime only; never alters saved prompt)
        eff_system_prompt = system_prompt
        if not thinking_mode and "qwen3" in model_id.lower():
            eff_system_prompt = f"{system_prompt}\n/no_think"

        wrapped_user = wrap_user_input(text, mode=wrapper_mode)
        messages = [
            {"role": "system", "content": eff_system_prompt},
            {"role": "user", "content": wrapped_user},
        ]

        cancel_ev = threading.Event()
        with self._state_lock:
            self._active_cancel = cancel_ev
            self._is_running = True

        load_time = 0.0
        gen_time = 0.0
        raw_parts: list[str] = []
        template_name = "embedded-gguf"
        aborted_reason: str | None = None
        loop_phrase: str | None = None
        error_msg = ""

        with self._infer_lock:
            try:
                if on_stage:
                    on_stage("loading")
                llama_obj, load_time = self._ensure_loaded_unlocked(
                    model_id=model_id,
                    n_ctx=eff_n_ctx,
                    n_threads=n_threads,
                )
                template_name = detect_template_name(llama_obj, model_id)

                if cancel_ev.is_set():
                    aborted_reason = AIVerdict.CANCELLED
                else:
                    if on_stage:
                        on_stage("generating")

                    completion_kwargs: dict[str, Any] = {
                        "messages": messages,
                        "temperature": eff_temp,
                        "top_p": top_p,
                        "top_k": top_k,
                        "min_p": min_p,
                        "repeat_penalty": repeat_penalty,
                        "max_tokens": eff_max_tokens,
                        "stream": True,
                    }
                    if eff_seed is not None:
                        completion_kwargs["seed"] = eff_seed

                    # Generation-only timer starts strictly AFTER model load finishes
                    t_gen_start = time.monotonic()
                    loop_detector = RepetitionLoopDetector(
                        min_phrase_words=2,
                        max_phrase_words=24,
                        min_repeats=4,
                    )

                    stream_iter = llama_obj.create_chat_completion(**completion_kwargs)
                    try:
                        for chunk in stream_iter:
                            if cancel_ev.is_set():
                                aborted_reason = AIVerdict.CANCELLED
                                break
                            if (time.monotonic() - t_gen_start) > timeout_sec:
                                aborted_reason = AIVerdict.TIMEOUT
                                break

                            delta = ""
                            choices = chunk.get("choices") if isinstance(chunk, dict) else None
                            if choices:
                                d = choices[0].get("delta") or {}
                                delta = d.get("content") or ""

                            if delta:
                                raw_parts.append(delta)
                                if on_token:
                                    try:
                                        on_token(delta)
                                    except Exception as exc:
                                        logger.debug("on_token callback error: %s", exc)

                                if loop_detector.feed(delta):
                                    aborted_reason = AIVerdict.LOOP_ABORTED
                                    loop_phrase = loop_detector.detected_phrase
                                    logger.warning(
                                        "AI generation aborted due to repetition loop: %r",
                                        loop_phrase,
                                    )
                                    break
                    finally:
                        close_iter = getattr(stream_iter, "close", None)
                        if callable(close_iter):
                            try:
                                close_iter()
                            except Exception:
                                pass
                        gen_time = time.monotonic() - t_gen_start

            except Exception as exc:
                logger.exception("Local AI inference error")
                aborted_reason = AIVerdict.ERROR
                error_msg = str(exc)

            finally:
                with self._state_lock:
                    self._is_running = False
                    if self._active_cancel is cancel_ev:
                        self._active_cancel = None
                    lifecycle = self._lifecycle_mode

                if not keep_warm_override:
                    if lifecycle == "cold_start":
                        self._unload_unlocked()
                    elif self._llama is not None:
                        with self._state_lock:
                            self._schedule_idle_unload()

        raw_output = "".join(raw_parts)
        outcome = evaluate_ai_output(
            raw_output=raw_output,
            original=text,
            similarity_threshold=sim_threshold,
            aborted_reason=aborted_reason,
            strip_intro_labels=strip_intro_labels,
        )

        reason = outcome.reason
        if aborted_reason == AIVerdict.LOOP_ABORTED and loop_phrase:
            reason = f'Aborted repetition loop ("{loop_phrase}" repeated 4+ times).'
        elif aborted_reason == AIVerdict.TIMEOUT:
            reason = f"Generation exceeded {int(timeout_sec)}s timeout."
        elif aborted_reason == AIVerdict.CANCELLED:
            reason = "Stopped by user (Stop AI)."
        elif aborted_reason == AIVerdict.ERROR and error_msg:
            reason = error_msg

        result = AIEngineResult(
            verdict=outcome.verdict,
            final_text=outcome.final_text,
            raw_output=raw_output,
            original_text=text,
            similarity=outcome.similarity,
            load_time_sec=load_time,
            gen_time_sec=gen_time,
            chunk_count=chunk_count,
            chunk_index=chunk_index,
            template_name=template_name,
            model_name=model_display,
            reason=reason,
            error_message=error_msg,
        )
        self._append_ai_log(result)
        logger.info(
            "AI pass finished: model=%s chunk=%d/%d verdict=%s load=%.2fs gen=%.2fs sim=%.2f",
            model_display,
            chunk_index,
            chunk_count,
            result.verdict,
            load_time,
            gen_time,
            result.similarity,
        )
        return result
