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

import psutil

from tuxvox.ai_safeguards import (
    AIVerdict,
    RepetitionLoopDetector,
    evaluate_ai_output,
    wrap_user_input,
)
from tuxvox.config import DEFAULT_BROOM_SYSTEM_PROMPT, DEFAULT_CUSTOM_SYSTEM_PROMPT
from tuxvox.logger import logger
from tuxvox.models import AI_MODELS, ModelManager, get_ai_model_display_name
from tuxvox.sentence_splitter import reconstruct_text, split_sentences_smart

STRIP_COMMENTARY_SUFFIX: str = DEFAULT_CUSTOM_SYSTEM_PROMPT

MAX_DYNAMIC_CTX: int = 16384
_DYNAMIC_CTX_STEPS: tuple[int, ...] = (1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384)
_OS_RAM_HEADROOM_GB: float = 0.75

_GUARDRAIL_LABELS: dict[str, str] = {
    "smart": "Smart / Dynamic",
    "safe": "Safe / Reject",
    "none": "No Guardrails",
}


def estimate_tokens(text: str) -> int:
    """Conservatively estimate LLM token count for English/mixed text."""
    if not text:
        return 0
    return max(1, int(len(text) / 3.5))


def estimate_required_context(
    system_prompt: str,
    user_message: str,
    thinking_mode: bool = False,
) -> tuple[int, int]:
    """Estimate ``(input_tokens, required_context_tokens)`` for a single AI pass.

    Thinking models commonly spend 0.5x–1.0x the input length in ``<think>``
    reasoning tokens alone, so thinking runs budget ~3.2x input + 768 tokens,
    while non-thinking runs budget ~2.2x input + 256 tokens.
    """
    input_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_message) + 48
    if thinking_mode:
        needed_ctx = int(input_tokens * 3.2) + 768
    else:
        needed_ctx = int(input_tokens * 2.2) + 256
    return input_tokens, needed_ctx


def snap_context_window(needed_ctx: int, min_ctx: int) -> int:
    """Snap required context up to a clean llama.cpp step (capped at 16,384)."""
    target = max(int(needed_ctx), int(min_ctx))
    for step in _DYNAMIC_CTX_STEPS:
        if step >= target:
            return step
    return MAX_DYNAMIC_CTX


def estimate_run_ram_gb(
    model_size_mb: float,
    n_ctx: int,
    already_loaded: bool = False,
) -> float:
    """Estimate additional RAM (in GB) required to run a GGUF model at *n_ctx*."""
    model_gb = max(0.15, float(model_size_mb) / 1024.0)
    weights_gb = 0.0 if already_loaded else (model_gb * 1.25)
    kv_cache_gb = max(0.08, (float(n_ctx) / 2048.0) * max(0.10, model_gb * 0.14))
    return round(weights_gb + kv_cache_gb, 2)


def get_system_ram_snapshot() -> tuple[float, float, float]:
    """Return ``(used_gb, total_gb, available_gb)`` from Linux virtual memory."""
    vm = psutil.virtual_memory()
    gib = 1024.0**3
    total_gb = round(vm.total / gib, 1)
    avail_gb = round(vm.available / gib, 1)
    used_gb = round(max(0.0, vm.total - vm.available) / gib, 1)
    return used_gb, total_gb, avail_gb


def _recommend_backup_models(avail_gb: float, n_ctx: int) -> list[str]:
    """Return up to 2 smaller curated non-thinking model names that fit available RAM."""
    usable_gb = max(0.0, avail_gb - _OS_RAM_HEADROOM_GB)
    candidates = sorted(
        [spec for spec in AI_MODELS.values() if not spec.supports_thinking],
        key=lambda s: s.download_size_mb,
        reverse=True,
    )
    fitting = [
        spec.name
        for spec in candidates
        if estimate_run_ram_gb(spec.download_size_mb, n_ctx, already_loaded=False) <= usable_gb
    ]
    if fitting:
        return fitting[:2]
    # Fallback suggestion: lightest curated models
    lightest = sorted(candidates, key=lambda s: s.download_size_mb)
    return [spec.name for spec in lightest[:2]]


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
    system_prompt_sent: str = ""
    user_message_sent: str = ""
    temperature: float = 0.0
    context_window: int = 0
    thinking_mode: bool = False
    ctx_auto_scaled: bool = False
    rerouted_from_model: str = ""
    guardrail_report: str = ""
    guardrail_notice: str = ""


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
        guardrail_mode: str = "smart",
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
        self._guardrail_mode: str = (
            guardrail_mode if guardrail_mode in _GUARDRAIL_LABELS else "smart"
        )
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
        meta_bits = [f"[{ts}] {res.model_name or 'AI'}"]
        if res.context_window > 0:
            think_str = "on" if res.thinking_mode else "off"
            ctx_label = (
                f"{res.context_window} (auto)" if res.ctx_auto_scaled else f"{res.context_window}"
            )
            meta_bits.append(f"temp: {res.temperature:.2f}")
            meta_bits.append(f"ctx: {ctx_label}")
            meta_bits.append(f"think: {think_str}")
        meta_bits.extend(
            [
                f"load: {res.load_time_sec:.2f}s",
                f"gen: {res.gen_time_sec:.2f}s",
                f"chunks: {chunks_str}",
                f"template: {res.template_name}",
            ]
        )
        header = " | ".join(meta_bits) + f"\nverdict: {res.verdict} (similarity: {sim_str})"
        if res.reason:
            header += f" — {res.reason}"
        if res.error_message:
            header += f"\nerror: {res.error_message}"

        parts = [header]
        if res.guardrail_report:
            parts.append("--- GUARDRAIL ---")
            parts.append(res.guardrail_report)
        if res.system_prompt_sent or res.user_message_sent:
            parts.append("--- INPUT ---")
            if res.system_prompt_sent:
                parts.append(f"[SYSTEM]\n{res.system_prompt_sent}")
            if res.user_message_sent:
                parts.append(
                    f"\n[USER]\n{res.user_message_sent}"
                    if res.system_prompt_sent
                    else f"[USER]\n{res.user_message_sent}"
                )
        parts.extend(
            [
                "--- RAW OUTPUT ---",
                res.raw_output if res.raw_output else "(empty)",
                "--- FINAL OUTPUT ---",
                res.final_text if res.final_text else "(none)",
            ]
        )
        return "\n".join(parts)

    def _append_ai_log(self, res: AIEngineResult) -> None:
        block = self.format_diagnostic_block(res)
        with self._state_lock:
            self._ai_log.append(block)

    # ------------------------------------------------------------------
    # Lifecycle & Safe Abort-Before-Unload Eject
    # ------------------------------------------------------------------

    def configure_guardrail(self, mode: str) -> None:
        """Set pre-flight resource & context guardrail mode (``'smart'`` | ``'safe'`` | ``'none'``)."""
        with self._state_lock:
            self._guardrail_mode = mode if mode in _GUARDRAIL_LABELS else "smart"

    @property
    def guardrail_mode(self) -> str:
        with self._state_lock:
            return self._guardrail_mode

    def _evaluate_resource_guardrail(
        self,
        model_id: str,
        configured_ctx: int,
        system_prompt: str,
        user_message: str,
        thinking_mode: bool,
    ) -> dict[str, Any]:
        """Run pre-flight system RAM and context-window guardrails before model load.

        Returns a dict with keys:
          - ``allowed`` (bool)
          - ``verdict`` (str | None): ``REJECTED_CONTEXT`` or ``REJECTED_MEMORY`` on reject
          - ``model_id`` (str): effective model ID (possibly rerouted to smaller installed GGUF)
          - ``n_ctx`` (int): effective context window (possibly auto-scaled up to 16,384)
          - ``ctx_auto_scaled`` (bool)
          - ``rerouted_from`` (str)
          - ``report`` (str): formatted multi-line report for Session Log & AI Diagnostic Log
          - ``notice`` (str): concise plain-language toast / status summary
          - ``reason`` (str): concise verdict reason
        """
        mode = self.guardrail_mode
        if mode == "none":
            return {
                "allowed": True,
                "verdict": None,
                "model_id": model_id,
                "n_ctx": configured_ctx,
                "ctx_auto_scaled": False,
                "rerouted_from": "",
                "report": "",
                "notice": "",
                "reason": "",
            }

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        mode_label = _GUARDRAIL_LABELS.get(mode, "Smart / Dynamic")
        used_gb, total_gb, avail_gb = get_system_ram_snapshot()
        est_input_tokens, est_needed_ctx = estimate_required_context(
            system_prompt=system_prompt,
            user_message=user_message,
            thinking_mode=thinking_mode,
        )

        model_display = get_ai_model_display_name(model_id)
        model_size_mb = self._model_manager.get_ai_installed_size_mb(model_id)
        if model_size_mb <= 0.0 and model_id in AI_MODELS:
            model_size_mb = float(AI_MODELS[model_id].download_size_mb)

        with self._state_lock:
            loaded_id = self._loaded_model_id
            loaded_ctx = self._loaded_n_ctx

        # ── Step 1: Context Window check / dynamic expansion ─────────
        eff_ctx = configured_ctx
        ctx_auto_scaled = False

        if mode == "safe":
            if est_needed_ctx > configured_ctx:
                report = (
                    f"[{ts}] Mode: {mode_label} | System RAM: {used_gb:.1f} / {total_gb:.1f} GB used "
                    f"({avail_gb:.1f} GB available)\n"
                    f"Payload: ~{est_input_tokens:,} input tokens (est. ~{est_needed_ctx:,} total context needed > "
                    f"{configured_ctx:,} configured limit)\n"
                    f"Action: Request rejected because this payload exceeds your configured {configured_ctx:,}-token "
                    f'Context Window under "{mode_label}" guardrails.\n'
                    f'Tip: Switch to "Smart / Dynamic", raise Context Window in AI Settings, or use Sentence-by-Sentence mode.'
                )
                reason = (
                    f"Payload (~{est_input_tokens:,} input tokens, est. ~{est_needed_ctx:,} ctx needed) "
                    f"exceeds configured {configured_ctx:,}-token limit."
                )
                return {
                    "allowed": False,
                    "verdict": AIVerdict.REJECTED_CONTEXT,
                    "model_id": model_id,
                    "n_ctx": configured_ctx,
                    "ctx_auto_scaled": False,
                    "rerouted_from": "",
                    "report": report,
                    "notice": (
                        f"Rejected: input needs ~{est_needed_ctx:,} tokens (limit {configured_ctx:,}) "
                        "— see Session Log."
                    ),
                    "reason": reason,
                }
        else:
            # Smart / Dynamic mode
            if est_needed_ctx > MAX_DYNAMIC_CTX:
                report = (
                    f"[{ts}] Mode: {mode_label} | System RAM: {used_gb:.1f} / {total_gb:.1f} GB used "
                    f"({avail_gb:.1f} GB available)\n"
                    f"Payload: ~{est_input_tokens:,} input tokens (est. ~{est_needed_ctx:,} total context needed > "
                    f"{MAX_DYNAMIC_CTX:,} CPU hard ceiling)\n"
                    f"Action: Request rejected because this payload exceeds the {MAX_DYNAMIC_CTX:,}-token safety cap "
                    f'under "{mode_label}" guardrails.\n'
                    f"Tip: Process a shorter selection, switch Broom to Sentence-by-Sentence mode, or choose "
                    f'"No Guardrails" if you want to attempt it anyway.'
                )
                reason = (
                    f"Payload (~{est_input_tokens:,} input tokens, est. ~{est_needed_ctx:,} ctx) "
                    f"exceeds the {MAX_DYNAMIC_CTX:,}-token CPU safety cap."
                )
                return {
                    "allowed": False,
                    "verdict": AIVerdict.REJECTED_CONTEXT,
                    "model_id": model_id,
                    "n_ctx": MAX_DYNAMIC_CTX,
                    "ctx_auto_scaled": False,
                    "rerouted_from": "",
                    "report": report,
                    "notice": (
                        f"Rejected: payload exceeds {MAX_DYNAMIC_CTX:,}-token CPU cap — see Session Log."
                    ),
                    "reason": reason,
                }

            if est_needed_ctx > configured_ctx:
                eff_ctx = snap_context_window(est_needed_ctx, configured_ctx)
                ctx_auto_scaled = eff_ctx > configured_ctx

        # ── Step 2: System RAM check & Smart/Dynamic smaller-model reroute ──
        already_loaded = loaded_id == model_id and loaded_ctx >= eff_ctx
        est_ram_gb = estimate_run_ram_gb(model_size_mb, eff_ctx, already_loaded=already_loaded)
        usable_gb = max(0.0, avail_gb - _OS_RAM_HEADROOM_GB)

        if est_ram_gb <= usable_gb:
            report = ""
            notice = ""
            if ctx_auto_scaled:
                report = (
                    f"[{ts}] Mode: {mode_label} | System RAM: {used_gb:.1f} / {total_gb:.1f} GB used "
                    f"({avail_gb:.1f} GB available)\n"
                    f"Payload: ~{est_input_tokens:,} input tokens | Model: {model_display} (~{est_ram_gb:.1f} GB est.)\n"
                    f"Action: Auto-scaled Context Window {configured_ctx:,} → {eff_ctx:,} for this run "
                    f"(saved setting unchanged)."
                )
                notice = f"Smart Guardrail: expanded context {configured_ctx:,} → {eff_ctx:,} for this run."
            return {
                "allowed": True,
                "verdict": None,
                "model_id": model_id,
                "n_ctx": eff_ctx,
                "ctx_auto_scaled": ctx_auto_scaled,
                "rerouted_from": "",
                "report": report,
                "notice": notice,
                "reason": "",
            }

        # RAM is too tight for the active model at eff_ctx
        if mode == "smart":
            # Look for a smaller already-installed curated or imported .gguf that fits comfortably
            installed = self._model_manager.list_installed_ai_models()
            candidates: list[dict[str, Any]] = []
            for item in installed:
                cid = item["id"]
                csize = float(item.get("size_mb") or 0.0)
                if (
                    cid == model_id
                    or csize <= 0.0
                    or (model_size_mb > 0 and csize >= model_size_mb)
                ):
                    continue
                is_thinking_model = bool(cid in AI_MODELS and AI_MODELS[cid].supports_thinking)
                c_loaded = loaded_id == cid and loaded_ctx >= eff_ctx
                c_ram = estimate_run_ram_gb(csize, eff_ctx, already_loaded=c_loaded)
                if c_ram <= usable_gb:
                    candidates.append(
                        {
                            "id": cid,
                            "name": item["name"],
                            "size_mb": csize,
                            "ram_gb": c_ram,
                            "is_thinking": is_thinking_model,
                        }
                    )

            if candidates:
                # Prefer non-thinking / imported GGUF first, then largest-that-fits for best quality
                candidates.sort(key=lambda c: (c["is_thinking"], -c["size_mb"]))
                chosen = candidates[0]
                ctx_bit = (
                    f" and scaled Context Window {configured_ctx:,} → {eff_ctx:,}"
                    if ctx_auto_scaled
                    else ""
                )
                report = (
                    f"[{ts}] Mode: {mode_label} | System RAM: {used_gb:.1f} / {total_gb:.1f} GB used "
                    f"({avail_gb:.1f} GB available)\n"
                    f"Payload: ~{est_input_tokens:,} input tokens | Active model {model_display} "
                    f"needed ~{est_ram_gb:.1f} GB (+{_OS_RAM_HEADROOM_GB:.2f} GB OS headroom).\n"
                    f'Action: Temporarily rerouted to smaller installed model "{chosen["name"]}" '
                    f"({chosen['size_mb']:.0f} MB, ~{chosen['ram_gb']:.1f} GB est.){ctx_bit} for this run."
                )
                notice = f'Smart Guardrail: rerouted to "{chosen["name"]}" due to available RAM.'
                return {
                    "allowed": True,
                    "verdict": None,
                    "model_id": chosen["id"],
                    "n_ctx": eff_ctx,
                    "ctx_auto_scaled": ctx_auto_scaled,
                    "rerouted_from": model_display,
                    "report": report,
                    "notice": notice,
                    "reason": "",
                }

        # Reject cleanly due to limited available RAM
        backups = _recommend_backup_models(avail_gb, eff_ctx)
        backup_str = " or ".join(f'"{b}"' for b in backups)
        report = (
            f"[{ts}] Mode: {mode_label} | System RAM: {used_gb:.1f} / {total_gb:.1f} GB used "
            f"({avail_gb:.1f} GB available)\n"
            f"Payload: ~{est_input_tokens:,} input tokens (ctx: {eff_ctx:,}) | "
            f"Model: {model_display} (~{est_ram_gb:.1f} GB est. + {_OS_RAM_HEADROOM_GB:.2f} GB OS headroom)\n"
            f'Action: Request rejected due to limited system resources and "{mode_label}" '
            f"as the current guardrail setting.\n"
            f"Tip: Please consider downloading a backup smaller model such as {backup_str} "
            f"in Engines → AI Engines, closing unused apps, or shortening the text."
        )
        reason = (
            f"Limited RAM ({avail_gb:.1f} GB available, ~{est_ram_gb:.1f} GB needed for {model_display}). "
            f"Consider downloading {backup_str} as a smaller backup model."
        )
        return {
            "allowed": False,
            "verdict": AIVerdict.REJECTED_MEMORY,
            "model_id": model_id,
            "n_ctx": eff_ctx,
            "ctx_auto_scaled": ctx_auto_scaled,
            "rerouted_from": "",
            "report": report,
            "notice": (
                f"Rejected: limited RAM ({avail_gb:.1f} GB available) — see Session Log for details."
            ),
            "reason": reason,
        }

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

    @staticmethod
    def _apply_no_think_prefill(prompt: str, thinking_mode: bool) -> str:
        """Close any open ``<think>`` prefix (or append an empty closed block) when OFF."""
        if thinking_mode:
            return prompt
        if prompt.endswith("<think>\n"):
            return prompt + "\n</think>\n\n"
        if prompt.endswith("<think>"):
            return prompt + "\n\n</think>\n\n"
        if "</think>" not in prompt[-32:]:
            return prompt + "<think>\n\n</think>\n\n"
        return prompt

    @staticmethod
    def _render_chat_template(
        tmpl: str,
        messages: list[dict[str, str]],
        bos: str,
        eos: str,
        thinking_mode: bool,
    ) -> tuple[str, list[str], bool]:
        """Render a GGUF Jinja chat template with ``enable_thinking=thinking_mode``.

        Prefers ``llama_cpp.llama_chat_format.Jinja2ChatFormatter`` (which handles
        HF ``{% generation %}`` tags used by LFM2.5) and falls back to ``jinja2``
        directly when ``llama_cpp`` is not installed (e.g. lightweight CI).
        """
        try:
            from llama_cpp import llama_chat_format

            formatter = llama_chat_format.Jinja2ChatFormatter(
                template=tmpl,
                eos_token=eos,
                bos_token=bos,
                add_generation_prompt=True,
            )
            formatted = formatter(messages=messages, enable_thinking=thinking_mode)
            stops = [s for s in (formatted.stop or []) if isinstance(s, str) and s]
            return formatted.prompt, stops, bool(formatted.added_special)
        except ImportError:
            import jinja2
            import jinja2.ext
            from jinja2.sandbox import ImmutableSandboxedEnvironment

            env = ImmutableSandboxedEnvironment(
                loader=jinja2.BaseLoader(),
                trim_blocks=True,
                lstrip_blocks=True,
                extensions=[jinja2.ext.loopcontrols],
            )
            rendered = env.from_string(tmpl).render(
                messages=messages,
                eos_token=eos,
                bos_token=bos,
                add_generation_prompt=True,
                enable_thinking=thinking_mode,
            )
            stops = [eos] if eos else []
            return rendered, stops, True

    @staticmethod
    def _try_build_thinking_controlled_prompt(
        llama_obj: Any,
        messages: list[dict[str, str]],
        model_id: str,
        thinking_mode: bool,
    ) -> tuple[list[int], list[str]] | None:
        """Build a tokenized prompt with explicit Thinking Mode OFF/ON control.

        ``llama-cpp-python``'s ``create_chat_completion()`` does not expose
        ``enable_thinking`` and cannot close template-forced ``<think>`` prefixes
        (e.g. DeepSeek-R1, LFM2.5-2.6B, LFM2.5-1.2B-Thinking, Qwen3.5-4B).
        When the loaded GGUF carries a Jinja chat template that references
        ``<think>`` / ``enable_thinking`` (or is a known thinking model), render
        it directly with ``enable_thinking=thinking_mode`` and, when Thinking
        Mode is OFF, prefill a closed empty ``<think>\\n\\n</think>\\n\\n`` block
        so generation skips reasoning tokens cleanly.

        Returns ``(prompt_tokens, stop_strings)`` or ``None`` to use the standard
        ``create_chat_completion()`` path.
        """
        meta = getattr(llama_obj, "metadata", None)
        if not isinstance(meta, dict):
            return None
        tmpl = meta.get("tokenizer.chat_template")
        if not isinstance(tmpl, str) or not tmpl.strip():
            return None

        spec = AI_MODELS.get(model_id)
        is_thinking_capable = bool(
            (spec is not None and spec.supports_thinking)
            or "<think>" in tmpl
            or "</think>" in tmpl
            or "enable_thinking" in tmpl
        )
        if not is_thinking_capable:
            return None

        for attr in ("tokenize", "detokenize", "token_bos", "token_eos", "create_completion"):
            if not callable(getattr(llama_obj, attr, None)):
                return None

        try:
            bos_id = llama_obj.token_bos()
            eos_id = llama_obj.token_eos()
            bos = (
                llama_obj.detokenize([bos_id], special=True).decode("utf-8", errors="ignore")
                if isinstance(bos_id, int) and bos_id >= 0
                else ""
            )
            eos = (
                llama_obj.detokenize([eos_id], special=True).decode("utf-8", errors="ignore")
                if isinstance(eos_id, int) and eos_id >= 0
                else ""
            )

            prompt, stop, added_special = AIEngine._render_chat_template(
                tmpl=tmpl,
                messages=messages,
                bos=bos,
                eos=eos,
                thinking_mode=thinking_mode,
            )
            prompt = AIEngine._apply_no_think_prefill(prompt, thinking_mode=thinking_mode)

            tokens = llama_obj.tokenize(
                prompt.encode("utf-8"),
                add_bos=not added_special,
                special=True,
            )
            for tok in ("<|im_end|>", "<｜end▁of▁sentence｜>", "<|endoftext|>"):
                if tok in tmpl and tok not in stop:
                    stop.append(tok)
            return tokens, stop
        except Exception as exc:
            logger.debug("Thinking-controlled prompt builder fell back to chat API: %s", exc)
            return None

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
        on_input: Callable[[str, str], None] | None = None,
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
            on_input=on_input,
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
        on_input: Callable[[str, str], None] | None = None,
    ) -> AIEngineResult:
        """Run a user-defined Custom Prompt using the neutral fenced wrapper.

        When ``profile.get("strip_commentary", True)`` is enabled, appends the
        recency-effect output-only guardrail at runtime without altering the
        saved prompt or applying risky generic phrase regex strippers.
        """
        prof = profile or {}
        sys_prompt = (prompt_text or "").strip()
        if prof.get("strip_commentary", True):
            raw_suffix = prof.get("system_prompt_suffix")
            suffix = (STRIP_COMMENTARY_SUFFIX if raw_suffix is None else str(raw_suffix)).strip()
            if suffix:
                sys_prompt = f"{sys_prompt}\n\n{suffix}"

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
            on_input=on_input,
        )

    def run_broom_auto(
        self,
        text: str,
        model_id: str,
        profile: dict[str, Any] | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
        on_input: Callable[[str, str], None] | None = None,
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
                on_input=on_input,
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
                on_input=on_input,
            )

        replacements: dict[int, str] = {}
        raw_blocks: list[str] = []
        user_blocks: list[str] = []
        guardrail_blocks: list[str] = []
        last_sys_prompt = ""
        last_temp = 0.0
        last_ctx = 0
        last_think = False
        any_auto_ctx = False
        last_notice = ""
        total_load = 0.0
        total_gen = 0.0
        template_name = "embedded-gguf"
        model_display = get_ai_model_display_name(model_id)
        cancelled = False
        guardrail_rejected: AIEngineResult | None = None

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
                    on_input=on_input if idx == 0 else None,
                )
                total_load += res.load_time_sec
                total_gen += res.gen_time_sec
                template_name = res.template_name
                if res.system_prompt_sent:
                    last_sys_prompt = res.system_prompt_sent
                if res.user_message_sent:
                    user_blocks.append(f"[{idx + 1}/{len(segments)}]\n{res.user_message_sent}")
                if res.guardrail_report:
                    guardrail_blocks.append(res.guardrail_report)
                if res.guardrail_notice:
                    last_notice = res.guardrail_notice
                if res.ctx_auto_scaled:
                    any_auto_ctx = True
                last_temp = res.temperature
                last_ctx = res.context_window
                last_think = res.thinking_mode
                raw_blocks.append(f"[{idx + 1}/{len(segments)}] {res.raw_output}")

                if res.verdict == AIVerdict.CANCELLED:
                    cancelled = True
                    break
                if res.verdict in (AIVerdict.REJECTED_MEMORY, AIVerdict.REJECTED_CONTEXT):
                    guardrail_rejected = res
                    break
                if res.verdict == AIVerdict.ACCEPTED and res.final_text.strip():
                    replacements[idx] = res.final_text.strip()
        finally:
            self.finish_session()

        if guardrail_rejected is not None:
            return guardrail_rejected

        joined_users = "\n\n".join(user_blocks)
        joined_guardrail = "\n\n".join(dict.fromkeys(guardrail_blocks))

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
                system_prompt_sent=last_sys_prompt,
                user_message_sent=joined_users,
                temperature=last_temp,
                context_window=last_ctx,
                thinking_mode=last_think,
                ctx_auto_scaled=any_auto_ctx,
                guardrail_report=joined_guardrail,
                guardrail_notice=last_notice,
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
                system_prompt_sent=last_sys_prompt,
                user_message_sent=joined_users,
                temperature=last_temp,
                context_window=last_ctx,
                thinking_mode=last_think,
                ctx_auto_scaled=any_auto_ctx,
                guardrail_report=joined_guardrail,
                guardrail_notice=last_notice,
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
            system_prompt_sent=last_sys_prompt,
            user_message_sent=joined_users,
            temperature=last_temp,
            context_window=last_ctx,
            thinking_mode=last_think,
            ctx_auto_scaled=any_auto_ctx,
            guardrail_report=joined_guardrail,
            guardrail_notice=last_notice,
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
        on_input: Callable[[str, str], None] | None = None,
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

        wrapped_user = wrap_user_input(text, mode=wrapper_mode)

        # Pre-flight Resource & Context Guardrails (Smart / Dynamic | Safe / Reject | No Guardrails)
        pre_sys_prompt = system_prompt
        if not thinking_mode and "qwen3" in model_id.lower():
            pre_sys_prompt = f"{system_prompt}\n/no_think"

        guard = self._evaluate_resource_guardrail(
            model_id=model_id,
            configured_ctx=eff_n_ctx,
            system_prompt=pre_sys_prompt,
            user_message=wrapped_user,
            thinking_mode=thinking_mode,
        )
        if not guard["allowed"]:
            res = AIEngineResult(
                verdict=guard["verdict"],
                final_text="",
                raw_output="",
                original_text=text,
                chunk_count=chunk_count,
                chunk_index=chunk_index,
                model_name=model_display,
                reason=guard["reason"],
                system_prompt_sent=pre_sys_prompt,
                user_message_sent=wrapped_user,
                temperature=eff_temp,
                context_window=guard["n_ctx"],
                thinking_mode=thinking_mode,
                ctx_auto_scaled=guard["ctx_auto_scaled"],
                guardrail_report=guard["report"],
                guardrail_notice=guard["notice"],
            )
            self._append_ai_log(res)
            logger.warning("AI pass blocked by guardrail (%s): %s", res.verdict, res.reason)
            return res

        eff_model_id: str = guard["model_id"]
        eff_n_ctx = int(guard["n_ctx"])
        ctx_auto_scaled = bool(guard["ctx_auto_scaled"])
        rerouted_from = str(guard["rerouted_from"])
        guardrail_report = str(guard["report"])
        guardrail_notice = str(guard["notice"])
        model_display = get_ai_model_display_name(eff_model_id)

        # Dual-mode Qwen3 non-thinking hint (re-evaluated for eff_model_id in case of reroute)
        eff_system_prompt = system_prompt
        if not thinking_mode and "qwen3" in eff_model_id.lower():
            eff_system_prompt = f"{system_prompt}\n/no_think"

        # Estimate max_tokens cleanly against final eff_n_ctx if auto (0)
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

        messages = [
            {"role": "system", "content": eff_system_prompt},
            {"role": "user", "content": wrapped_user},
        ]
        if on_input:
            try:
                on_input(eff_system_prompt, wrapped_user)
            except Exception as exc:
                logger.debug("on_input callback error: %s", exc)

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
                    model_id=eff_model_id,
                    n_ctx=eff_n_ctx,
                    n_threads=n_threads,
                )
                template_name = detect_template_name(llama_obj, eff_model_id)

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

                    controlled = self._try_build_thinking_controlled_prompt(
                        llama_obj=llama_obj,
                        messages=messages,
                        model_id=eff_model_id,
                        thinking_mode=thinking_mode,
                    )
                    if controlled is not None:
                        prompt_tokens, stop_strs = controlled
                        raw_kwargs = {
                            k: v for k, v in completion_kwargs.items() if k != "messages"
                        }
                        raw_kwargs["prompt"] = prompt_tokens
                        if stop_strs:
                            raw_kwargs["stop"] = stop_strs
                        stream_iter = llama_obj.create_completion(**raw_kwargs)
                    else:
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
                                c0 = choices[0]
                                if isinstance(c0.get("delta"), dict):
                                    delta = c0["delta"].get("content") or ""
                                elif "text" in c0:
                                    delta = c0.get("text") or ""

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
            system_prompt_sent=eff_system_prompt,
            user_message_sent=wrapped_user,
            temperature=eff_temp,
            context_window=eff_n_ctx,
            thinking_mode=thinking_mode,
            ctx_auto_scaled=ctx_auto_scaled,
            rerouted_from_model=rerouted_from,
            guardrail_report=guardrail_report,
            guardrail_notice=guardrail_notice,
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
