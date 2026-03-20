import os
import threading
import time

from typing import Dict, List, Union, Type, Any, Optional

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.callbacks import StdOutCallbackHandler

from langchain_core.outputs import LLMResult


#logger = logging.getLogger("llm_io")
#logger.setLevel(logging.INFO)



class TokenUsageLogger(BaseCallbackHandler):
    """Logs token usage for ChatOpenAI calls (works across common LangChain variants)."""

    def __init__(self, name: str = "ChatOpenAI"):
        self.name = name
        self.test_suite = None

    def set_test_suite(self, test_suite):
        self.test_suite = test_suite
        if "token_usage" not in self.test_suite:
            self.test_suite["token_usage"] = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "total_calls": 0,
            }

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        prompt = completion = total = None

        # 1) Most common: response.llm_output["token_usage"]
        llm_output: Dict[str, Any] = response.llm_output or {}
        token_usage = llm_output.get("token_usage") or llm_output.get("usage")

        # 2) Sometimes: attached per-message metadata
        if token_usage is None and response.generations:
            try:
                gen0 = response.generations[0][0]
                msg = getattr(gen0, "message", None)
                if msg is not None:
                    md = getattr(msg, "response_metadata", None) or {}
                    token_usage = md.get("token_usage") or md.get("usage")
            except Exception:
                token_usage = None

        if isinstance(token_usage, dict):
            prompt = token_usage.get("prompt_tokens")
            completion = token_usage.get("completion_tokens")
            total = token_usage.get("total_tokens")

        if self.test_suite is not None:
            assert "token_usage" in self.test_suite
            self.test_suite["token_usage"]["prompt_tokens"] += prompt or 0
            self.test_suite["token_usage"]["completion_tokens"] += completion or 0
            self.test_suite["token_usage"]["total_tokens"] += total or 0
            self.test_suite["token_usage"]["total_calls"] += 1
        #logger.info(
        #    "[%s] tokens prompt=%s completion=%s total=%s",
        #    self.name, prompt, completion, total
        #)




def _format_messages(messages: List[Any]) -> str:
    """Best-effort conversion of LangChain message objects to readable text."""
    parts = []
    for m in messages:
        role = getattr(m, "type", None) or getattr(m, "role", None) or m.__class__.__name__
        content = getattr(m, "content", None)
        if content is None:
            content = str(m)
        parts.append(f"[{role}]\n{content}")
    return "\n\n".join(parts)


class PromptResponseLogger(BaseCallbackHandler):
    """Logs prompts (messages) and responses for ChatOpenAI."""

    def __init__(self, name: str = "ChatOpenAI"):
        self.name = name
        self.test_suite = None

    def set_test_suite(self, test_suite):
        self.test_suite = test_suite
        if "llm_logging" not in self.test_suite:
            self.test_suite["llm_logging"] = {
                "prompt": [],
                "response": [],
            }

    # Newer LangChain chat-model hook
    def on_chat_model_start(
            self,
            serialized: Dict[str, Any],
            messages: List[List[Any]],
            **kwargs: Any,
    ) -> None:
        if self.test_suite is not None:
            for i, batch in enumerate(messages):
                self.test_suite["llm_logging"]["prompt"].append("=== PROMPT batch=%d ===\n%s" % (i, _format_messages(batch)))

    # Older/alternate hook (some versions call this instead)
    def on_llm_start(
            self,
            serialized: Dict[str, Any],
            prompts: List[str],
            **kwargs: Any,
    ) -> None:
        #for i, p in enumerate(prompts):
        #    logger.info("=== [%s] PROMPT text=%d ===\n%s", self.name, i, p)
        if self.test_suite is not None:
            for i, p in enumerate(prompts):
                self.test_suite["llm_logging"]["prompt"].append("=== PROMPT batch=%d ===\n%s" % (i, p))

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        # response.generations is List[List[Generation/ChatGeneration]]
        texts: List[str] = []
        for gen_list in (response.generations or []):
            for gen in gen_list:
                # ChatGeneration has .message.content; Generation has .text
                msg = getattr(gen, "message", None)
                texts.append(str(msg))
                #if msg is not None and getattr(msg, "content", None) is not None:
                #    texts.append(msg.content)
                #else:
                #    texts.append(getattr(gen, "text", str(gen)))

        if self.test_suite is not None:
            for i, t in enumerate(texts):
                self.test_suite["llm_logging"]["response"].append("=== RESPONSE %d ===\n%s" % (i, t))
                print(f"llm response:%s" % self.test_suite["llm_logging"]["response"])

class VerboseCallbackHandler(BaseCallbackHandler):
    """Prints a readable trace of LLM/tool activity during agent.invoke()."""

    def on_chain_start(self, serialized: Dict[str, Any], inputs: Dict[str, Any], **kwargs: Any) -> None:
        name = (serialized or {}).get("name") or (serialized or {}).get("id") or "chain"
        print(f"\n=== CHAIN START: {name} ===")

    def on_chain_end(self, outputs: Dict[str, Any], **kwargs: Any) -> None:
        print(f"=== CHAIN END ===\n")

    def on_chat_model_start(self, serialized: Dict[str, Any], messages: Any, **kwargs: Any) -> None:
        name = (serialized or {}).get("name") or "chat_model"
        print(f"\n--- LLM START: {name} ---")
        try:
            batch0 = messages[0]
            last = batch0[-1]
            content = getattr(last, "content", str(last))
            print(f"LLM last message (truncated): {content[:400]}")
        except Exception:
            pass

    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        # Requires streaming=True on the model
        print(token, end="", flush=True)

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        print(f"\n--- LLM END ---")

    def on_tool_start(self, serialized: Dict[str, Any], input_str: str, **kwargs: Any) -> None:
        name = (serialized or {}).get("name") or "tool"
        print(f"\n>>> TOOL START: {name}")
        print(f"    input: {input_str}")

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        print(f"<<< TOOL END")
        print(f"    output: {str(output)[:400]}")

    def on_tool_error(self, error: Exception, **kwargs: Any) -> None:
        print(f"!!! TOOL ERROR: {error}")


class AgentDiagnosticsHandler(BaseCallbackHandler):
    """
    Diagnosis callback for agent.invoke() hangs.

    Emits timestamped START/END messages for every LLM call and tool call,
    plus a periodic HEARTBEAT every HEARTBEAT_INTERVAL seconds while a phase
    is still running.  If agent.invoke() goes silent, the heartbeat reveals
    which phase is blocked and how long it has been waiting.

    Likely hang spots (from most to least risky):
      1. eqy subprocess inside spec_verification  — timeout=36 000 s (10 h)
      2. LLM call inside spec_verification tool   — timeout=1 200 s  (20 min)
      3. Main LLM call (OpenRouter API)           — timeout=3 600 s  (1 h)
    """

    HEARTBEAT_INTERVAL: int = 30  # seconds between heartbeat prints

    def __init__(self, log_dir: Optional[str] = None) -> None:
        self._lock = threading.Lock()
        self._current_phase: str = "idle"
        self._phase_start: Optional[float] = None
        self._step: int = 0
        self._timer: Optional[threading.Timer] = None
        self._diag_file = None
        if log_dir is not None:
            os.makedirs(log_dir, exist_ok=True)
            diag_path = os.path.join(log_dir, "diagnosis.txt")
            self._diag_file = open(diag_path, "w", buffering=1)  # line-buffered for live tailing
            self._log(f"[AGENT DIAG] Diagnosis file opened: {diag_path}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str) -> None:
        """Print to stdout and, if available, write to diagnosis.txt."""
        print(msg)
        if self._diag_file is not None:
            self._diag_file.write(msg + "\n")

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _schedule_heartbeat(self) -> None:
        self._cancel_timer()
        t = threading.Timer(self.HEARTBEAT_INTERVAL, self._emit_heartbeat)
        t.daemon = True
        t.start()
        self._timer = t

    def _emit_heartbeat(self) -> None:
        with self._lock:
            if self._phase_start is None:
                return
            elapsed = time.time() - self._phase_start
            phase = self._current_phase
            step = self._step
        self._log(
            f"[AGENT HEARTBEAT] step={step}, phase='{phase}', "
            f"still running, elapsed={elapsed:.1f}s "
            f"at {time.strftime('%H:%M:%S')}  <-- if this repeats, that phase is blocked"
        )
        self._schedule_heartbeat()

    def _enter_phase(self, phase: str) -> None:
        with self._lock:
            self._step += 1
            self._current_phase = phase
            self._phase_start = time.time()
            step = self._step
        self._log(
            f"[AGENT DIAG] >>> step={step}, phase='{phase}' START "
            f"at {time.strftime('%H:%M:%S')}"
        )
        self._schedule_heartbeat()

    def _exit_phase(self) -> None:
        self._cancel_timer()
        with self._lock:
            elapsed = (time.time() - self._phase_start) if self._phase_start is not None else 0.0
            phase = self._current_phase
            step = self._step
            self._current_phase = "idle"
            self._phase_start = None
        self._log(
            f"[AGENT DIAG] <<< step={step}, phase='{phase}' END, "
            f"elapsed={elapsed:.1f}s at {time.strftime('%H:%M:%S')}"
        )

    # ------------------------------------------------------------------
    # LangChain callback hooks
    # ------------------------------------------------------------------

    def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: List[List[Any]],
        **kwargs: Any,
    ) -> None:
        name = (serialized or {}).get("name") or "llm"
        self._enter_phase(f"llm:{name}")

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        self._exit_phase()

    def on_llm_error(self, error: Exception, **kwargs: Any) -> None:
        self._log(f"[AGENT DIAG] !!! LLM ERROR: {error}")
        self._exit_phase()

    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        **kwargs: Any,
    ) -> None:
        name = (serialized or {}).get("name") or "tool"
        self._enter_phase(f"tool:{name}")
        self._log(f"[AGENT DIAG]     tool input (first 300 chars): {input_str[:300]}")

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        self._log(f"[AGENT DIAG]     tool output (first 300 chars): {str(output)[:300]}")
        self._exit_phase()

    def on_tool_error(self, error: Exception, **kwargs: Any) -> None:
        self._log(f"[AGENT DIAG] !!! TOOL ERROR: {error}")
        self._exit_phase()

    def on_chain_start(
        self,
        serialized: Dict[str, Any],
        inputs: Dict[str, Any],
        **kwargs: Any,
    ) -> None:
        name = (serialized or {}).get("name") or "chain"
        self._log(f"[AGENT DIAG] --- chain='{name}' START at {time.strftime('%H:%M:%S')}")

    def on_chain_end(self, outputs: Dict[str, Any], **kwargs: Any) -> None:
        self._log(f"[AGENT DIAG] --- chain END at {time.strftime('%H:%M:%S')}")

    def stop(self) -> None:
        """Cancel any pending heartbeat timer. Call this after agent.invoke() returns."""
        self._cancel_timer()
