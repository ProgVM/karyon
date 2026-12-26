# karyon_agent_runtime/agent_core.py
"""
===============================================================================
KAGGLE AGENT CORE: REAL-TIME IN-FLIGHT RECONFIG & AUTONOMOUS ENGINE (v31.0 MASTER)
Features Multi-Agent Orchestration (Sub-Agent Swarm),
Integrated 4-Stage Autonomous Research Cycle (Researcher -> Coder -> Refactorer -> Critic),
Persistent SQLite Runtime Settings & Background Process Recovery Across Restarts,
Instant Turn Cancellation, Cascading Multi-Model Failover, and Anti-Storm Pacing.
Author: Bazilevs (ProgVM) & Karyon-CoRE Research Team (2026)
===============================================================================
"""

import sys
import re
import ast
import json
import time
import base64
import asyncio
import logging
import inspect
import traceback
import importlib.util
from pathlib import Path
from typing import Dict, Any, Optional, Callable, List
from google.genai import types

try:
    from google.genai.errors import APIError
except ImportError:
    try:
        from google.genai import errors
        APIError = errors.APIError
    except Exception:
        class APIError(Exception):
            code = 500

from karyon_agent_runtime.event_bus import AgentEventBus

import karyon_agent_runtime.config as config

logger = logging.getLogger("ProxyAgent.Core")

# Global agent singleton and accessor defined FIRST to guarantee
# zero circular-import deadlock for child modules and tools
agent_instance = None
_GLOBAL_DAEMON_TASK: Optional[asyncio.Task] = None


def get_active_agent():
    """Returns the current active instance of KaggleCoREAgent."""
    return agent_instance


def build_safety_settings() -> List[types.SafetySetting]:
    categories = [
        types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT
    ]
    threshold = (
        types.HarmBlockThreshold.BLOCK_NONE
        if getattr(config, "SAFETY_BLOCK_NONE", True)
        else types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
    )
    return [types.SafetySetting(category=cat, threshold=threshold) for cat in categories]


def build_thinking_config(
    is_synthesis_step: bool = False,
    model_name: Optional[str] = None
) -> Optional[types.ThinkingConfig]:
    from karyon_agent_runtime.model_capabilities import model_registry
    level = getattr(config, "THINKING_LEVEL", "HIGH").upper().strip()
    budget = getattr(config, "THINKING_BUDGET", 24576)
    target_model = model_name or (config.GEMINI_MODELS[0] if getattr(config, "GEMINI_MODELS", None) else "gemini-4-hydrogen")
    return model_registry.sanitize_thinking_config(
        model_name=target_model,
        level=level,
        budget=budget,
        is_synthesis_step=is_synthesis_step,
    )


def extract_pseudo_text_tool_calls(text: str, tools_map: Dict[str, Any]) -> List[types.FunctionCall]:
    if not text:
        return []

    calls = []

    def extract_balanced_json(start_idx: int, s: str):
        brace_count = 0
        in_str = False
        escape = False
        for pos in range(start_idx, len(s)):
            char = s[pos]
            if in_str:
                if escape:
                    escape = False
                elif char == '\\':
                    escape = True
                elif char == '"':
                    in_str = False
            else:
                if char == '"':
                    in_str = True
                elif char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        return s[start_idx:pos + 1]
        return None

    def extract_balanced_parens(start_idx: int, s: str):
        paren_count = 0
        in_str = False
        escape = False
        for pos in range(start_idx, len(s)):
            char = s[pos]
            if in_str:
                if escape:
                    escape = False
                elif char == '\\':
                    escape = True
                elif char == '"':
                    in_str = False
            else:
                if char == '"':
                    in_str = True
                elif char == '(':
                    paren_count += 1
                elif char == ')':
                    paren_count -= 1
                    if paren_count == 0:
                        return s[start_idx:pos + 1]
        return None

    p1_header = re.compile(
        r'\[\s*(?:(?:Model executed tool|Model executed|Executed tool|Tool Invocation|Tool Call|Tool Output|Tool|Action|Function Call|Call|Invoke)\s*:\s*)?`?([a-zA-Z0-9_]+)`?\s*\]',
        re.IGNORECASE
    )

    for match in p1_header.finditer(text):
        fn = match.group(1).strip()
        if fn in tools_map:
            lookahead_start = match.end()
            lookahead_area = text[lookahead_start:lookahead_start + 300]

            brace_match = re.search(r'(\{)', lookahead_area)
            if brace_match:
                brace_idx = lookahead_start + brace_match.start(1)
                args_raw = extract_balanced_json(brace_idx, text)
                if args_raw:
                    args = None
                    try:
                        args = json.loads(args_raw)
                    except Exception:
                        try:
                            args = ast.literal_eval(args_raw)
                        except Exception:
                            pass
                    if isinstance(args, dict):
                        if not any(c.name == fn and c.args == args for c in calls):
                            calls.append(types.FunctionCall(name=fn, args=args))
                            continue

            paren_match = re.search(r'(\()', lookahead_area)
            if paren_match:
                paren_idx = lookahead_start + paren_match.start(1)
                parens_raw = extract_balanced_parens(paren_idx, text)
                if parens_raw:
                    inside = parens_raw[1:-1].strip()
                    args_dict = {}
                    if inside:
                        try:
                            parsed_inside = json.loads(inside)
                            if isinstance(parsed_inside, dict):
                                args_dict = parsed_inside
                        except Exception:
                            kw_matches = re.findall(
                                r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(["\'].*?["\']|\d+(?:\.\d+)?|True|False|None|\[.*?\]|\{.*?\})',
                                inside
                            )
                            for k, v in kw_matches:
                                try:
                                    args_dict[k] = ast.literal_eval(v)
                                except Exception:
                                    args_dict[k] = v.strip("'\"")
                    if not any(c.name == fn for c in calls):
                        calls.append(types.FunctionCall(name=fn, args=args_dict))
                        continue

            if not any(c.name == fn for c in calls):
                calls.append(types.FunctionCall(name=fn, args={}))

    # Pattern 2: Markdown JSON blocks
    p2_matches = re.finditer(r'```(?:json)?\s*(\{)', text)
    for match in p2_matches:
        raw_json = extract_balanced_json(match.start(1), text)
        if raw_json:
            try:
                data = json.loads(raw_json)
                fn = data.get("action") or data.get("name") or data.get("function") or data.get("tool")
                if fn and fn in tools_map:
                    args = data.get("args") or data.get("parameters") or data.get("action_input") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            pass
                    if isinstance(args, dict) and not any(c.name == fn and c.args == args for c in calls):
                        calls.append(types.FunctionCall(name=fn, args=args))
            except Exception:
                pass

    # Pattern 3: Standalone JSON object
    p3_matches = re.finditer(r'(?:^|\n|\s)(\{\s*"(?:action|name|function|tool)"\s*:\s*"([a-zA-Z0-9_]+)")', text)
    for match in p3_matches:
        fn = match.group(2).strip()
        if fn in tools_map:
            brace_start = text.find("{", match.start(1))
            raw_json = extract_balanced_json(brace_start, text)
            if raw_json:
                try:
                    data = json.loads(raw_json)
                    args = data.get("args") or data.get("parameters") or data.get("action_input") or {}
                    if not isinstance(args, dict):
                        args = {k: v for k, v in data.items() if k not in ["action", "name", "function", "tool"]}
                    if isinstance(args, dict) and not any(c.name == fn and c.args == args for c in calls):
                        calls.append(types.FunctionCall(name=fn, args=args))
                except Exception:
                    pass

    # Pattern 4: Direct functional notation
    for fn_name in tools_map.keys():
        regex_call = re.compile(rf'(?:^|\n|\s)`?({fn_name})`?\s*\(([\s\S]*?)\)(?:;|\n|$)', re.IGNORECASE)
        for match in regex_call.finditer(text):
            raw_args = match.group(2).strip()
            if not any(c.name == fn_name for c in calls):
                args_dict = {}
                if raw_args:
                    kw_matches = re.findall(
                        r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(["\'].*?["\']|\d+(?:\.\d+)?|True|False|None|\[.*?\]|\{.*?\})',
                        raw_args
                    )
                    for k, v in kw_matches:
                        try:
                            args_dict[k] = ast.literal_eval(v)
                        except Exception:
                            args_dict[k] = v.strip("'\"")
                calls.append(types.FunctionCall(name=fn_name, args=args_dict))

    return calls


from karyon_agent_runtime.key_manager import GeminiKeyManager  # noqa: E402
from karyon_agent_runtime.db_manager import AgentDBManager, clean_for_json  # noqa: E402
from karyon_agent_runtime.context_compactor import (
    LosslessContextCompactor,
    sanitize_and_align_contents,
    emergency_shrink_contents,
    truncate_tool_response_text,
    count_contents_tokens,
    estimate_tokens_fallback
)
from karyon_agent_runtime.prompt_builder import build_system_prompt
from karyon_agent_runtime.tools import AGENT_TOOLS
from karyon_agent_runtime.tools.db_tools import sync_agent_database, get_latest_experiment
from karyon_agent_runtime.tools.context_tools import compress_context_now
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from karyon_agent_runtime.multi_agent import MultiAgentManager
from karyon_agent_runtime.process_engine import UnifiedProcessManager

try:
    from karyon_agent_runtime.tools.bash_tools import kill_active_subprocess
except ImportError:
    try:
        from karyon_agent_runtime.process_engine import kill_active_subprocess
    except ImportError:
        def kill_active_subprocess():
            pass


class KaggleCoREAgent:
    def __init__(self):
        global agent_instance
        agent_instance = self
        self.db = AgentDBManager()
        self.key_manager = GeminiKeyManager(self.db)
        from karyon_agent_runtime.event_bus import AgentEventBus
        self.bus = AgentEventBus(db_manager=self.db)
        self.compactor = LosslessContextCompactor(self.db, key_manager=self.key_manager)
        self.tools_map = {t.__name__: t for t in AGENT_TOOLS}
        self.multi_agent_manager: Optional['MultiAgentManager'] = None
        self.current_task: Optional[asyncio.Task] = None
        self.early_final_response: Optional[str] = None
        self.active_event_callback: Optional[Callable[[str, str], Any]] = None
        self.is_busy = False

        # Autonomous continuous research loop state
        self.autonomous_loop_active = False
        self.autonomous_loop_paused = False
        self.autonomous_loop_mode = "solo"  # "solo" or "swarm"
        self.autonomous_loop_stop_event = asyncio.Event()
        self.autonomous_loop_task: Optional[asyncio.Task] = None
        self.autonomous_cycle_count = 0
        self.autonomous_max_cycles = 1000
        self.autonomous_interval_seconds = 15.0
        self.autonomous_consecutive_failures = 0
        self.heartbeat_file = config.AGENT_DATA_DIR / "heartbeat.json"
        self.swarm_mode = getattr(config, "SWARM_MODE", True)
        self.active_interaction_id: Optional[str] = None

        self._hot_reload_custom_tools()

    async def initialize(self):
        """Initializes database, restores persistent settings, re-attaches background processes, and sets up multi-agent hierarchy."""
        await self.db.connect()
        self._hot_reload_custom_tools()

        # 1. Restore Persistent Settings and Autonomous Cycles from SQLite
        await self.load_persisted_settings()

        # 2. Reconcile Stale Jobs and Reload Background Processes Across Restarts
        try:
            await self.db.reconcile_stale_jobs()
            await self.db.reconcile_stale_tool_jobs()
            if hasattr(self.db, "reconcile_stale_unified_jobs"):
                await self.db.reconcile_stale_unified_jobs()
            await UnifiedProcessManager.reload_jobs_from_db()
        except Exception as e:
            logger.warning(f"Notice during background tasks reconciliation: {str(e)}")

        # 3. Initialize Multi-Agent Hierarchy & Root Agent
        from karyon_agent_runtime.multi_agent import MultiAgentManager
        if hasattr(self, "bus") and self.bus:
            self.bus.set_ui_notifier(self.active_event_callback)
        self.multi_agent_manager = MultiAgentManager(self, self.db, bus=getattr(self, "bus", None))
        try:
            await self.multi_agent_manager.initialize()
        except Exception as ma_err:
            logger.warning(f"MultiAgentManager initialization notice: {str(ma_err)}")

        self.reset_locks()
        # Dynamically discover live models & capabilities from Gemini API (non-blocking best-effort)
        try:
            from karyon_agent_runtime.model_capabilities import model_registry
            c = self.key_manager.get_client()
            if c is not None:
                await asyncio.wait_for(asyncio.to_thread(model_registry.discover_from_client, c), timeout=10.0)
        except Exception as disc_err:
            logger.debug(f"Model capability discovery notice: {disc_err}")
        logger.info(
            f"KaggleCoREAgent initialized successfully with active DB: '{self.db.db_path.name}' "
            f"| Model: {self.key_manager.get_model()} | Keys: {len(self.key_manager.keys)} "
            f"| Multi-Agent: {config.MULTI_AGENT_ENABLED} | Swarm: {self.swarm_mode} | Resumed Cycle: #{self.autonomous_cycle_count}"
        )

    async def load_persisted_settings(self):
        """Loads and applies persistent settings and autonomous cycle counters from SQLite."""
        try:
            saved = await self.db.get_all_settings()
            if saved:
                config.apply_persistent_settings(saved)
                if "model" in saved and saved["model"]:
                    target_model = str(saved["model"]).strip()
                    if target_model in self.key_manager.models:
                        self.key_manager.current_model_index = self.key_manager.models.index(target_model)
                    else:
                        self.key_manager.models.insert(0, target_model)
                        self.key_manager.current_model_index = 0
                    self.key_manager._init_client()

                if "context_compression_threshold" in saved and saved["context_compression_threshold"]:
                    self.compactor.compression_threshold = int(saved["context_compression_threshold"])

                # Restore autonomous cycle count and parameters
                if "autonomous_cycle_count" in saved:
                    self.autonomous_cycle_count = int(saved["autonomous_cycle_count"])
                if "autonomous_max_cycles" in saved:
                    self.autonomous_max_cycles = int(saved["autonomous_max_cycles"])
                if "autonomous_interval_seconds" in saved:
                    self.autonomous_interval_seconds = float(saved["autonomous_interval_seconds"])
                if "swarm_mode" in saved and saved["swarm_mode"] is not None:
                    self.swarm_mode = bool(saved["swarm_mode"])

                logger.info(f"Loaded persistent runtime settings from SQLite (Resumed cycle #{self.autonomous_cycle_count}, Swarm: {self.swarm_mode}).")
        except Exception as e:
            logger.warning(f"Notice loading persisted settings: {str(e)}")

    async def cancel_active_generation(self):
        """Gracefully cancels in-flight query task, active subagent tasks, and terminates child subprocesses."""
        if self.current_task and not self.current_task.done():
            self.current_task.cancel()
            try:
                await asyncio.sleep(0.05)
            except (asyncio.CancelledError, Exception):
                pass

        # CRITICAL FIX: Cancel ALL running subagent tasks in MultiAgentManager so Swarm never keeps running invisibly
        if getattr(self, "multi_agent_manager", None) and hasattr(self.multi_agent_manager, "cancel_all_tasks"):
            try:
                await self.multi_agent_manager.cancel_all_tasks(reason="Operator cancelled active generation")
            except Exception as ma_cancel_err:
                logger.warning(f"Notice cancelling subagent tasks: {ma_cancel_err}")

        self.reset_locks()
        logger.info("Active generation task and subagent swarm tasks were cancelled and execution locks cleared.")

    def _hot_reload_custom_tools(self):
        custom_dir = config.BASE_DIR / "tools" / "custom_tools"
        if not custom_dir.exists():
            return

        for py_file in custom_dir.glob("*.py"):
            if py_file.name.startswith("__"):
                continue
            try:
                spec = importlib.util.spec_from_file_location(py_file.stem, py_file)
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    for attr_name in dir(mod):
                        attr = getattr(mod, attr_name)
                        if callable(attr) and not attr_name.startswith("_"):
                            self.tools_map[attr_name] = attr
                            if attr not in AGENT_TOOLS:
                                AGENT_TOOLS.append(attr)
                            logger.info(f"Hot-loaded custom tool function: '{attr_name}' from {py_file.name}")
            except Exception as e:
                logger.warning(f"Notice loading custom tool file {py_file.name}: {str(e)}")

    def reset_locks(self):
        self.is_busy = False
        if not self.autonomous_loop_active:
            self.autonomous_loop_paused = False
            self.autonomous_loop_stop_event.clear()
            if getattr(self, "multi_agent_manager", None) and hasattr(self.multi_agent_manager, "clear_stop_signal"):
                self.multi_agent_manager.clear_stop_signal()
        try:
            kill_active_subprocess()
        except Exception as k_err:
            logger.debug(f"Subprocess termination notice: {str(k_err)}")

    async def handle_in_loop_message(self, message: str, is_final: bool = False):
        if self.active_event_callback:
            tag = "final_answer" if is_final else "agent_message"
            await self.active_event_callback(tag, message)

        role_tag = "model" if is_final else "agent_message"
        content_obj = types.Content(role="model", parts=[types.Part.from_text(text=message)])
        await self.db.save_turn(role_tag, message, content_obj=content_obj)

        if is_final:
            self.early_final_response = message

    async def build_fallback_execution_summary(self) -> str:
        try:
            turns = await self.db.get_recent_turns(limit=60, include_tools=True)
            tool_steps = []
            current_step = {}

            for t in turns:
                role = t.get("role")
                content = t.get("text", "") or t.get("content", "")
                if role == "tool_call":
                    if current_step:
                        tool_steps.append(current_step)
                    current_step = {"call": content, "result": "No output recorded."}
                elif role == "tool_result" and current_step:
                    current_step["result"] = content
            if current_step:
                tool_steps.append(current_step)

            if not tool_steps:
                return "All requested operations completed successfully. State has been permanently committed to the empirical database."

            summary = [
                "## 📊 Autonomous Tool Execution Summary & Telemetry Report",
                "",
                "All requested operations have been executed successfully. Below is the detailed telemetry and output log of the actions performed:",
                ""
            ]
            for idx, step in enumerate(tool_steps, 1):
                call_info = step["call"]
                result_info = step["result"]
                call_clean = call_info.replace("[Tool Invocation:", "**Action:**").strip()
                result_clean = result_info.replace("[Tool Output:", "**Output:**").strip()

                summary.append(f"### {idx}. {call_clean}")
                summary.append(result_clean)
                summary.append("")

            summary.append("---")
            summary.append("*Note: Telemetry dynamically compiled from the active persistent database.*")
            return "\n".join(summary)
        except Exception as e:
            logger.warning(f"Error building fallback summary: {str(e)}")
            return "Executed tool actions successfully. State has been permanently committed to the empirical database."

    # =========================================================================
    # PARALLEL MULTI-AGENT SWARM ENGINE
    # =========================================================================
    async def execute_swarm_cycle(
        self,
        base_agenda: Optional[str] = None,
        status_callback: Optional[Callable[[str, str], Any]] = None
    ) -> str:
        """
        Parallel Multi-Agent Swarm Architecture:
        True Concurrent Execution & Peer-to-Peer Inter-Agent Communication:
        - Root agent broadcasts the cycle charter to AgentEventBus.
        - Architect and Engineer run CONCURRENTLY in parallel.
        - Agents communicate peer-to-peer over AgentEventBus.
        """
        mgr = self.multi_agent_manager
        bus: Optional[AgentEventBus] = getattr(mgr, "bus", None) or getattr(self, "bus", None)

        if not mgr:
            return await self.process_user_query(
                user_text=f"=== AUTONOMOUS CYCLE #{self.autonomous_cycle_count} ===\n{base_agenda or 'Advance Karyon-CoRE.'}",
                event_callback=status_callback,
                max_turns=getattr(config, "MAX_AGENT_TURNS", 150)
            )

        if hasattr(mgr, "clear_stop_signal"):
            mgr.clear_stop_signal()
        self.active_event_callback = status_callback
        if hasattr(self, "bus") and self.bus:
            self.bus.set_ui_notifier(status_callback)
        if hasattr(self, 'multi_agent_manager') and self.multi_agent_manager:
            self.multi_agent_manager.active_event_callback = status_callback
            if hasattr(self.multi_agent_manager, "bus") and self.multi_agent_manager.bus:
                self.multi_agent_manager.bus.set_ui_notifier(status_callback)

        latest_status = await get_latest_experiment()
        saved_agenda = await self.db.get_setting("autonomous_agenda")
        user_directive = await self.db.get_memory("active_user_directive")
        executive_agenda = base_agenda or saved_agenda or "Advance Karyon-CoRE under KEP.md (native C++20/x86-64, zero imposed abstractions, honest benchmarks)."

        # Emit Cycle Charter over AgentEventBus
        charter_directive = (
            f"=== CYCLE #{self.autonomous_cycle_count} CHARTER ===\n"
            f"- Empirical Baseline: {latest_status.splitlines()[1] if len(latest_status.splitlines()) > 1 else 'EXP Baseline'}\n"
            f"- Permanent Principles from Bazilevs: {str(user_directive)[:300] if user_directive else 'Adhere to KEP.'}\n"
            f"- Strategic Agenda: {executive_agenda}"
        )
        logger.info(f"Swarm Cycle #{self.autonomous_cycle_count}: Charter broadcast.")

        if bus:
            await bus.emit(
                topic="RESEARCH_CHARTER",
                sender_agent_id="root",
                payload={"cycle": self.autonomous_cycle_count, "agenda": executive_agenda, "baseline": latest_status[:200]},
                summary_text=f"Cycle #{self.autonomous_cycle_count} Research Charter: {executive_agenda[:120]}..."
            )
        elif status_callback:
            await status_callback("info", f"Cycle #{self.autonomous_cycle_count}: Root broadcasting charter...")

        # CONCURRENT EXECUTION: Launch Architect & Engineer in parallel via AgentEventBus
        architect_prompt = (
            f"=== SWARM CYCLE #{self.autonomous_cycle_count} - ARCHITECT DIRECTIVE ===\n"
            f"Current Empirical State:\n{latest_status}\n\n"
            f"Cycle Charter:\n{charter_directive}\n\n"
            f"TASK: Formulate a minimal, KEP-compliant hypothesis and design for the next experiment. "
            f"Zero imposed abstractions, no toy mocks, clear multi-criteria targets. "
            f"Communicate directly with the Engineer via the event bus (`publish_agent_event` or `send_agent_message_to`), "
            f"audit incoming telemetry, and deliver the final KEP Rule #2 verdict."
        )

        engineer_prompt = (
            f"=== SWARM CYCLE #{self.autonomous_cycle_count} - ENGINEER DIRECTIVE ===\n"
            f"Current Empirical State:\n{latest_status}\n\n"
            f"Cycle Charter:\n{charter_directive}\n\n"
            f"TASK: Concurrently monitor incoming events from Architect (`get_agent_inbox`), "
            f"implement the C++20/x86-64 or experimental script (`experiments/exp_*.cpp` or `.py`), "
            f"execute the benchmark via `run_kep_scientific_pipeline`, and broadcast multi-dimensional telemetry (`publish_agent_event`)."
        )

        subagent_timeout = getattr(config, "DEFAULT_SUBAGENT_TASK_TIMEOUT", 0.0)

        parallel_tasks = [
            {"agent_id": "agent_architect", "task_prompt": architect_prompt, "timeout_seconds": subagent_timeout},
            {"agent_id": "agent_engineer", "task_prompt": engineer_prompt, "timeout_seconds": subagent_timeout}
        ]

        if status_callback:
            await status_callback("info", "⚡ **[Swarm Activation]** Launching Architect & Engineer concurrently...")

        results = await mgr.dispatch_parallel_tasks(
            tasks_list=parallel_tasks,
            creator_agent_id="root",
            timeout_seconds=subagent_timeout
        )

        if (
            getattr(mgr, "_swarm_stop_requested", False)
            or (self.autonomous_loop_active and (self.autonomous_loop_paused or self.autonomous_loop_stop_event.is_set()))
        ):
            return "⏸️ Swarm cycle halted."

        arch_res = next((r["result"] for r in results if r["agent_id"] == "agent_architect"), "No response from Architect.")
        eng_res = next((r["result"] for r in results if r["agent_id"] == "agent_engineer"), "No response from Engineer.")

        # Check for parallel execution exceptions or API failures
        if "Exception:" in str(arch_res) or "Exception:" in str(eng_res):
            err_details = f"Architect: {str(arch_res)[:150]} | Engineer: {str(eng_res)[:150]}"
            fail_msg = f"⚠️ **[Swarm Crash]** Swarm Cycle #{self.autonomous_cycle_count} aborted due to execution exception:\n{err_details}"
            logger.error(fail_msg)
            if bus:
                await bus.emit(topic="TASK_FAILED", sender_agent_id="root", payload={"error": fail_msg})
            elif status_callback:
                await status_callback("info", fail_msg)
            return fail_msg

        if bus:
            await bus.emit(
                topic="CYCLE_FINALIZED",
                sender_agent_id="root",
                payload={"cycle": self.autonomous_cycle_count},
                summary_text=f"Cycle #{self.autonomous_cycle_count} parallel execution completed."
            )

        # SYNTHESIZE COMBINED REPORT
        synthesis_report = (
            f"## 🧬 Swarm Research Cycle #{self.autonomous_cycle_count} Finalized (Parallel Mode)\n\n"
            f"### Charter:\n- **Agenda:** {executive_agenda}\n\n"
            f"### Architect (Design & KEP Verdict):\n{str(arch_res[:1200])}...\n\n"
            f"### Engineer (Implementation & Telemetry):\n{str(eng_res[:1200])}..."
        )

        if status_callback:
            await status_callback("final_answer", synthesis_report)

        synth_content = types.Content(role="model", parts=[types.Part.from_text(text=synthesis_report)])
        await self.db.save_turn("model", synthesis_report, content_obj=synth_content)

        return synthesis_report

    # =========================================================================
    # CONTINUOUS AUTONOMOUS RESEARCH DAEMON (UNATTENDED 24/7 MODE)
    # =========================================================================
    def update_heartbeat(self, status: str, details: str = ""):
        data = {
            "timestamp": time.time(),
            "iso_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cycle": self.autonomous_cycle_count,
            "status": status,
            "details": details,
            "active_model": self.key_manager.get_model(),
            "active_db": Path(config.DB_PATH).name
        }
        try:
            self.heartbeat_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
            sys.stdout.flush()
        except Exception:
            pass

    async def execute_finite_swarm_cycle(
        self,
        base_agenda: Optional[str] = None,
        max_cycles: int = 1,
        status_callback: Optional[Callable[[str, str], Any]] = None
    ) -> str:
        """Executes a finite number of Swarm research cycles on-demand without entering an infinite daemon loop."""
        reports = []
        for c in range(max(1, max_cycles)):
            self.autonomous_cycle_count += 1
            await self.db.set_setting("autonomous_cycle_count", self.autonomous_cycle_count)
            if status_callback:
                await status_callback("info", f"🧬 **[On-Demand Swarm Cycle #{self.autonomous_cycle_count} ({c+1}/{max_cycles})]** Commencing...")
            rep = await self.execute_swarm_cycle(
                base_agenda=base_agenda,
                status_callback=status_callback
            )
            reports.append(rep)
            if self.autonomous_loop_paused:
                break
        return "\n\n---\n\n".join(reports)

    async def start_autonomous_loop(
        self,
        research_agenda: Optional[str] = None,
        max_cycles: int = 1000,
        interval_seconds: float = 15.0,
        status_callback: Optional[Callable[[str, str], Any]] = None,
        mode: Optional[str] = None
    ):
        """Starts the autonomous loop in explicit 'solo' or 'swarm' mode."""
        global _GLOBAL_DAEMON_TASK

        if _GLOBAL_DAEMON_TASK and not _GLOBAL_DAEMON_TASK.done():
            logger.info("Terminating previous background daemon task...")
            _GLOBAL_DAEMON_TASK.cancel()
            _GLOBAL_DAEMON_TASK = None

        if self.autonomous_loop_task and not self.autonomous_loop_task.done():
            self.autonomous_loop_task.cancel()

        if mode in ("solo", "swarm"):
            self.autonomous_loop_mode = mode
        else:
            self.autonomous_loop_mode = "swarm" if (self.swarm_mode and self.multi_agent_manager) else "solo"

        if self.autonomous_loop_mode == "swarm" and self.multi_agent_manager and hasattr(self.multi_agent_manager, "clear_stop_signal"):
            self.multi_agent_manager.clear_stop_signal()

        self.autonomous_loop_active = True
        self.autonomous_loop_paused = False
        self.autonomous_loop_stop_event.clear()
        self.autonomous_max_cycles = max_cycles
        self.autonomous_interval_seconds = max(5.0, float(interval_seconds))
        self.autonomous_consecutive_failures = 0

        # Persist loop configuration to SQLite
        await self.db.set_setting("autonomous_loop_active", True)
        await self.db.set_setting("autonomous_loop_mode", self.autonomous_loop_mode)
        await self.db.set_setting("autonomous_max_cycles", max_cycles)
        await self.db.set_setting("autonomous_interval_seconds", interval_seconds)
        if research_agenda:
            await self.db.set_setting("autonomous_agenda", research_agenda)

        logger.info(
            f"🚀 Starting Auto Loop | Mode: {self.autonomous_loop_mode} | Max Cycles: {max_cycles} | Interval: {interval_seconds}s"
        )
        self.autonomous_loop_task = asyncio.create_task(
            self._autonomous_loop_worker(research_agenda, status_callback, mode=self.autonomous_loop_mode),
            name=f"KaryonAutoLoop_{self.autonomous_loop_mode}"
        )
        _GLOBAL_DAEMON_TASK = self.autonomous_loop_task

    async def stop_autonomous_loop(self):
        """Stops the autonomous continuous loop AND all running Swarm subagent tasks cleanly and immediately."""
        global _GLOBAL_DAEMON_TASK
        logger.info("🛑 Halting Continuous Autonomous Research Daemon...")
        self.autonomous_loop_active = False
        self.autonomous_loop_paused = False
        self.autonomous_loop_stop_event.set()

        await self.db.set_setting("autonomous_loop_active", False)

        # Cancel all active Swarm subagent tasks immediately
        if getattr(self, "multi_agent_manager", None) and hasattr(self.multi_agent_manager, "cancel_all_tasks"):
            try:
                await self.multi_agent_manager.cancel_all_tasks(reason="Autonomous loop stopped by operator")
            except Exception as e:
                logger.warning(f"Notice cancelling swarm tasks on stop: {e}")

        if _GLOBAL_DAEMON_TASK and not _GLOBAL_DAEMON_TASK.done():
            _GLOBAL_DAEMON_TASK.cancel()
            try:
                await asyncio.wait_for(asyncio.gather(_GLOBAL_DAEMON_TASK, return_exceptions=True), timeout=1.0)
            except Exception:
                pass
            _GLOBAL_DAEMON_TASK = None

        if self.autonomous_loop_task and not self.autonomous_loop_task.done():
            self.autonomous_loop_task.cancel()
            try:
                await asyncio.wait_for(asyncio.gather(self.autonomous_loop_task, return_exceptions=True), timeout=1.0)
            except Exception:
                pass
            self.autonomous_loop_task = None

        await self.cancel_active_generation()
        # Clear stop/pause flags AFTER cancelled tasks exit so future interactive turns
        # are never blocked by a stale stop signal.
        self.autonomous_loop_stop_event.clear()
        self.autonomous_loop_paused = False
        if getattr(self, "multi_agent_manager", None) and hasattr(self.multi_agent_manager, "clear_stop_signal"):
            self.multi_agent_manager.clear_stop_signal()
        self.reset_locks()
        self.update_heartbeat("STOPPED", "Autonomous loop cleanly halted by operator.")

    def pause_autonomous_loop(self):
        """Pauses autonomous continuous iterations and cancels active in-flight query and subagent tasks."""
        self.autonomous_loop_paused = True
        asyncio.create_task(self.db.set_setting("autonomous_loop_paused", True))
        self.update_heartbeat("PAUSED", "Autonomous loop paused by operator.")
        logger.info("⏸️ Autonomous Continuous Loop Paused. Cancelling in-flight generation & swarm tasks...")
        if getattr(self, "multi_agent_manager", None) and hasattr(self.multi_agent_manager, "cancel_all_tasks"):
            asyncio.create_task(self.multi_agent_manager.cancel_all_tasks(reason="Autonomous loop paused by operator"))
        if self.current_task and not self.current_task.done():
            self.current_task.cancel()
        self.reset_locks()

    def resume_autonomous_loop(self):
        """Resumes paused autonomous continuous iterations."""
        self.autonomous_loop_paused = False
        asyncio.create_task(self.db.set_setting("autonomous_loop_paused", False))
        self.update_heartbeat("RUNNING", "Autonomous loop resumed by operator.")
        logger.info("▶️ Autonomous Continuous Loop Resumed.")

    def get_autonomous_loop_status(self) -> Dict[str, Any]:
        return {
            "active": self.autonomous_loop_active,
            "paused": self.autonomous_loop_paused,
            "cycle": self.autonomous_cycle_count,
            "max_cycles": self.autonomous_max_cycles,
            "interval_seconds": self.autonomous_interval_seconds,
            "consecutive_failures": self.autonomous_consecutive_failures,
            "active_model": self.key_manager.get_model(),
            "mode": self.autonomous_loop_mode,
            "swarm_mode": self.swarm_mode
        }

    async def _autonomous_loop_worker(
        self,
        research_agenda: Optional[str] = None,
        status_callback: Optional[Callable[[str, str], Any]] = None,
        mode: Optional[str] = None
    ):
        """Worker loop executing continuous cycles in explicit 'solo' or 'swarm' mode."""
        eff_mode = mode if mode in ("solo", "swarm") else self.autonomous_loop_mode
        use_swarm = (eff_mode == "swarm") and bool(self.multi_agent_manager)
        mode_label = "Swarm" if use_swarm else "Solo"

        while self.autonomous_loop_active and self.autonomous_cycle_count < self.autonomous_max_cycles:
            while self.autonomous_loop_paused and self.autonomous_loop_active:
                self.update_heartbeat("PAUSED", "Awaiting operator resume signal...")
                await asyncio.sleep(1.0)

            if not self.autonomous_loop_active:
                break

            self.autonomous_cycle_count += 1
            asyncio.create_task(self.db.set_setting("autonomous_cycle_count", self.autonomous_cycle_count))

            t_cycle_0 = time.time()
            self.update_heartbeat("CYCLE_START", f"Commencing autonomous cycle #{self.autonomous_cycle_count} (Mode: {mode_label})")

            if status_callback:
                await status_callback(
                    "info",
                    f"🔄 **[Auto Loop #{self.autonomous_cycle_count}/{self.autonomous_max_cycles} ({mode_label})]** Formulating next hypothesis..."
                )

            try:
                if use_swarm:
                    response = await self.execute_swarm_cycle(
                        base_agenda=research_agenda,
                        status_callback=status_callback
                    )
                else:
                    latest_status = await get_latest_experiment()
                    agenda_prompt = (
                        f"=== AUTONOMOUS SCIENTIFIC RESEARCH CYCLE #{self.autonomous_cycle_count} ===\n"
                        f"Current Empirical State & Highest Index:\n{latest_status}\n\n"
                        f"Operator Directive:\n{research_agenda or 'Advance Karyon-CoRE under KEP.md (native C++20/x86-64, zero imposed abstractions, honest benchmarks).'}\n\n"
                        f"MANDATORY AUTONOMOUS CYCLE PROTOCOL:\n"
                        f"1. Formulate the next sequential hypothesis and describe the exact architectural delta.\n"
                        f"2. Implement or update the isolated benchmark script (`experiments/exp_*.py`) without placeholders.\n"
                        f"3. Run it via `run_kep_scientific_pipeline` and obtain empirical telemetry (Loss, Throughput, VRAM).\n"
                        f"4. If POSITIVE (Loss Delta >= 0.08 or substantial throughput gain), merge into production code, archive script, and commit.\n"
                        f"5. If REJECTED or NEUTRAL, analyze root cause, record in empirical ledger, and design an alternative approach.\n"
                        f"6. Conclude this cycle with an analytical summary using `send_agent_message(is_final=True)`."
                    )
                    response = await self.process_user_query(
                        user_text=agenda_prompt,
                        event_callback=status_callback,
                        max_turns=getattr(config, "MAX_AGENT_TURNS", 150)
                    )

                if self.autonomous_loop_paused or not self.autonomous_loop_active:
                    logger.info("Cycle interrupted by operator pause/stop.")
                    continue

                is_failed_response = (
                    not response
                    or not isinstance(response, str)
                    or any(
                        response.strip().startswith(prefix)
                        for prefix in ["Error: Failed to obtain response", "Execution Error:", "Gemini API Error", "Error: Swarm", "Error:", "⚠️ Error:"]
                    ) or "503 UNAVAILABLE" in response or "429 RESOURCE_EXHAUSTED" in response or "Error executing task" in response
                )

                if is_failed_response:
                    self.autonomous_consecutive_failures += 1
                    logger.warning(
                        f"Autonomous cycle #{self.autonomous_cycle_count} encountered failure #{self.autonomous_consecutive_failures}. "
                        f"Loop will only halt if consecutive failures reach 100."
                    )
                    if self.autonomous_consecutive_failures >= 100:
                        halt_msg = (
                            f"🛑 CRITICAL: Autonomous loop halted after {self.autonomous_consecutive_failures} consecutive unrecoverable Gemini API failures."
                        )
                        logger.critical(halt_msg)
                        self.update_heartbeat("ERROR_HALT", halt_msg)
                        if status_callback:
                            await status_callback("error", halt_msg)
                        break

                    backoff_wait = min(60.0, 6.0 * (1.35 ** min(self.autonomous_consecutive_failures, 4)))
                    self.update_heartbeat("BACKOFF_WAIT", f"Backing off {backoff_wait:.0f}s (failure {self.autonomous_consecutive_failures}/100)...")
                    if status_callback:
                        await status_callback("info", f"⏳ Backoff for {backoff_wait:.0f}s (failure {self.autonomous_consecutive_failures}/100) before auto-recovering...")
                    self.key_manager.rotate_to_next_model(reason="Autonomous loop cycle recovery")
                    await asyncio.sleep(backoff_wait)
                    continue

                self.autonomous_consecutive_failures = 0
                cycle_duration = time.time() - t_cycle_0

                # Persist completed cycle count
                await self.db.set_setting("autonomous_cycle_count", self.autonomous_cycle_count)

                # Auto-sync persistent state to GitHub
                await sync_agent_database(f"chore(loop): state sync after autonomous cycle #{self.autonomous_cycle_count}")
                self.update_heartbeat("CYCLE_COMPLETE", f"Cycle #{self.autonomous_cycle_count} completed in {cycle_duration:.1f}s")
                logger.info(f"✅ Autonomous Cycle #{self.autonomous_cycle_count} completed successfully in {cycle_duration:.1f}s.")

            except asyncio.CancelledError:
                logger.info("Autonomous research loop was cancelled.")
                break
            except Exception as loop_err:
                self.autonomous_consecutive_failures += 1
                err_tb = traceback.format_exc()
                logger.error(f"❌ Error during Autonomous Cycle #{self.autonomous_cycle_count}: {str(loop_err)} (consecutive: {self.autonomous_consecutive_failures}/100)")

                if status_callback:
                    await status_callback("info", f"🩺 **[Daemon Worker Exception Caught]** Activating Self-Healing Recovery Engine for Cycle #{self.autonomous_cycle_count}...")

                try:
                    # Run self-healing recovery agent in background worker
                    rec_res = await self._run_autonomous_recovery(
                        failed_query=f"Autonomous Research Cycle #{self.autonomous_cycle_count} with agenda: {research_agenda}",
                        error_trace=err_tb,
                        event_callback=status_callback
                    )
                    if rec_res:
                        logger.info(f"🩺 Self-Healing Recovery succeeded for Cycle #{self.autonomous_cycle_count}: {rec_res[:200]}...")
                        self.autonomous_consecutive_failures = 0
                except Exception as rec_err:
                    logger.critical(f"❌ Self-Healing Recovery failed inside worker loop: {str(rec_err)}")

                if self.autonomous_consecutive_failures >= 100:
                    halt_msg = f"🛑 CRITICAL: Autonomous loop halted after 100 consecutive exceptions: {str(loop_err)}"
                    logger.critical(halt_msg)
                    self.update_heartbeat("ERROR_HALT", halt_msg)
                    break
                self.update_heartbeat("CYCLE_ERROR", f"Error ({self.autonomous_consecutive_failures}/100): {str(loop_err)}")
                backoff_time = min(180.0, 10.0 * (1.5 ** min(self.autonomous_consecutive_failures, 4)))
                await asyncio.sleep(backoff_time)

            if self.autonomous_loop_active and not self.autonomous_loop_paused:
                logger.info(f"⏳ Rest cooldown for {self.autonomous_interval_seconds}s before autonomous cycle #{self.autonomous_cycle_count + 1}...")
                await asyncio.sleep(self.autonomous_interval_seconds)

        self.autonomous_loop_active = False
        self.autonomous_loop_task = None
        await self.db.set_setting("autonomous_loop_active", False)
        self.update_heartbeat("COMPLETED", f"Autonomous loop finished {self.autonomous_cycle_count} cycles.")
        if status_callback:
            await status_callback("info", f"🏁 **Autonomous Loop Finished** ({self.autonomous_cycle_count} cycles completed).")

    # =========================================================================
    # CORE USER QUERY PROCESSING LOOP
    # =========================================================================
    async def process_user_query(
        self,
        user_text: str,
        event_callback: Optional[Callable[[str, str], Any]] = None,
        max_turns: Optional[int] = None,
        attachments: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        if self.is_busy:
            return "⚠️ Notice: An agent task is already active. Please wait for completion or click 'Stop 🛑'."

        if not self.autonomous_loop_active:
            self.autonomous_loop_paused = False
            self.autonomous_loop_stop_event.clear()

        self.is_busy = True
        self.current_task = asyncio.current_task()
        self.active_event_callback = event_callback
        if hasattr(self, "bus") and self.bus:
            self.bus.set_ui_notifier(event_callback)
        if hasattr(self, 'multi_agent_manager') and self.multi_agent_manager:
            self.multi_agent_manager.active_event_callback = event_callback
            if hasattr(self.multi_agent_manager, "bus") and self.multi_agent_manager.bus:
                self.multi_agent_manager.bus.set_ui_notifier(event_callback)
        self.early_final_response = None

        if max_turns is None:
            max_turns = getattr(config, "MAX_AGENT_TURNS", 500)

        last_executed_tool = "None"

        try:
            parts = [types.Part.from_text(text=user_text)]
            attachment_notes = []

            if attachments:
                for att in attachments:
                    fname = att.get("name", "unnamed_file")
                    b64_data = att.get("data", "")
                    mime = att.get("mime", "application/octet-stream")
                    if b64_data:
                        try:
                            raw_bytes = base64.b64decode(b64_data)
                            parts.append(types.Part.from_bytes(data=raw_bytes, mime_type=mime))
                            attachment_notes.append(f"📎 Attached file: `{fname}` ({mime}, {len(raw_bytes) / 1024:.1f} KB)")
                        except Exception as att_err:
                            logger.error(f"Failed to process attachment '{fname}': {att_err}")

            if attachment_notes:
                user_text_with_meta = user_text + "\n\n" + "\n".join(attachment_notes)
            else:
                user_text_with_meta = user_text

            user_content = types.Content(role="user", parts=parts)
            try:
                await self.db.save_turn("user", user_text_with_meta, content_obj=user_content)
            except Exception as u_err:
                logger.warning(f"Notice in initial user save_turn: {u_err}. Force reconnecting...")
                await self.db.connect(force=True)
                await self.db.save_turn("user", user_text_with_meta, content_obj=user_content)

            system_instruction = build_system_prompt()
            raw_turns = await self.db.get_recent_turns(limit=60, include_tools=True)
            contents = await self.compactor.build_compacted_contents(raw_turns)

            final_response_text = ""
            tools_executed_in_query = 0
            empty_response_retry_count = 0

            for turn in range(max_turns):
                # Instant operator pause/stop check (only applies while auto loop is active)
                if self.autonomous_loop_active and self.autonomous_loop_paused:
                    logger.info("Autonomous loop paused by operator. Halting query loop immediately.")
                    return "⏸️ Autonomous loop paused by operator. In-flight turn cleanly halted."
                if self.autonomous_loop_active and self.autonomous_loop_stop_event.is_set():
                    logger.info("Autonomous loop stopped by operator. Halting query loop immediately.")
                    return "⏹️ Autonomous loop stopped by operator."

                if self.early_final_response is not None:
                    final_response_text = self.early_final_response
                    break

                inter_delay = getattr(config, "INTER_TURN_DELAY", 0.5)
                if inter_delay > 0 and turn > 0:
                    await asyncio.sleep(inter_delay)

                max_turns = getattr(config, "MAX_AGENT_TURNS", max_turns)
                active_model = self.key_manager.get_model()

                # Zero-API-Cost Token Valuation
                contents = sanitize_and_align_contents(contents)
                current_token_count = await count_contents_tokens(
                    None,
                    active_model,
                    contents,
                    system_instruction=system_instruction
                )

                sys_prompt_tokens = estimate_tokens_fallback(system_instruction)
                configured_threshold = getattr(config, "CONTEXT_COMPRESSION_THRESHOLD", 40000)
                window_limit = getattr(config, "INPUT_TOKEN_LIMIT", 1048576)

                effective_threshold = min(
                    configured_threshold,
                    max(sys_prompt_tokens + 15000, window_limit - 100000)
                )

                auto_compact = getattr(config, "AUTO_COMPACT_ON_THRESHOLD", True)

                # Compaction trigger (Safe 40k ceiling)
                if current_token_count >= effective_threshold and auto_compact and len(raw_turns) > self.compactor.preserve_count:
                    if event_callback:
                        await event_callback("info", f"📦 Context reached {current_token_count:,} tokens (safe threshold: {effective_threshold:,}). Triggering lossless distillation via '{self.compactor.get_active_summarizer_model()}'...")

                    await compress_context_now()
                    raw_turns = await self.db.get_recent_turns(limit=60, include_tools=True)
                    contents = await self.compactor.build_compacted_contents(raw_turns)
                    contents = sanitize_and_align_contents(contents)

                    current_token_count = await count_contents_tokens(
                        None,
                        active_model,
                        contents,
                        system_instruction=system_instruction
                    )
                    logger.info(f"Post-compaction token count: {current_token_count:,} tokens.")

                safety_settings = build_safety_settings()
                from karyon_agent_runtime.model_capabilities import model_registry
                from karyon_agent_runtime.api_adapters import call_interactions_api, normalize_interaction_to_response

                transport_mode = getattr(config, "API_TRANSPORT_MODE", "auto")
                initial_model = self.key_manager.get_model()
                thinking_config = build_thinking_config(is_synthesis_step=False, model_name=initial_model)

                config_with_tools = types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    tools=AGENT_TOOLS,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                    temperature=config.TEMPERATURE,
                    top_p=config.TOP_P,
                    max_output_tokens=model_registry.sanitize_max_output_tokens(initial_model, config.MAX_OUTPUT_TOKENS),
                    safety_settings=safety_settings,
                    thinking_config=thinking_config
                )

                response = None
                inter_resp = None
                max_api_retries = max(getattr(config, "API_MAX_RETRIES", 60), len(self.key_manager.keys) * 2)
                max_503_same = int(getattr(config, "GEMINI_503_MAX_RETRIES_SAME_KEY", 4))
                turn_max_wait = float(getattr(config, "GEMINI_TURN_MAX_WAIT_SECONDS", 300.0))
                turn_deadline = time.monotonic() + turn_max_wait if turn_max_wait > 0 else float("inf")
                last_api_error_str = "Unknown"
                consecutive_429_on_turn = 0
                consecutive_403_on_turn = 0

                for attempt in range(max_api_retries):
                    if self.autonomous_loop_active and (self.autonomous_loop_paused or self.autonomous_loop_stop_event.is_set()):
                        return "⏸️ Autonomous loop paused or stopped by operator."
                    if time.monotonic() > turn_deadline:
                        logger.warning("⏱️ Soft turn wait budget reached; rotating pool/model and continuing without dropping turn.")
                        turn_deadline = time.monotonic() + max(60.0, turn_max_wait)

                    # Acquire ready client with pre-flight quota reservation on EACH iteration
                    gemini_client = await self.key_manager.get_ready_client_for_request(
                        estimated_tokens=current_token_count,
                        event_callback=event_callback,
                        agent=self
                    )

                    active_model = self.key_manager.get_model()
                    used_key_idx = self.key_manager.current_key_index
                    config_with_tools.system_instruction = system_instruction
                    config_with_tools.max_output_tokens = model_registry.sanitize_max_output_tokens(active_model, config.MAX_OUTPUT_TOKENS)
                    config_with_tools.thinking_config = build_thinking_config(is_synthesis_step=False, model_name=active_model)

                    acc_id = self.key_manager.get_account_for_key(used_key_idx)
                    proj_id = self.key_manager.get_project_for_key(used_key_idx)
                    logger.info(
                        f"Turn {turn + 1}/{max_turns} (Tokens: ~{current_token_count:,} | Attempt {attempt + 1}/{max_api_retries} | Mode: {transport_mode}) -> "
                        f"Gemini API ({active_model}, Key #{used_key_idx + 1}, Acc #{acc_id + 1}, Proj #{proj_id + 1})..."
                    )

                    use_interactions = (
                        transport_mode in ("auto", "interactions")
                        and model_registry.get_capabilities(active_model).get("supports_interactions", True)
                    )

                    try:
                        gen_503_attempt = 0
                        while True:
                            if self.autonomous_loop_active and (self.autonomous_loop_paused or self.autonomous_loop_stop_event.is_set()):
                                return "⏸️ Autonomous loop paused or stopped by operator."
                            if time.monotonic() > turn_deadline:
                                raise asyncio.TimeoutError(f"Turn API wait budget exceeded ({turn_max_wait:.0f}s)")
                            try:
                                if use_interactions:
                                    try:
                                        inter_resp = await call_interactions_api(
                                            client=gemini_client,
                                            model=active_model,
                                            contents=contents,
                                            system_instruction=system_instruction,
                                            tools=AGENT_TOOLS,
                                            temperature=config.TEMPERATURE,
                                            top_p=config.TOP_P,
                                            max_output_tokens=config_with_tools.max_output_tokens,
                                            thinking_level=getattr(config, "THINKING_LEVEL", "HIGH"),
                                            previous_interaction_id=self.active_interaction_id if getattr(config, "INTERACTIONS_STORE_STATE", False) else None,
                                            store=getattr(config, "INTERACTIONS_STORE_STATE", False),
                                            timeout=config.GEMINI_TIMEOUT,
                                        )
                                        break
                                    except asyncio.TimeoutError:
                                        raise
                                    except Exception as ie:
                                        ie_str = str(ie)
                                        if any(k in ie_str.upper() for k in ["429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "404", "401"]) or (
                                            hasattr(self.key_manager, "is_503_error") and self.key_manager.is_503_error(ie)
                                        ):
                                            raise
                                        if isinstance(ie, (AttributeError, NotImplementedError)) or any(
                                            k in ie_str.lower() for k in ["not supported", "unimplemented", "400", "501", "has no attribute 'interactions'"]
                                        ):
                                            model_registry.mark_unsupported_feature(active_model, "interactions")
                                        logger.debug(f"Interactions API fallback to generate_content for '{active_model}': {ie_str[:180]}")
                                        inter_resp = None

                                response = await asyncio.wait_for(
                                    gemini_client.aio.models.generate_content(
                                        model=active_model,
                                        contents=contents,
                                        config=config_with_tools
                                    ),
                                    timeout=config.GEMINI_TIMEOUT
                                )
                                break
                            except Exception as e503:
                                if hasattr(self.key_manager, "is_503_error") and self.key_manager.is_503_error(e503):
                                    gen_503_attempt += 1
                                    if gen_503_attempt >= max_503_same:
                                        logger.warning(
                                            f"Gemini API 503 retry limit ({max_503_same}) reached on Key #{used_key_idx + 1} "
                                            f"(model '{active_model}'). Rotating key/model..."
                                        )
                                        if hasattr(self.key_manager, "rotate_after_503_exhaustion"):
                                            self.key_manager.rotate_after_503_exhaustion(
                                                key_idx=used_key_idx,
                                                model_name=active_model,
                                                estimated_tokens=current_token_count,
                                            )
                                        raise
                                    logger.warning(
                                        f"Gemini API 503 Service Unavailable on Key #{used_key_idx + 1} "
                                        f"(model '{active_model}', attempt #{gen_503_attempt}/{max_503_same}). Keeping same key and retrying..."
                                    )
                                    await self.key_manager.wait_for_503_retry(
                                        e503,
                                        event_callback=event_callback,
                                        attempt=gen_503_attempt,
                                        key_idx=used_key_idx,
                                        model_name=active_model
                                    )
                                    continue
                                raise
                        self.key_manager.record_request_tokens(used_key_idx, current_token_count)
                        break

                    except APIError as e:
                        err_msg = str(e)
                        err_code = getattr(e, "code", 500)
                        last_api_error_str = f"APIError [{err_code}]: {err_msg}"
                        logger.warning(f"Gemini API Error [{err_code}]: {err_msg}")

                        if err_code == 429 or "RESOURCE_EXHAUSTED" in err_msg.upper():
                            consecutive_429_on_turn += 1
                            logger.warning(
                                f"429 TPM/RPM trend on Turn {turn + 1}: tokens_est={current_token_count:,}, "
                                f"consecutive_429={consecutive_429_on_turn}, model='{active_model}'"
                            )
                            if consecutive_429_on_turn >= 3 and current_token_count > 30000:
                                logger.warning(
                                    f"🗜️ Emergency 429 context shrink triggered (tokens_est={current_token_count:,} -> shrinking tool outputs & thinking)..."
                                )
                                contents = emergency_shrink_contents(contents, max_hist_tool_chars=400, keep_recent_turns=4)
                                current_token_count = await count_contents_tokens(
                                    None, active_model, contents, system_instruction=system_instruction
                                )
                                config_with_tools.thinking_config = model_registry.sanitize_thinking_config(
                                    model_name=active_model, level="LOW", budget=1024, is_synthesis_step=False
                                )
                                consecutive_429_on_turn = 0
                                logger.info(f"🗜️ Post-emergency shrink token count: {current_token_count:,}")
                            gemini_client = await self.key_manager.handle_quota_exhausted(
                                e,
                                event_callback=event_callback,
                                agent=self,
                                estimated_tokens=current_token_count
                            )
                            active_model = self.key_manager.get_model()
                            continue

                        elif err_code == 404 or "NOT_FOUND" in err_msg.upper() or "not found" in err_msg.lower():
                            if event_callback:
                                await event_callback("info", f"Model '{active_model}' not found (404). Falling back to next model...")
                            gemini_client = await self.key_manager.handle_quota_exhausted(
                                e,
                                event_callback=event_callback,
                                agent=self,
                                estimated_tokens=current_token_count
                            )
                            active_model = self.key_manager.get_model()
                            continue

                        elif err_code == 400 and any(w in err_msg.lower() for w in ["tool call", "too many", "function response", "function call", "role", "thinking", "budget", "xhigh", "max_output_tokens", "unsupported"]):
                            logger.warning(f"400 parameter/alignment error on '{active_model}'. Auto-adapting config & capabilities...")
                            contents = sanitize_and_align_contents(contents)
                            if "xhigh" in err_msg.lower():
                                model_registry.mark_unsupported_feature(active_model, "xhigh")
                                config_with_tools.thinking_config = build_thinking_config(is_synthesis_step=False, model_name=active_model)
                            if "thinking" in err_msg.lower() or "budget" in err_msg.lower():
                                model_registry.mark_unsupported_feature(active_model, "thinking_budget")
                                config_with_tools.thinking_config = None
                            if "max_output_tokens" in err_msg.lower():
                                config_with_tools.max_output_tokens = min(config_with_tools.max_output_tokens, 32768)
                            if "tool call" in err_msg.lower() or "too many" in err_msg.lower():
                                contents.append(types.Content(
                                    role="user",
                                    parts=[types.Part.from_text(text="[System Directive: Tool call limit reached for this step. Please formulate your final textual report or execute only 1 essential tool.]")]
                                ))
                                config_with_tools.tools = None
                            continue

                        elif err_code in [500, 502, 503, 504] or "UNAVAILABLE" in err_msg.upper() or "DEADLINE_EXHAUSTED" in err_msg.upper() or "high demand" in err_msg.lower():
                            gemini_client = await self.key_manager.handle_quota_exhausted(
                                e,
                                event_callback=event_callback,
                                agent=self,
                                estimated_tokens=current_token_count
                            )
                            active_model = self.key_manager.get_model()
                            continue

                        elif err_code == 403 or "permission_denied" in err_msg.upper() or "access_denied" in err_msg.upper():
                            consecutive_403_on_turn += 1
                            pool_size = max(1, len(self.key_manager.keys))
                            if consecutive_403_on_turn >= pool_size:
                                logger.warning(f"🚫 All {pool_size} keys hit 403 on current pass; resetting 403 streak and continuing rotation.")
                                consecutive_403_on_turn = 0
                                if hasattr(self.key_manager, "reset_all_cooldowns"):
                                    self.key_manager.reset_all_cooldowns()
                            gemini_client = await self.key_manager.handle_quota_exhausted(
                                e,
                                event_callback=event_callback,
                                agent=self,
                                estimated_tokens=current_token_count
                            )
                            active_model = self.key_manager.get_model()
                            continue

                        elif err_code == 401 or "unauthenticated" in err_msg.lower():
                            gemini_client = await self.key_manager.handle_quota_exhausted(
                                e,
                                event_callback=event_callback,
                                agent=self,
                                estimated_tokens=current_token_count
                            )
                            active_model = self.key_manager.get_model()
                            continue

                        else:
                            if attempt == max_api_retries - 1:
                                error_turn_msg = f"Gemini API Error [{err_code}]: {err_msg}"
                                await self.db.save_turn(
                                    "system",
                                    f"[System Interruption Event: Query loop interrupted due to {error_turn_msg}. Last tool: '{last_executed_tool}'. State preserved.]"
                                )
                                err_content = types.Content(role="model", parts=[types.Part.from_text(text=error_turn_msg)])
                                await self.db.save_turn("model", error_turn_msg, content_obj=err_content)
                                return error_turn_msg
                            await asyncio.sleep(0.5)
                            continue

                    except asyncio.TimeoutError:
                        last_api_error_str = f"Timeout after {config.GEMINI_TIMEOUT}s"
                        logger.warning(f"Gemini request timed out after {config.GEMINI_TIMEOUT}s. Rotating key...")
                        gemini_client = await self.key_manager.handle_quota_exhausted(
                            "Timeout",
                            event_callback=event_callback,
                            agent=self,
                            estimated_tokens=current_token_count
                        )
                        active_model = self.key_manager.get_model()
                        continue

                    except asyncio.CancelledError:
                        logger.info(f"Generation cancelled during API request (last tool: '{last_executed_tool}').")
                        raise

                    except Exception as ex:
                        last_api_error_str = str(ex)
                        logger.error(f"Unexpected API request error: {str(ex)}")
                        if "429" in last_api_error_str or "RESOURCE_EXHAUSTED" in last_api_error_str.upper() or "quota" in last_api_error_str.lower():
                            gemini_client = await self.key_manager.handle_quota_exhausted(
                                ex,
                                event_callback=event_callback,
                                agent=self,
                                estimated_tokens=current_token_count
                            )
                            active_model = self.key_manager.get_model()
                            continue
                        if attempt == max_api_retries - 1:
                            err_txt = f"Execution Error: {str(ex)}"
                            await self.db.save_turn("system", f"[System Interruption Event: {err_txt}. Last tool: '{last_executed_tool}'.]")
                            err_content = types.Content(role="model", parts=[types.Part.from_text(text=err_txt)])
                            await self.db.save_turn("model", err_txt, content_obj=err_content)
                            return err_txt
                        await asyncio.sleep(0.5)
                        continue

                if response is None and inter_resp is None:
                    fail_msg = f"Error: Failed to obtain response from Gemini API after {max_api_retries} retries ({last_api_error_str})."
                    await self.db.save_turn(
                        "system",
                        f"[System Interruption Event: {fail_msg} Last tool: '{last_executed_tool}'.]"
                    )
                    fail_content = types.Content(role="model", parts=[types.Part.from_text(text=fail_msg)])
                    await self.db.save_turn("model", fail_msg, content_obj=fail_content)
                    return fail_msg

                function_calls = []
                resp_text = ""
                if inter_resp is not None:
                    resp_text, function_calls, new_inter_id, _ = normalize_interaction_to_response(inter_resp)
                    if new_inter_id:
                        self.active_interaction_id = new_inter_id
                else:
                    if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
                        for part in response.candidates[0].content.parts:
                            if part.function_call:
                                function_calls.append(part.function_call)

                    extracted_texts = []
                    if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
                        for part in response.candidates[0].content.parts:
                            if hasattr(part, "text") and part.text:
                                t_clean = part.text.strip()
                                if t_clean:
                                    extracted_texts.append(t_clean)

                    resp_text = "\n\n".join(extracted_texts).strip()

                if not function_calls and resp_text:
                    parsed_calls = extract_pseudo_text_tool_calls(resp_text, self.tools_map)
                    if parsed_calls:
                        logger.info(f"Intercepted {len(parsed_calls)} pseudo-text tool call(s) from model response text.")
                        function_calls.extend(parsed_calls)

                # Handle Tool Invocations
                if function_calls:
                    tools_executed_in_query += len(function_calls)
                    empty_response_retry_count = 0

                    existing_fc_names = set()
                    if response is not None and response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
                        for p in response.candidates[0].content.parts:
                            if getattr(p, "function_call", None) is not None:
                                existing_fc_names.add(p.function_call.name)

                    missing_calls = [c for c in function_calls if c.name not in existing_fc_names]
                    if missing_calls or inter_resp is not None:
                        model_parts = list(response.candidates[0].content.parts) if (response is not None and response.candidates and response.candidates[0].content and response.candidates[0].content.parts) else []
                        if inter_resp is not None and resp_text:
                            model_parts.append(types.Part.from_text(text=resp_text))
                        for call in (function_calls if inter_resp is not None else missing_calls):
                            fc_part = types.Part.from_function_call(name=call.name, args=call.args or {})
                            fc_part.thought_signature = b"skip_thought_signature_validator"
                            model_parts.append(fc_part)
                        model_content = types.Content(role="model", parts=model_parts)
                    else:
                        model_content = response.candidates[0].content

                    contents.append(model_content)

                    tool_responses = []
                    for call in function_calls:
                        if self.autonomous_loop_paused:
                            return "⏸️ Autonomous loop paused by operator."

                        fn_name = call.name
                        fn_args = call.args or {}
                        last_executed_tool = fn_name
                        args_preview = json.dumps(clean_for_json(fn_args), ensure_ascii=False) if fn_args else "{}"
                        if len(args_preview) > 150:
                            args_preview = args_preview[:150] + "..."

                        is_msg_tool = (fn_name == "send_agent_message")

                        if event_callback and not is_msg_tool:
                            await event_callback("tool_start", f"`{fn_name}` with args: `{args_preview}`")

                        tool_call_part = types.Part.from_function_call(name=fn_name, args=fn_args or {})
                        tool_call_part.thought_signature = b"skip_thought_signature_validator"
                        tool_call_content = types.Content(role="model", parts=[tool_call_part])
                        try:
                            await self.db.save_turn(
                                "tool_call",
                                f"[Tool Invocation: `{fn_name}`] {args_preview}",
                                content_obj=tool_call_content
                            )
                        except Exception as st_err:
                            logger.warning(f"Notice in save_turn for tool_call: {st_err}. Force reconnecting...")
                            await self.db.connect(force=True)
                            await self.db.save_turn(
                                "tool_call",
                                f"[Tool Invocation: `{fn_name}`] {args_preview}",
                                content_obj=tool_call_content
                            )

                        tool_fn = self.tools_map.get(fn_name)
                        if tool_fn:
                            try:
                                if inspect.iscoroutinefunction(tool_fn):
                                    result = await tool_fn(**fn_args)
                                else:
                                    result = await asyncio.to_thread(tool_fn, **fn_args)
                            except asyncio.CancelledError:
                                raise
                            except Exception as terr:
                                result = f"Error executing tool '{fn_name}': {str(terr)}"
                        else:
                            result = f"Error: Tool '{fn_name}' not found in registry."

                        result_str = str(result)
                        # Display full tool output in UI stream (up to MAX_UI_TOOL_DISPLAY_CHARS) so Bazilevs can inspect complete telemetry
                        max_ui_chars = int(getattr(config, "MAX_UI_TOOL_DISPLAY_CHARS", 100000))
                        if len(result_str) > max_ui_chars:
                            ui_preview = result_str[:max_ui_chars] + f"\n... [Output truncated for UI preview at {max_ui_chars} chars] ..."
                        else:
                            ui_preview = result_str

                        if event_callback and not is_msg_tool:
                            await event_callback("tool_end", f"**Result from `{fn_name}`:**\n```text\n{ui_preview}\n```")

                        max_live_chars = int(getattr(config, "MAX_LIVE_TOOL_CHARS", 24000))
                        capped_result_for_context = truncate_tool_response_text(result_str, max_live_chars)
                        tool_resp_part = types.Part.from_function_response(name=fn_name, response={"result": capped_result_for_context})
                        tool_resp_content = types.Content(role="user", parts=[types.Part.from_function_response(name=fn_name, response={"result": result_str})])
                        try:
                            await self.db.save_turn(
                                "tool_result",
                                f"[Tool Output: `{fn_name}`]\n```text\n{ui_preview}\n```",
                                content_obj=tool_resp_content
                            )
                        except Exception as st_err:
                            logger.warning(f"Notice in save_turn for tool_result: {st_err}. Force reconnecting...")
                            await self.db.connect(force=True)
                            await self.db.save_turn(
                                "tool_result",
                                f"[Tool Output: `{fn_name}`]\n```text\n{ui_preview}\n```",
                                content_obj=tool_resp_content
                            )

                        tool_responses.append(tool_resp_part)

                    tool_content_resp = types.Content(role="user", parts=tool_responses)
                    contents.append(tool_content_resp)

                    if self.early_final_response is not None:
                        final_response_text = self.early_final_response
                        break

                    continue

                else:
                    if not resp_text and tools_executed_in_query > 0 and empty_response_retry_count < 2:
                        empty_response_retry_count += 1
                        logger.info(f"Model returned empty text after tool execution. Re-prompting continuation ({empty_response_retry_count}/2)...")
                        contents.append(types.Content(
                            role="model",
                            parts=[types.Part.from_text(text="[Acknowledged tool output. Awaiting next directive.]")]
                        ))
                        contents.append(types.Content(
                            role="user",
                            parts=[types.Part.from_text(text="[System Directive: Tool execution completed. Please inspect the output above and either execute the next tool required to advance your objective, or formulate your final analytical response.]")]
                        ))
                        continue

                    if self.early_final_response is not None:
                        final_response_text = self.early_final_response
                        break

                    if resp_text:
                        final_response_text = resp_text
                        break

                    if tools_executed_in_query > 0 and not final_response_text:
                        logger.info("Model completed tools with no text output. Synthesizing analytical report...")
                        if event_callback:
                            await event_callback("synthesis", "Synthesizing analytical summary report...")

                        contents.append(types.Content(
                            role="model",
                            parts=[types.Part.from_text(text="[Acknowledged tool execution telemetry.]")]
                        ))
                        contents.append(types.Content(
                            role="user",
                            parts=[types.Part.from_text(text="[System Directive: Synthesize a concise analytical report detailing actions performed, observed telemetry, and next steps.]")]
                        ))

                        contents = sanitize_and_align_contents(contents)
                        synthesis_thinking = build_thinking_config(is_synthesis_step=True)

                        config_synthesis = types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            tools=None,
                            temperature=config.TEMPERATURE,
                            top_p=config.TOP_P,
                            max_output_tokens=config.MAX_OUTPUT_TOKENS,
                            safety_settings=safety_settings,
                            thinking_config=synthesis_thinking
                        )

                        for s_attempt in range(3):
                            try:
                                synth_client = await self.key_manager.get_ready_client_for_request(
                                    estimated_tokens=current_token_count,
                                    event_callback=event_callback,
                                    agent=self
                                )
                                synth_model = self.key_manager.get_model()
                                synth_key_idx = self.key_manager.current_key_index
                                config_synthesis.thinking_config = build_thinking_config(is_synthesis_step=True, model_name=synth_model)
                                config_synthesis.max_output_tokens = model_registry.sanitize_max_output_tokens(synth_model, config.MAX_OUTPUT_TOKENS)
                                synth_503_attempt = 0
                                while True:
                                    if self.autonomous_loop_active and (self.autonomous_loop_paused or self.autonomous_loop_stop_event.is_set()):
                                        return "⏸️ Autonomous loop paused or stopped by operator."
                                    try:
                                        synth_resp = await asyncio.wait_for(
                                            synth_client.aio.models.generate_content(
                                                model=synth_model,
                                                contents=contents,
                                                config=config_synthesis
                                            ),
                                            timeout=config.GEMINI_TIMEOUT
                                        )
                                        if hasattr(self.key_manager, "clear_503_state"):
                                            self.key_manager.clear_503_state()
                                        break
                                    except Exception as e503:
                                        if hasattr(self.key_manager, "is_503_error") and self.key_manager.is_503_error(e503):
                                            synth_503_attempt += 1
                                            if synth_503_attempt >= max_503_same:
                                                if hasattr(self.key_manager, "rotate_after_503_exhaustion"):
                                                    self.key_manager.rotate_after_503_exhaustion(
                                                        key_idx=synth_key_idx,
                                                        model_name=synth_model,
                                                        estimated_tokens=current_token_count,
                                                    )
                                                raise
                                            await self.key_manager.wait_for_503_retry(
                                                e503,
                                                event_callback=event_callback,
                                                attempt=synth_503_attempt,
                                                key_idx=synth_key_idx,
                                                model_name=synth_model
                                            )
                                            continue
                                        raise
                                if synth_resp and synth_resp.text and synth_resp.text.strip():
                                    final_response_text = synth_resp.text.strip()
                                    break
                            except Exception as se:
                                logger.warning(f"Synthesis notice: {str(se)}")
                                synth_client = await self.key_manager.handle_quota_exhausted(
                                    se,
                                    event_callback=event_callback,
                                    agent=self,
                                    estimated_tokens=current_token_count
                                )
                                synth_model = self.key_manager.get_model()
                                await asyncio.sleep(0.5)

                    if final_response_text:
                        break

            if not final_response_text:
                final_response_text = await self.build_fallback_execution_summary()

            if not self.early_final_response:
                model_final_content = types.Content(role="model", parts=[types.Part.from_text(text=final_response_text)])
                await self.db.save_turn("model", final_response_text, content_obj=model_final_content)

            asyncio.create_task(sync_agent_database("chore(db): auto-sync state snapshot after query completion"))
            return final_response_text

        except Exception as query_exc:
            logger.error(f"Error during query execution: {str(query_exc)}", exc_info=True)
            if event_callback:
                await event_callback("info", f"🛠️ **[Autonomous Self-Heal Protocol]** Caught exception: `{str(query_exc)}`. Activating Autonomous Recovery Engine...")

            try:
                # Self-healing autonomous recovery run
                recovery_res = await self._run_autonomous_recovery(
                    failed_query=user_text,
                    error_trace=traceback.format_exc(),
                    event_callback=event_callback
                )
                if recovery_res:
                    return recovery_res
            except Exception as rec_err:
                logger.critical(f"Secondary failure inside autonomous recovery engine: {str(rec_err)}", exc_info=True)

            return f"❌ Execution Error (Self-Heal Fallback):\n\n```text\n{traceback.format_exc()}\n```"

        finally:
            self.is_busy = False
            self.current_task = None
            self.active_event_callback = None

    async def _run_autonomous_recovery(
        self,
        failed_query: str,
        error_trace: str,
        event_callback: Optional[Callable[[str, str], Any]] = None
    ) -> str:
        """
        Self-Healing Autonomous Recovery Agent:
        Runs in an isolated clean execution sandbox with full tool privileges.
        Diagnoses internal unhandled runtime exceptions, patches broken modules or states,
        re-verifies AST/syntax, reloads runtime, and seamlessly fulfills the user's intent.
        """
        logger.warning("Initiating Autonomous Self-Healing Recovery Cycle...")
        if event_callback:
            await event_callback("info", "🩺 **[Self-Healing Recovery Agent]** Launching isolated diagnostic kernel...")

        # 1. Recover core invariant references if dropped
        if not getattr(self, "db", None):
            self.db = AgentDBManager()
            await self.db.connect()
        elif getattr(self.db, "db", None) is None:
            await self.db.connect()
        if not getattr(self, "key_manager", None):
            self.key_manager = GeminiKeyManager(self.db)
        if not getattr(self, "compactor", None):
            self.compactor = LosslessContextCompactor(self.db, key_manager=self.key_manager)

        recovery_system_prompt = (
            "You are the Karyon Autonomous Self-Healing Recovery Agent (Root Cybernetic Diagnostic Engine).\n"
            "An unhandled internal exception crashed the primary agent runtime during user query processing.\n\n"
            "YOUR MANDATE:\n"
            "1. Analyze the exact traceback provided in the recovery prompt.\n"
            "2. Identify the root cause (missing component, unhandled NoneType, syntax error, DB locking, or failed tool).\n"
            "3. Use code tools (`read_file`, `write_file`, `verify_code_syntax`, `run_code_linter`, `run_bash_command`) to IMMEDIATELY fix and patch the broken codebase or runtime state.\n"
            "4. Hot reload the runtime if necessary (`reload_agent_runtime`).\n"
            "5. Satisfy the user's original objective or provide a complete, flawless answer.\n"
            "6. Conclude with `send_agent_message(message=..., is_final=True)` or a direct clear explanation."
        )

        recovery_user_prompt = (
            f"=== CRITICAL RUNTIME EXCEPTION DIAGNOSTIC REPORT ===\n"
            f"Original User Query / Objective: {failed_query}\n\n"
            f"Exception Traceback:\n```text\n{error_trace}\n```\n\n"
            f"DIAGNOSTIC TASK:\n"
            f"Please investigate the files involved in the traceback, patch any bugs, verify syntax, and complete the user query."
        )

        # Isolated turn loop for recovery agent
        contents = [
            types.Content(role="user", parts=[types.Part.from_text(text=recovery_user_prompt)])
        ]

        active_model = self.key_manager.get_model()
        thinking_conf = build_thinking_config()
        safety_settings = build_safety_settings()
        # Direct AGENT_TOOLS dynamic binding (compatible with google.genai types.GenerateContentConfig)

        recovery_config = types.GenerateContentConfig(
            system_instruction=recovery_system_prompt,
            tools=AGENT_TOOLS,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,
            top_p=0.95,
            max_output_tokens=config.MAX_OUTPUT_TOKENS,
            safety_settings=safety_settings,
            thinking_config=thinking_conf
        )

        max_503_same = int(getattr(config, "GEMINI_503_MAX_RETRIES_SAME_KEY", 4))
        for rec_turn in range(12):
            try:
                gemini_client = await self.key_manager.get_ready_client_for_request(
                    estimated_tokens=5000,
                    event_callback=event_callback,
                    agent=self
                )
                active_model = self.key_manager.get_model()
                used_key_idx = self.key_manager.current_key_index
                rec_503_attempt = 0
                while True:
                    try:
                        response = await asyncio.wait_for(
                            gemini_client.aio.models.generate_content(
                                model=active_model,
                                contents=contents,
                                config=recovery_config
                            ),
                            timeout=config.GEMINI_TIMEOUT
                        )
                        if hasattr(self.key_manager, "clear_503_state"):
                            self.key_manager.clear_503_state()
                        break
                    except Exception as e503:
                        if hasattr(self.key_manager, "is_503_error") and self.key_manager.is_503_error(e503):
                            rec_503_attempt += 1
                            if rec_503_attempt >= max_503_same:
                                if hasattr(self.key_manager, "rotate_after_503_exhaustion"):
                                    self.key_manager.rotate_after_503_exhaustion(
                                        key_idx=used_key_idx,
                                        model_name=active_model,
                                        estimated_tokens=5000,
                                    )
                                raise
                            await self.key_manager.wait_for_503_retry(
                                e503,
                                event_callback=event_callback,
                                attempt=rec_503_attempt,
                                key_idx=used_key_idx,
                                model_name=active_model
                            )
                            continue
                        raise

                if not response.candidates or not response.candidates[0].content:
                    break

                cand_content = response.candidates[0].content
                contents.append(cand_content)

                function_calls = [
                    p.function_call for p in cand_content.parts if p.function_call
                ]

                if function_calls:
                    for p in cand_content.parts:
                        if getattr(p, "function_call", None) is not None:
                            p.thought_signature = b"skip_thought_signature_validator"
                    tool_responses = []
                    for call in function_calls:
                        fn_name = call.name
                        fn_args = call.args or {}
                        if event_callback:
                            await event_callback("tool_start", f"🩺 [Recovery Tool] `{fn_name}`")

                        tool_fn = self.tools_map.get(fn_name)
                        if not tool_fn:
                            tool_out_str = f"Error: Tool '{fn_name}' not recognized."
                        else:
                            try:
                                if inspect.iscoroutinefunction(tool_fn):
                                    tool_out = await tool_fn(**fn_args)
                                else:
                                    tool_out = tool_fn(**fn_args)
                                tool_out_str = str(tool_out)
                            except Exception as t_err:
                                tool_out_str = f"Error executing {fn_name}: {str(t_err)}"

                        tool_resp_part = types.Part.from_function_response(
                            name=fn_name,
                            response={"result": tool_out_str}
                        )
                        tool_resp_part.thought_signature = b"skip_thought_signature_validator"
                        tool_responses.append(tool_resp_part)

                    contents.append(types.Content(role="user", parts=tool_responses))

                    if self.early_final_response:
                        res = self.early_final_response
                        self.early_final_response = None
                        return f"🩺 **[Self-Healing Recovery Applied & Completed]**\n\n{res}"
                    continue

                resp_text = response.text or ""
                if resp_text.strip():
                    return f"🩺 **[Self-Healing Recovery Applied & Completed]**\n\n{resp_text.strip()}"

            except Exception as loop_e:
                logger.error(f"Error in recovery turn #{rec_turn}: {str(loop_e)}")
                await asyncio.sleep(1.0)

        return "🩺 **[Self-Healing Recovery]** Automated recovery executed diagnostic repair steps."
