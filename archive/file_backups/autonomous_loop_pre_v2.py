# KARYON_PATCH_V33_1_AUTONOMOUS_LOOP_PY_APPLIED
# KARYON_PATCH_V33_AUTONOMOUS_LOOP_PY_APPLIED
# karyon_agent_runtime/autonomous_loop.py
"""
===============================================================================
KARYON CORE: CONTINUOUS AUTONOMOUS RESEARCH & HYPOTHESIS ENGINE (v28.0)
Self-Driven Epistemic Loop with 250k TPM Quota Immunity, Adaptive Exponential
Backoff, Automated Git/DB Sync, Heartbeat Keep-Alive & Telegram Notifications.
Author: Bazilevs (ProgVM) & Karyon-CoRE Research Team (2026)
===============================================================================
"""

import sys
import time
import json
import asyncio
import logging
from pathlib import Path
from typing import Optional, Any, Callable

from karyon_agent_runtime.prompt_builder import get_default_research_agenda
import karyon_agent_runtime.config as config
from karyon_agent_runtime.tools.db_tools import sync_agent_database, get_latest_experiment
from karyon_agent_runtime.tools.notification_tools import broadcast_notification

logger = logging.getLogger("ProxyAgent.ContinuousLoop")


class AutonomousResearchDaemon:
    """
    Continuous Epistemic Feedback Daemon for Unattended 24/7 Kaggle Execution.
    Autonomously generates hypotheses, tests architectures, validates KEP telemetry,
    and commits empirical progress with crash-proof state preservation.
    """

    def __init__(self, agent_instance):
        self.agent = agent_instance
        self.is_running = False
        self.is_paused = False
        self.current_cycle = 0
        self.max_cycles = 1000
        self.interval_seconds = 15.0
        self.consecutive_failures = 0
        self.swarm_mode = getattr(config, 'SWARM_MODE', True)
        self.max_consecutive_failures = 12  # Resilient threshold
        self.active_task: Optional[asyncio.Task] = None
        self.heartbeat_file = config.AGENT_DATA_DIR / "heartbeat.json"
        self.status_callback: Optional[Callable[[str, str], Any]] = None

    def update_heartbeat(self, status: str, details: str = ""):
        """Flushes keep-alive signal to prevent Kaggle 60-minute idle disconnects."""
        data = {
            "timestamp": time.time(),
            "iso_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cycle": self.current_cycle,
            "status": status,
            "details": details,
            "model": self.agent.key_manager.get_model(),
            "active_db": Path(config.DB_PATH).name
        }
        try:
            self.heartbeat_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
            sys.stdout.flush()
        except Exception:
            pass

    async def start(
        self,
        research_agenda: Optional[str] = None,
        max_cycles: int = 1000,
        interval_seconds: float = 15.0,
        status_callback: Optional[Callable[[str, str], Any]] = None
    ):
        """Starts the non-blocking continuous autonomous loop."""
        if self.is_running:
            logger.warning("Autonomous loop is already active.")
            return

        self.is_running = True
        self.is_paused = False
        self.max_cycles = max_cycles
        self.interval_seconds = max(5.0, float(interval_seconds))
        self.status_callback = status_callback
        self.consecutive_failures = 0

        logger.info(f"🚀 Starting Autonomous Continuous Loop (Max Cycles: {max_cycles}, Delay: {interval_seconds}s)")
        self.active_task = asyncio.create_task(self._execution_loop(research_agenda))

    async def stop(self):
        """Gracefully halts the continuous loop and cancels in-flight jobs."""
        logger.info("🛑 Halting Autonomous Continuous Loop...")
        self.is_running = False
        self.is_paused = False
        if self.active_task and not self.active_task.done():
            self.active_task.cancel()
        await self.agent.cancel_active_generation()
        self.update_heartbeat("STOPPED", "Loop halted by user or system.")
        if self.status_callback:
            await self.status_callback("loop_status", "⏹️ Autonomous Loop Stopped.")

    def pause(self):
        """Pauses autonomous iterations after current turn completes."""
        self.is_paused = True
        self.update_heartbeat("PAUSED", "Loop paused by operator.")
        logger.info("⏸️ Autonomous Continuous Loop Paused.")

    def resume(self):
        """Resumes paused autonomous loop."""
        self.is_paused = False
        self.update_heartbeat("RUNNING", "Loop resumed by operator.")
        logger.info("▶️ Autonomous Continuous Loop Resumed.")

    async def execute_swarm_cycle(self, base_agenda: Optional[str]) -> str:
        """Delegates swarm cycle execution to agent core."""
        return await self.agent.execute_swarm_cycle(
            base_agenda=base_agenda,
            status_callback=self.status_callback
        )

    async def _execution_loop(self, base_agenda: Optional[str]):
        """Internal autonomous execution controller with self-healing backoff."""
        while self.is_running and self.current_cycle < self.max_cycles:
            if self.is_paused:
                self.update_heartbeat("PAUSED", "Waiting for resume signal...")
                await asyncio.sleep(2.0)
                continue

            self.current_cycle += 1
            cycle_start = time.time()
            self.update_heartbeat("CYCLE_START", f"Starting cycle #{self.current_cycle}")

            if self.status_callback:
                await self.status_callback("loop_status", f"🟢 Loop Active: Cycle #{self.current_cycle}/{self.max_cycles}")

            latest_status = await get_latest_experiment()
            saved_agenda = await self.agent.db.get_setting("autonomous_agenda")
            effective_agenda = base_agenda or saved_agenda or get_default_research_agenda()
            agenda_prompt = (
                f"=== AUTONOMOUS CONTINUOUS RESEARCH CYCLE #{self.current_cycle} ===\n"
                f"Operational Context:\n{latest_status}\n\n"
                f"Operator Strategic Agenda:\n{effective_agenda}\n\n"
                f"MANDATORY AUTONOMOUS CYCLE DIRECTIVES:\n"
                f"1. Formulate the next sequential hypothesis and identify the exact architectural delta.\n"
                f"2. Implement the isolated benchmark script (`experiments/exp_*.py`) without placeholders.\n"
                f"3. Run it via `run_kep_scientific_pipeline` and obtain empirical telemetry (Loss, Throughput, VRAM).\n"
                f"4. If POSITIVE (Loss Delta >= 0.08 or substantial throughput gain), merge into production code, archive script, and commit.\n"
                f"5. If REJECTED or NEUTRAL, analyze root cause, record in empirical ledger, and design alternative approach.\n"
                f"6. Conclude this cycle with an analytical summary using `send_agent_message(is_final=True)`."
            )

            try:
                if self.swarm_mode and getattr(self.agent, "multi_agent_manager", None):
                    response = await self.execute_swarm_cycle(effective_agenda)
                else:
                    response = await self.agent.process_user_query(
                        user_text=agenda_prompt,
                        event_callback=self.status_callback,
                        max_turns=getattr(config, "MAX_AGENT_TURNS", 100)
                    )

                is_failed_response = (
                    any(
                        response.strip().startswith(prefix)
                        for prefix in ["Error: Failed to obtain response", "Execution Error:", "Gemini API Error", "Error: Swarm", "Error:", "⚠️ Error:"]
                    )
                    or "503 UNAVAILABLE" in response or "429 RESOURCE_EXHAUSTED" in response or "Error executing task" in response
                )

                if is_failed_response:
                    self.consecutive_failures += 1
                    self.current_cycle = max(0, self.current_cycle - 1)
                    logger.warning(f"Cycle #{self.current_cycle} failed: {response[:100]}...")
                    backoff = min(180.0, 15.0 * (1.5 ** min(self.consecutive_failures, 4)))
                    self.update_heartbeat("BACKOFF_WAIT", f"Backing off {backoff:.0f}s before cycle #{self.current_cycle + 1}...")
                    await asyncio.sleep(backoff)
                    continue

                self.consecutive_failures = 0
                cycle_duration = time.time() - cycle_start

                # Flush state to GitHub
                await sync_agent_database(f"chore(loop): auto-sync state after cycle #{self.current_cycle}")

                self.update_heartbeat("CYCLE_COMPLETE", f"Cycle #{self.current_cycle} finished in {cycle_duration:.1f}s")
                logger.info(f"✅ Autonomous Cycle #{self.current_cycle} completed in {cycle_duration:.1f}s.")

            except asyncio.CancelledError:
                logger.info("Autonomous loop cycle cancelled.")
                break
            except Exception as e:
                self.consecutive_failures += 1
                logger.error(f"❌ Error during Autonomous Cycle #{self.current_cycle}: {str(e)}")
                self.update_heartbeat("CYCLE_ERROR", f"Error: {str(e)}")

                backoff_time = min(300.0, 20.0 * (1.5 ** min(self.consecutive_failures, 5)))
                if self.consecutive_failures >= self.max_consecutive_failures:
                    logger.critical(f"Exceeded max consecutive failures ({self.max_consecutive_failures}). Pausing loop.")
                    self.pause()
                    await broadcast_notification(
                        title="⚠️ Karyon Autonomous Loop Paused",
                        message=f"Loop paused after {self.consecutive_failures} consecutive failures. Latest error:\n`{str(e)}`",
                        severity="CRITICAL"
                    )
                else:
                    await asyncio.sleep(backoff_time)

            if self.is_running and not self.is_paused:
                logger.info(f"⏳ Cooling down for {self.interval_seconds}s before cycle #{self.current_cycle + 1}...")
                await asyncio.sleep(self.interval_seconds)

        self.is_running = False
        self.update_heartbeat("COMPLETED", f"Autonomous loop finished {self.current_cycle} cycles.")
        if self.status_callback:
            await self.status_callback("loop_status", f"🏁 Autonomous Loop Finished ({self.current_cycle} cycles).")
