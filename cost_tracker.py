"""
Cost tracker for Gemini 3.1 Flash Live sessions.

Pricing (per 1M tokens):
  Audio Input:  $3.00    Text Input:  $0.75
  Audio Output: $12.00   Text Output: $4.50

Audio token rate: 32 tokens/sec (confirmed by Google Cloud Billing).

Fallback pricing (per minute):
  Audio Input:  $0.005/min
  Audio Output: $0.018/min

Note: Silence IS billed at the same rate as speech. Client-side VAD
is required to avoid paying for silence.
"""

import time
import json
import os
from dataclasses import dataclass, field

# Per 1M tokens
COST_PER_1M = {
    "audio_input":  3.00,
    "audio_output": 12.00,
    "text_input":   0.75,
    "text_output":  4.50,
}

# Per second fallback
COST_PER_SEC = {
    "audio_input":  0.005 / 60,
    "audio_output": 0.018 / 60,
}


@dataclass
class SessionMetrics:
    session_id: str
    start_time: float = field(default_factory=time.time)
    end_time: float | None = None

    # API token counts by modality (accumulated across messages)
    api_prompt_audio_tokens: int = 0
    api_prompt_text_tokens: int = 0
    api_response_audio_tokens: int = 0
    api_response_text_tokens: int = 0
    @property
    def api_total_tokens(self) -> int:
        return (self.api_prompt_audio_tokens + self.api_prompt_text_tokens +
                self.api_response_audio_tokens + self.api_response_text_tokens)

    # Duration-based tracking
    audio_input_seconds: float = 0.0
    audio_output_seconds: float = 0.0
    silence_seconds: float = 0.0

    # Chunk counters
    audio_chunks_sent: int = 0
    audio_chunks_received: int = 0

    # Message history
    messages: list = field(default_factory=list)

    # Token snapshots over time (for context growth analysis)
    token_snapshots: list = field(default_factory=list)

    def add_message(self, role: str, text: str):
        self.messages.append({
            "timestamp": round(time.time() - self.start_time, 2),
            "role": role,
            "text": text,
        })

    def take_token_snapshot(self):
        """Capture current token counts with timestamp."""
        self.token_snapshots.append({
            "timestamp": round(time.time() - self.start_time, 2),
            "prompt_audio": self.api_prompt_audio_tokens,
            "prompt_text": self.api_prompt_text_tokens,
            "response_audio": self.api_response_audio_tokens,
            "response_text": self.api_response_text_tokens,
            "total": self.api_total_tokens,
            "cost_usd": self.api_total_cost,
            "speech_seconds": round(self.audio_input_seconds, 1),
            "output_seconds": round(self.audio_output_seconds, 1),
        })

    # ── API-based cost (primary) ──

    @property
    def api_cost_input(self) -> float:
        audio = (self.api_prompt_audio_tokens / 1_000_000) * COST_PER_1M["audio_input"]
        text = (self.api_prompt_text_tokens / 1_000_000) * COST_PER_1M["text_input"]
        return audio + text

    @property
    def api_cost_output(self) -> float:
        audio = (self.api_response_audio_tokens / 1_000_000) * COST_PER_1M["audio_output"]
        text = (self.api_response_text_tokens / 1_000_000) * COST_PER_1M["text_output"]
        return audio + text

    @property
    def api_total_cost(self) -> float:
        return self.api_cost_input + self.api_cost_output

    @property
    def has_api_tokens(self) -> bool:
        return self.api_total_tokens > 0

    # ── Duration-based cost (fallback) ──

    @property
    def duration_cost_input(self) -> float:
        return self.audio_input_seconds * COST_PER_SEC["audio_input"]

    @property
    def duration_cost_output(self) -> float:
        return self.audio_output_seconds * COST_PER_SEC["audio_output"]

    @property
    def duration_total_cost(self) -> float:
        return self.duration_cost_input + self.duration_cost_output

    # ── Best available cost ──

    @property
    def total_cost(self) -> float:
        if self.has_api_tokens:
            return self.api_total_cost
        return self.duration_total_cost

    @property
    def cost_source(self) -> str:
        return "api" if self.has_api_tokens else "duration"

    @property
    def duration(self) -> float:
        end = self.end_time or time.time()
        return end - self.start_time

    @property
    def vad_efficiency(self) -> float:
        total = self.audio_input_seconds + self.silence_seconds
        if total == 0:
            return 0.0
        return (self.audio_input_seconds / total) * 100

    def update_from_api(self, prompt_tokens: int, response_tokens: int,
                        total_tokens: int, prompt_details=None, response_details=None):
        """Update with token counts from Gemini's UsageMetadata.
        Prompt tokens are cumulative (context grows) — use max().
        Response tokens are per-turn (reset each response) — accumulate."""
        if prompt_details:
            for detail in prompt_details:
                modality = str(getattr(detail, "modality", "")).upper()
                count = getattr(detail, "token_count", 0) or 0
                if "AUDIO" in modality:
                    self.api_prompt_audio_tokens = max(self.api_prompt_audio_tokens, count)
                elif "TEXT" in modality:
                    self.api_prompt_text_tokens = max(self.api_prompt_text_tokens, count)

        if response_details:
            for detail in response_details:
                modality = str(getattr(detail, "modality", "")).upper()
                count = getattr(detail, "token_count", 0) or 0
                if "AUDIO" in modality:
                    self.api_response_audio_tokens += count
                elif "TEXT" in modality:
                    self.api_response_text_tokens += count

    def add_audio_sent(self, duration_seconds: float):
        self.audio_input_seconds += duration_seconds
        self.audio_chunks_sent += 1

    def add_audio_received(self, duration_seconds: float):
        self.audio_output_seconds += duration_seconds
        self.audio_chunks_received += 1

    def add_silence(self, duration_seconds: float):
        self.silence_seconds += duration_seconds

    def finish(self):
        self.end_time = time.time()

    def summary(self) -> str:
        in_min = self.audio_input_seconds / 60
        out_min = self.audio_output_seconds / 60
        lines = [
            "",
            "=" * 60,
            f"  SESSION COST REPORT — {self.session_id}",
            "=" * 60,
            f"  Duration:              {self.duration:.1f}s",
            f"  Audio sent (speech):   {self.audio_input_seconds:.1f}s  ({in_min:.2f}min)",
            f"  Audio received:        {self.audio_output_seconds:.1f}s  ({out_min:.2f}min)",
            f"  Silence (not sent):    {self.silence_seconds:.1f}s",
            f"  VAD efficiency:        {self.vad_efficiency:.1f}% speech vs silence",
            "",
        ]

        if self.has_api_tokens:
            lines += [
                "  --- Cost (API-reported tokens) ---",
                f"  Input:   {self.api_prompt_audio_tokens:,} audio + {self.api_prompt_text_tokens:,} text tokens",
                f"  Output:  {self.api_response_audio_tokens:,} audio + {self.api_response_text_tokens:,} text tokens",
                f"  Total:   {self.api_total_tokens:,} tokens",
                "",
                f"  Input cost:   audio {self.api_prompt_audio_tokens:,}/1M×$3.00 + text {self.api_prompt_text_tokens:,}/1M×$0.75 = ${self.api_cost_input:.6f}",
                f"  Output cost:  audio {self.api_response_audio_tokens:,}/1M×$12.00 + text {self.api_response_text_tokens:,}/1M×$4.50 = ${self.api_cost_output:.6f}",
                f"  TOTAL COST:   ${self.api_total_cost:.6f}",
                "",
                "  --- Duration-based estimate (for comparison) ---",
                f"  Audio in:   {in_min:.2f}min × $0.005/min  = ${self.duration_cost_input:.6f}",
                f"  Audio out:  {out_min:.2f}min × $0.018/min  = ${self.duration_cost_output:.6f}",
                f"  Duration total:                        ${self.duration_total_cost:.6f}",
            ]
        else:
            lines += [
                "  --- Cost (duration-based, no API tokens received) ---",
                f"  Audio in:   {in_min:.2f}min × $0.005/min  = ${self.duration_cost_input:.6f}",
                f"  Audio out:  {out_min:.2f}min × $0.018/min  = ${self.duration_cost_output:.6f}",
                f"  TOTAL COST:                            ${self.duration_total_cost:.6f}",
            ]

        lines += ["", "=" * 60]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_seconds": self.duration,
            "audio_input_seconds": self.audio_input_seconds,
            "audio_output_seconds": self.audio_output_seconds,
            "silence_seconds": self.silence_seconds,
            "vad_efficiency_pct": self.vad_efficiency,
            "audio_chunks_sent": self.audio_chunks_sent,
            "audio_chunks_received": self.audio_chunks_received,
            "cost_source": self.cost_source,
            "total_cost_usd": self.total_cost,
            "api_tokens": {
                "prompt_audio": self.api_prompt_audio_tokens,
                "prompt_text": self.api_prompt_text_tokens,
                "response_audio": self.api_response_audio_tokens,
                "response_text": self.api_response_text_tokens,
                "total": self.api_total_tokens,
            },
            "api_cost": {
                "input_usd": self.api_cost_input,
                "output_usd": self.api_cost_output,
                "total_usd": self.api_total_cost,
            },
            "duration_cost": {
                "input_usd": self.duration_cost_input,
                "output_usd": self.duration_cost_output,
                "total_usd": self.duration_total_cost,
            },
            "messages": self.messages,
            "token_snapshots": self.token_snapshots,
        }


class CostTracker:

    def __init__(self, log_dir: str = "session_logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.sessions: list[SessionMetrics] = []

    def new_session(self, session_id: str | None = None) -> SessionMetrics:
        if session_id is None:
            session_id = f"session_{int(time.time())}"
        session = SessionMetrics(session_id=session_id)
        self.sessions.append(session)
        return session

    def save_session(self, session: SessionMetrics):
        path = os.path.join(self.log_dir, f"{session.session_id}.json")
        with open(path, "w") as f:
            json.dump(session.to_dict(), f, indent=2)

    def load_all_sessions(self) -> list[dict]:
        results = []
        for fname in sorted(os.listdir(self.log_dir)):
            if fname.endswith(".json"):
                with open(os.path.join(self.log_dir, fname)) as f:
                    results.append(json.load(f))
        return results

    def aggregate_report(self) -> str:
        sessions = self.load_all_sessions()
        if not sessions:
            return "No sessions logged yet."

        total_cost = sum(s["total_cost_usd"] for s in sessions)
        total_input_s = sum(s["audio_input_seconds"] for s in sessions)
        total_output_s = sum(s["audio_output_seconds"] for s in sessions)
        total_silence_s = sum(s["silence_seconds"] for s in sessions)
        total_duration = sum(s["duration_seconds"] for s in sessions)

        lines = [
            "",
            "=" * 60,
            f"  AGGREGATE COST REPORT — {len(sessions)} sessions",
            "=" * 60,
            f"  Total duration:        {total_duration:.1f}s ({total_duration/60:.1f}min)",
            f"  Total audio sent:      {total_input_s:.1f}s ({total_input_s/60:.2f}min)",
            f"  Total audio received:  {total_output_s:.1f}s ({total_output_s/60:.2f}min)",
            f"  Total silence:         {total_silence_s:.1f}s",
            f"  TOTAL COST:            ${total_cost:.6f}",
            "",
        ]

        for s in sessions:
            src = "api" if s["cost_source"] == "api" else "est"
            lines.append(f"  [{s['session_id']}]  {s['duration_seconds']:.0f}s  "
                         f"speech={s['audio_input_seconds']:.1f}s  "
                         f"cost=${s['total_cost_usd']:.6f} ({src})")

        lines.append("=" * 60)
        return "\n".join(lines)
