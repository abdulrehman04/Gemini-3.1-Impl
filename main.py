"""
Gemini 3.1 Flash Live — Interactive Voice Session

Usage:
    python main.py                          # Start a session (Ctrl+C to stop)
    python main.py --duration 60            # Auto-stop after 60 seconds
    python main.py --no-playback            # Don't play model audio
    python main.py --vad-threshold 0.4      # Adjust VAD sensitivity
    python main.py --session-id my_test     # Custom name for the session log
    python main.py --report                 # Show aggregate report of all past sessions
"""

import argparse
import asyncio
import os
import queue
import sys
import threading
import time

import pyaudio

from cost_tracker import CostTracker, SessionMetrics
from vad import VoiceActivityDetector, VADBuffer, SAMPLE_RATE, BYTES_PER_CHUNK, CHUNK_DURATION
from gemini_live import GeminiLiveSession, OUTPUT_SAMPLE_RATE


def load_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        env_path = os.path.join(os.path.dirname(__file__), ".env")
        if os.path.exists(env_path):
            with open(env_path) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("GEMINI_API_KEY="):
                        key = line.split("=", 1)[1].strip()
                        break
    if not key:
        print("Error: Set GEMINI_API_KEY in environment or .env file")
        sys.exit(1)
    return key


class LiveSession:

    def __init__(self, api_key: str, metrics: SessionMetrics,
                 vad_threshold: float = 0.5, play_audio: bool = True,
                 duration: float | None = None, server_vad: bool = False):
        self.api_key = api_key
        self.metrics = metrics
        self.server_vad = server_vad
        self.vad = VoiceActivityDetector(threshold=vad_threshold)
        self.vad_buffer = VADBuffer(self.vad)
        self.play_audio = play_audio
        self.duration = duration
        self._running = False
        self._pa = None
        self._audio_out_queue = queue.Queue()
        self._last_status_time = 0
        self._speaking = False
        self._model_text_buffer = ""

    def _print_status(self):
        now = time.time()
        if now - self._last_status_time < 2.0:
            return
        self._last_status_time = now
        m = self.metrics
        sys.stdout.write(
            f"\r  [{m.duration:.0f}s] "
            f"speech={m.audio_input_seconds:.1f}s "
            f"silence={m.silence_seconds:.1f}s "
            f"out={m.audio_output_seconds:.1f}s "
            f"cost=${m.total_cost:.6f} "
            f"vad={m.vad_efficiency:.0f}%  "
        )
        sys.stdout.flush()

    def _on_audio(self, data: bytes):
        self._audio_out_queue.put_nowait(data)

    def _on_text(self, source: str, text: str):
        label = {
            "model_transcript": "\n  [Model]",
            "user_transcript":  "\n  [You]  ",
            "model":            "\n  [Model]",
        }.get(source, f"\n  [{source}]")
        sys.stdout.write(f"{label} {text}")
        sys.stdout.flush()

        if source == "user_transcript":
            self.metrics.add_message("user", text)
        else:
            self._model_text_buffer += text

    def _on_turn_end(self):
        if self._model_text_buffer.strip():
            self.metrics.add_message("model", self._model_text_buffer.strip())
            self._model_text_buffer = ""
        sys.stdout.write("\n")
        sys.stdout.flush()

    def _playback_thread(self):
        if not self.play_audio:
            return
        spk = self._pa.open(
            format=pyaudio.paInt16, channels=1,
            rate=OUTPUT_SAMPLE_RATE, output=True, frames_per_buffer=4096,
        )
        while self._running:
            try:
                audio = self._audio_out_queue.get(timeout=0.1)
                spk.write(audio)
            except queue.Empty:
                continue
        spk.stop_stream()
        spk.close()

    async def run(self):
        self._pa = pyaudio.PyAudio()
        self._running = True

        print("\n  Connecting to Gemini 3.1 Flash Live...")

        async with GeminiLiveSession(self.api_key, self.metrics, server_vad=self.server_vad) as session:
            session.on_audio(self._on_audio)
            session.on_text(self._on_text)
            session.on_turn_end(self._on_turn_end)

            recv_task = asyncio.create_task(session.receive_loop())

            playback = threading.Thread(target=self._playback_thread, daemon=True)
            playback.start()

            mic = self._pa.open(
                format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE,
                input=True, frames_per_buffer=BYTES_PER_CHUNK // 2,
            )

            print("  Connected! Speak into your microphone. Ctrl+C to stop.\n")
            start_time = time.time()

            try:
                while self._running:
                    if self.duration and (time.time() - start_time) >= self.duration:
                        print(f"\n\n  Duration limit ({self.duration}s) reached.")
                        break

                    try:
                        pcm = mic.read(BYTES_PER_CHUNK // 2, exception_on_overflow=False)
                    except IOError:
                        continue

                    try:
                        if self.server_vad:
                            # Server VAD: send all audio, VAD just for measurement
                            segments = self.vad_buffer.process(pcm)
                            for label, chunk in segments:
                                await session.send_audio(chunk)
                                if label == "silence":
                                    self.metrics.add_silence(CHUNK_DURATION)
                        else:
                            # Client VAD: only send speech
                            segments = self.vad_buffer.process(pcm)
                            for label, chunk in segments:
                                if label == "speech":
                                    if not self._speaking:
                                        self._speaking = True
                                        await session.send_speech_start()
                                    await session.send_audio(chunk)
                                else:
                                    if self._speaking:
                                        self._speaking = False
                                        await session.send_speech_end()
                                    self.metrics.add_silence(CHUNK_DURATION)
                    except Exception as e:
                        print(f"\n\n  Connection lost: {e}")
                        break

                    self._print_status()
                    await asyncio.sleep(0)

            except KeyboardInterrupt:
                print("\n\n  Stopping...")

            self._running = False
            self.metrics.finish()

            mic.stop_stream()
            mic.close()
            await session.close()
            recv_task.cancel()
            try:
                await recv_task
            except asyncio.CancelledError:
                pass
            playback.join(timeout=2)

        self._pa.terminate()


def main():
    parser = argparse.ArgumentParser(description="Gemini 3.1 Flash Live Voice Session")
    parser.add_argument("--duration", type=float, default=None,
                        help="Auto-stop after N seconds")
    parser.add_argument("--no-playback", action="store_true",
                        help="Don't play model audio output")
    parser.add_argument("--vad-threshold", type=float, default=0.5,
                        help="VAD speech threshold (0.0-1.0, default 0.5)")
    parser.add_argument("--session-id", type=str, default=None,
                        help="Custom session ID for the log file")
    parser.add_argument("--server-vad", action="store_true",
                        help="Use server-side VAD (sends all audio, no client filtering)")
    parser.add_argument("--report", action="store_true",
                        help="Show aggregate cost report from all past sessions")
    args = parser.parse_args()

    tracker = CostTracker()

    if args.report:
        print(tracker.aggregate_report())
        return

    api_key = load_api_key()
    session_id = args.session_id or f"session_{int(time.time())}"
    metrics = tracker.new_session(session_id)

    print("\n" + "=" * 60)
    print("  GEMINI 3.1 FLASH LIVE — Voice Session")
    print("=" * 60)
    print(f"  Session:       {session_id}")
    print(f"  VAD threshold: {args.vad_threshold}")
    print(f"  Playback:      {'ON' if not args.no_playback else 'OFF'}")
    print(f"  VAD mode:      {'server' if args.server_vad else 'client'}")
    if args.duration:
        print(f"  Duration:      {args.duration}s")
    print()

    live = LiveSession(
        api_key=api_key,
        metrics=metrics,
        vad_threshold=args.vad_threshold,
        play_audio=not args.no_playback,
        duration=args.duration,
        server_vad=args.server_vad,
    )

    try:
        asyncio.run(live.run())
    except KeyboardInterrupt:
        pass

    print(metrics.summary())
    tracker.save_session(metrics)
    print(f"\n  Session log saved to: session_logs/{session_id}.json\n")


if __name__ == "__main__":
    main()
