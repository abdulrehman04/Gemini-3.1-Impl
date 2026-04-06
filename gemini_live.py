"""
Gemini 3.1 Flash Live API client.

Client-side VAD controls what audio gets sent (speech only).
Server-side VAD is disabled — we send activity_start/activity_end
signals to handle turn-taking.
"""

import asyncio
from google import genai
from google.genai import types
from cost_tracker import SessionMetrics

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
OUTPUT_BYTES_PER_SECOND = OUTPUT_SAMPLE_RATE * 2

MODEL = "gemini-3.1-flash-live-preview"

SYSTEM_INSTRUCTION = "You are a helpful voice assistant."


class GeminiLiveSession:

    def __init__(self, api_key: str, metrics: SessionMetrics, server_vad: bool = False):
        self.client = genai.Client(api_key=api_key)
        self.metrics = metrics
        self.server_vad = server_vad
        self._session = None
        self._ctx = None
        self._on_audio = None
        self._on_text = None
        self._on_turn_end = None
        self._receiving = False

    def on_audio(self, callback):
        self._on_audio = callback

    def on_text(self, callback):
        self._on_text = callback

    def on_turn_end(self, callback):
        self._on_turn_end = callback

    async def connect(self):
        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            output_audio_transcription=types.AudioTranscriptionConfig(),
            system_instruction=types.Content(
                parts=[types.Part(text=SYSTEM_INSTRUCTION)]
            ),
            context_window_compression=types.ContextWindowCompressionConfig(
                sliding_window=types.SlidingWindow(
                    target_tokens=10000,
                ),
            ),
        )
        if not self.server_vad:
            config.realtime_input_config = types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    disabled=True,
                ),
                activity_handling="START_OF_ACTIVITY_INTERRUPTS",
            )
        self._ctx = self.client.aio.live.connect(model=MODEL, config=config)
        self._session = await self._ctx.__aenter__()
        return self

    async def send_audio(self, pcm_bytes: bytes):
        if self._session is None:
            return
        duration = len(pcm_bytes) / (INPUT_SAMPLE_RATE * 2)
        await self._session.send_realtime_input(
            audio=types.Blob(data=pcm_bytes, mime_type="audio/pcm;rate=16000")
        )
        self.metrics.add_audio_sent(duration)

    async def send_speech_start(self):
        if self._session:
            await self._session.send_realtime_input(
                activity_start=types.ActivityStart()
            )

    async def send_speech_end(self):
        if self._session:
            await self._session.send_realtime_input(
                activity_end=types.ActivityEnd()
            )

    async def receive_loop(self):
        """Receive responses across multiple turns.
        session.receive() breaks after each turn_complete, so we loop.
        """
        if self._session is None:
            return
        self._receiving = True
        try:
            while self._receiving:
                async for response in self._session.receive():
                    um = getattr(response, "usage_metadata", None)
                    if um:
                        self.metrics.update_from_api(
                            prompt_tokens=getattr(um, "prompt_token_count", 0) or 0,
                            response_tokens=getattr(um, "response_token_count", 0) or 0,
                            total_tokens=getattr(um, "total_token_count", 0) or 0,
                            prompt_details=getattr(um, "prompt_tokens_details", None),
                            response_details=getattr(um, "response_tokens_details", None),
                        )
                        self.metrics.take_token_snapshot()

                    content = getattr(response, "server_content", None)
                    if content is None:
                        continue

                    if content.model_turn:
                        for part in content.model_turn.parts:
                            if part.inline_data and part.inline_data.data:
                                audio_data = part.inline_data.data
                                duration = len(audio_data) / OUTPUT_BYTES_PER_SECOND
                                self.metrics.add_audio_received(duration)
                                if self._on_audio:
                                    self._on_audio(audio_data)
                            if part.text and self._on_text:
                                self._on_text("model", part.text)

                    if hasattr(content, "output_transcription") and content.output_transcription:
                        if content.output_transcription.text and self._on_text:
                            self._on_text("model_transcript", content.output_transcription.text)

                    if hasattr(content, "input_transcription") and content.input_transcription:
                        if content.input_transcription.text and self._on_text:
                            self._on_text("user_transcript", content.input_transcription.text)

                    if content.turn_complete and self._on_turn_end:
                        self._on_turn_end()

        except Exception as e:
            if self._receiving:
                print(f"\n[Gemini] Receive error: {e}")
        finally:
            self._receiving = False

    async def close(self):
        self._receiving = False
        if self._ctx:
            try:
                await self._ctx.__aexit__(None, None, None)
            except Exception:
                pass
            self._ctx = None
            self._session = None

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *args):
        await self.close()
