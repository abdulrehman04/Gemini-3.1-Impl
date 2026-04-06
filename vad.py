"""
Voice Activity Detection using Silero VAD (ONNX backend).
Processes 16kHz mono 16-bit PCM audio in 512-sample chunks.
"""

import numpy as np

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 512
CHUNK_DURATION = CHUNK_SAMPLES / SAMPLE_RATE  # ~0.032s
BYTES_PER_CHUNK = CHUNK_SAMPLES * 2


class VoiceActivityDetector:

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self._model = None
        self._load_model()

    def _load_model(self):
        from silero_vad import load_silero_vad
        self._model = load_silero_vad(onnx=True)

    def is_speech(self, pcm_bytes: bytes) -> tuple[bool, float]:
        import torch
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        audio_tensor = torch.from_numpy(audio)
        prob = self._model(audio_tensor, SAMPLE_RATE).item()
        return prob >= self.threshold, prob

    def reset(self):
        self._model.reset_states()


class VADBuffer:
    """Buffers PCM audio, runs VAD, labels chunks as speech/silence.
    Hangover of 8 chunks (~256ms) keeps speech going through brief pauses."""

    def __init__(self, vad: VoiceActivityDetector, hangover_chunks: int = 30):
        self.vad = vad
        self.hangover_chunks = hangover_chunks
        self._buffer = b""
        self._silence_count = 0
        self._in_speech = False

    def process(self, pcm_bytes: bytes) -> list[tuple[str, bytes]]:
        self._buffer += pcm_bytes
        results = []

        while len(self._buffer) >= BYTES_PER_CHUNK:
            chunk = self._buffer[:BYTES_PER_CHUNK]
            self._buffer = self._buffer[BYTES_PER_CHUNK:]

            is_speech, prob = self.vad.is_speech(chunk)

            if is_speech:
                self._silence_count = 0
                self._in_speech = True
                results.append(("speech", chunk))
            else:
                if self._in_speech:
                    self._silence_count += 1
                    if self._silence_count <= self.hangover_chunks:
                        results.append(("speech", chunk))
                    else:
                        self._in_speech = False
                        self._silence_count = 0
                        # Reset model state so it doesn't stay biased toward speech
                        self.vad.reset()
                        results.append(("silence", chunk))
                else:
                    results.append(("silence", chunk))

        return results

    def reset(self):
        self._buffer = b""
        self._silence_count = 0
        self._in_speech = False
        self.vad.reset()
