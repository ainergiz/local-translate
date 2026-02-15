"""
Local medical translation pipeline.

Voxtral Realtime 4B (ASR) → TranslateGemma 4B (en→es) → Kokoro 82M (TTS)

All models run locally on Apple Silicon via MLX.
Uses Silero VAD (ONNX) for turn detection.
"""

import argparse
import logging
import os
import re
import time
import threading
import warnings

logging.disable(logging.WARNING)
warnings.filterwarnings("ignore")
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"

import numpy as np
import mlx.core as mx
import sounddevice as sd

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

ASR_MODEL = "mlx-community/Voxtral-Mini-4B-Realtime-6bit"
TRANSLATE_MODEL = "mlx-community/translategemma-4b-it-4bit"
TTS_MODEL = "mlx-community/Kokoro-82M-bf16"
TTS_VOICE = "ef_dora"

MIC_RATE = 16000
VAD_CHUNK = 512


# ---------------------------------------------------------------------------
# Silero VAD
# ---------------------------------------------------------------------------

class SileroVAD:
    def __init__(self, threshold=0.5, min_silence_ms=700, min_speech_ms=250):
        import onnxruntime
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id="onnx-community/silero-vad", filename="onnx/model.onnx"
        )
        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            path, providers=["CPUExecutionProvider"], sess_options=opts
        )
        self.threshold = threshold
        self.min_silence_samples = int(MIC_RATE * min_silence_ms / 1000)
        self.min_speech_samples = int(MIC_RATE * min_speech_ms / 1000)
        self.reset()

    def reset(self):
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._sr = np.array(MIC_RATE, dtype=np.int64)
        self._triggered = False
        self._speech_start = 0
        self._silence_start = 0
        self._pos = 0

    def detect(self, chunk: np.ndarray) -> str | None:
        audio = chunk.reshape(1, -1).astype(np.float32)
        inp = np.concatenate([self._context, audio], axis=1)
        out, self._state = self.session.run(
            None, {"input": inp, "state": self._state, "sr": self._sr}
        )
        self._context = inp[:, -64:]
        prob = float(out[0][0])
        self._pos += VAD_CHUNK

        if prob >= self.threshold:
            if not self._triggered:
                self._triggered = True
                self._speech_start = self._pos
                return "speech_start"
            self._silence_start = 0
        elif prob < self.threshold - 0.15:
            if self._triggered:
                if self._silence_start == 0:
                    self._silence_start = self._pos
                silence = self._pos - self._silence_start
                speech = self._silence_start - self._speech_start
                if silence >= self.min_silence_samples:
                    if speech >= self.min_speech_samples:
                        self._triggered = False
                        self._silence_start = 0
                        return "speech_end"
                    else:
                        self._triggered = False
                        self._silence_start = 0
        return None


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class TranslatePipeline:
    def __init__(self):
        self.asr_model = None
        self.asr_tokenizer = None
        self._asr_prompt_tokens = None
        self._asr_n_delay_tokens = None
        self.tr_model = None
        self.tr_tokenizer = None
        self.tts_model = None
        self.vad = None

    def load_all(self):
        self.vad = SileroVAD()

        import voxmlx
        self.asr_model, self.asr_tokenizer, self._asr_config = voxmlx.load_model(
            ASR_MODEL
        )
        self._asr_prompt_tokens, self._asr_n_delay_tokens = voxmlx._build_prompt_tokens(
            self.asr_tokenizer
        )
        mx.clear_cache()

        from mlx_lm import load as load_lm
        self.tr_model, self.tr_tokenizer = load_lm(TRANSLATE_MODEL)
        mx.clear_cache()

        from mlx_audio.tts.utils import load as load_tts
        self.tts_model = load_tts(TTS_MODEL)
        for _ in self.tts_model.generate(
            text="hola", voice=TTS_VOICE, lang_code="e", speed=1.0,
        ):
            pass
        mx.clear_cache()

    # -- ASR --

    def transcribe(self, audio: np.ndarray) -> str:
        from voxmlx.generate import generate as vox_generate
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
        import tempfile, soundfile as sf

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        sf.write(tmp.name, audio, MIC_RATE)
        output_tokens = vox_generate(
            self.asr_model, tmp.name, self._asr_prompt_tokens,
            self._asr_n_delay_tokens, eos_token_id=self.asr_tokenizer.eos_id,
        )
        os.unlink(tmp.name)
        text = self.asr_tokenizer.decode(
            output_tokens, special_token_policy=SpecialTokenPolicy.IGNORE
        )
        mx.clear_cache()
        return text.strip()

    # -- Translate --

    def translate(self, text: str) -> str:
        from mlx_lm.generate import stream_generate

        messages = [{
            "role": "user",
            "content": [{
                "type": "text",
                "source_lang_code": "en",
                "target_lang_code": "es",
                "text": (
                    "Translate naturally to Spanish. Remove filler words "
                    "(um, uh, like, you know) and fix grammar. "
                    "Only output the clean translation:\n" + text
                ),
            }],
        }]
        prompt = self.tr_tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )

        parts = []
        for resp in stream_generate(
            self.tr_model, self.tr_tokenizer,
            prompt=prompt, max_tokens=256,
        ):
            if "<end_of_turn>" in resp.text:
                before = resp.text.split("<end_of_turn>")[0]
                if before:
                    parts.append(before)
                break
            parts.append(resp.text)

        mx.clear_cache()
        return "".join(parts).strip()

    # -- TTS --

    def speak(self, text: str):
        chunks = []
        sample_rate = None

        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        tts_input = "\n".join(sentences)

        for result in self.tts_model.generate(
            text=tts_input, voice=TTS_VOICE, lang_code="e", speed=1.0,
        ):
            if sample_rate is None:
                sample_rate = result.sample_rate
            chunks.append(np.array(result.audio).flatten())

        mx.clear_cache()

        if not chunks:
            return

        audio = np.concatenate(chunks)
        sd.stop()
        sd.play(audio, samplerate=sample_rate)
        sd.wait()

    # -- Live mic --

    def run_live(self):
        lock = threading.Lock()
        audio_buf = np.zeros(0, dtype=np.float32)

        def mic_cb(indata, frames, ti, status):
            nonlocal audio_buf
            with lock:
                audio_buf = np.append(audio_buf, indata[:, 0])

        try:
            while True:
                self.vad.reset()
                lookback = []
                speech_frames = []
                encoding = False
                got_speech = False
                vad_remainder = np.zeros(0, dtype=np.float32)

                sd.stop()
                print("Listening...")

                with lock:
                    audio_buf = np.zeros(0, dtype=np.float32)

                mic = sd.InputStream(
                    samplerate=MIC_RATE, channels=1, dtype="float32",
                    blocksize=VAD_CHUNK, callback=mic_cb,
                )
                mic.start()

                warmup_remaining = int(MIC_RATE * 0.3)

                while not got_speech:
                    with lock:
                        new_audio = audio_buf
                        audio_buf = np.zeros(0, dtype=np.float32)

                    if len(new_audio) == 0:
                        time.sleep(0.01)
                        continue

                    if warmup_remaining > 0:
                        skip = min(len(new_audio), warmup_remaining)
                        new_audio = new_audio[skip:]
                        warmup_remaining -= skip
                        if len(new_audio) == 0:
                            continue

                    if len(vad_remainder) > 0:
                        new_audio = np.concatenate([vad_remainder, new_audio])
                        vad_remainder = np.zeros(0, dtype=np.float32)

                    offset = 0
                    while offset + VAD_CHUNK <= len(new_audio):
                        chunk = new_audio[offset:offset + VAD_CHUNK]
                        offset += VAD_CHUNK
                        event = self.vad.detect(chunk)

                        if not encoding:
                            if event == "speech_start":
                                encoding = True
                                speech_frames.extend(lookback[-5:])
                                speech_frames.append(chunk)
                                lookback.clear()
                            else:
                                lookback.append(chunk.copy())
                                if len(lookback) > 10:
                                    lookback.pop(0)
                        else:
                            speech_frames.append(chunk)
                            if event == "speech_end":
                                got_speech = True
                                break

                    if offset < len(new_audio):
                        vad_remainder = new_audio[offset:]

                mic.stop()
                mic.close()

                if not speech_frames:
                    continue

                audio = np.concatenate(speech_frames)
                if len(audio) / MIC_RATE < 0.5:
                    continue

                english = self.transcribe(audio)
                if not english or len(english) < 3:
                    continue

                print(f"  EN: {english}")

                spanish = self.translate(english)
                if not spanish:
                    continue

                print(f"  ES: {spanish}")

                self.speak(spanish)
                print()

                time.sleep(1.0)

        except KeyboardInterrupt:
            pass

        print("\nDone.")

    # -- File mode --

    def run_file(self, path: str):
        import soundfile as sf

        audio, sr = sf.read(path)
        if sr != MIC_RATE:
            from scipy.signal import resample
            audio = resample(audio, int(len(audio) * MIC_RATE / sr)).astype(np.float32)

        english = self.transcribe(audio)
        print(f"  EN: {english}")

        if english:
            spanish = self.translate(english)
            print(f"  ES: {spanish}")

            if spanish:
                self.speak(spanish)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Medical translation: English speech → Spanish speech"
    )
    parser.add_argument("--file", type=str, help="Process audio file instead of live mic")
    args = parser.parse_args()

    print()
    print("  Local Translate")
    print("  English speech → Spanish speech")
    print("  All models running locally on Apple Silicon")
    print()

    pipe = TranslatePipeline()
    pipe.load_all()

    if args.file:
        pipe.run_file(args.file)
    else:
        pipe.run_live()
