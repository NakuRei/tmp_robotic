"""Tests for composing new processors with wrappers."""

import numpy as np

from robotic.audio.model import AudioContainer
from robotic.audio.processor.speech_codec_degrader import SpeechCodecDegrader
from robotic.audio.processor.wrapper import (
    AudioProcessorChain,
    SegmentProcessor,
)

SAMPLE_RATE = 16000


def _make_audio() -> AudioContainer:
    duration_sec = 0.5
    n_samples = int(SAMPLE_RATE * duration_sec)
    time = np.arange(n_samples) / SAMPLE_RATE
    mono = np.sin(2.0 * np.pi * 180.0 * time).astype(np.float32)
    signal = np.column_stack([mono, mono])
    return AudioContainer(signal=signal, sample_rate=SAMPLE_RATE)


class TestProcessorComposition:
    """Tests for composing the new processors."""

    def test_new_processors_work_inside_segment_processor(self) -> None:
        audio = _make_audio()
        processor = SegmentProcessor(
            SpeechCodecDegrader(quantization_bits=4),
            start_sec=0.1,
            end_sec=0.2,
        )

        result = processor.process(audio)

        start = int(0.1 * SAMPLE_RATE)
        end = int(0.2 * SAMPLE_RATE)
        np.testing.assert_allclose(result.signal[:start], audio.signal[:start])
        np.testing.assert_allclose(result.signal[end:], audio.signal[end:])
        assert not np.array_equal(
            result.signal[start:end],
            audio.signal[start:end],
        )

    def test_new_processors_work_inside_audio_processor_chain(self) -> None:
        audio = _make_audio()
        chain = AudioProcessorChain(
            [
                SegmentProcessor(
                    SpeechCodecDegrader(quantization_bits=4),
                    start_sec=0.05,
                    end_sec=0.15,
                ),
                SegmentProcessor(
                    SpeechCodecDegrader(quantization_bits=5),
                    start_sec=0.25,
                    end_sec=0.35,
                ),
            ]
        )

        result = chain.process(audio)

        assert not np.array_equal(result.signal, audio.signal)
        np.testing.assert_allclose(
            result.signal[: int(0.05 * SAMPLE_RATE)],
            audio.signal[: int(0.05 * SAMPLE_RATE)],
        )
        np.testing.assert_allclose(
            result.signal[int(0.35 * SAMPLE_RATE) :],
            audio.signal[int(0.35 * SAMPLE_RATE) :],
        )
