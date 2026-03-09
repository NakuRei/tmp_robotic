"""Tests for :func:`robotic.audio.io.wav.write`."""

from typing import TYPE_CHECKING

import numpy as np
import pytest
import scipy

from robotic.audio.io.wav import write

if TYPE_CHECKING:
    from pathlib import Path


class TestWriteInputValidation:
    """Input validation tests for ``write``."""

    def test_write_raises_value_error_for_empty_audio_data(
        self,
        tmp_path: Path,
    ) -> None:
        wav_path = tmp_path / "empty.wav"
        empty_signal = np.array([], dtype=np.int16)

        with pytest.raises(ValueError, match="Audio data cannot be empty"):
            write(wav_path, 16_000, empty_signal)

    def test_write_raises_value_error_for_unsupported_audio_dtype(
        self,
        tmp_path: Path,
    ) -> None:
        wav_path = tmp_path / "unsupported.wav"
        unsupported_signal = np.array([1, 2, 3], dtype=np.int32)

        with pytest.raises(ValueError, match="Unsupported audio data type"):
            write(wav_path, 16_000, unsupported_signal)


class TestWriteOutputFile:
    """Output file creation and content tests for ``write``."""

    def test_write_creates_parent_directory_and_writes_int16_signal(
        self,
        tmp_path: Path,
    ) -> None:
        wav_path = tmp_path / "nested" / "mono.wav"
        sample_rate = 22_050
        mono_signal = np.array([100, -200, 300, -400], dtype=np.int16)

        write(str(wav_path), sample_rate, mono_signal)

        loaded_rate, loaded_signal = scipy.io.wavfile.read(wav_path)
        assert wav_path.is_file()
        assert loaded_rate == sample_rate
        assert loaded_signal.dtype == np.int16
        np.testing.assert_array_equal(loaded_signal, mono_signal)

    def test_write_preserves_float32_stereo_signal_shape_and_values(
        self,
        tmp_path: Path,
    ) -> None:
        wav_path = tmp_path / "stereo_float.wav"
        sample_rate = 48_000
        stereo_signal = np.array(
            [
                [0.1, -0.1],
                [0.5, -0.5],
                [0.0, 0.0],
            ],
            dtype=np.float32,
        )

        write(wav_path, sample_rate, stereo_signal)

        loaded_rate, loaded_signal = scipy.io.wavfile.read(wav_path)
        assert loaded_rate == sample_rate
        assert loaded_signal.shape == stereo_signal.shape
        assert loaded_signal.dtype == np.float32
        np.testing.assert_allclose(loaded_signal, stereo_signal)
