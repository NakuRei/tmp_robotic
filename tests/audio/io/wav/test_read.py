"""Tests for :func:`robotic.audio.io.wav.read`."""

from pathlib import Path

import numpy as np
import pytest
import scipy

from robotic.audio.io.wav import read


class TestReadInputValidation:
    """Input validation tests for ``read``."""

    def test_read_raises_file_not_found_error_for_missing_path(self) -> None:
        missing_path = Path("does-not-exist.wav")

        with pytest.raises(FileNotFoundError, match="File not found"):
            read(missing_path)

    def test_read_raises_value_error_for_unsigned_integer_data(
        self,
        tmp_path: Path,
    ) -> None:
        wav_path = tmp_path / "unsigned.wav"
        sample_rate = 8_000
        unsigned_signal = np.array([0, 64, 128, 255], dtype=np.uint8)
        scipy.io.wavfile.write(wav_path, sample_rate, unsigned_signal)

        with pytest.raises(
            ValueError,
            match="Unsigned integer audio data is not supported",
        ):
            read(wav_path)


class TestReadDecodedSignal:
    """Decoded signal shape and value tests for ``read``."""

    def test_read_converts_mono_signal_to_two_dimensions(
        self,
        tmp_path: Path,
    ) -> None:
        wav_path = tmp_path / "mono.wav"
        sample_rate = 16_000
        mono_signal = np.array([100, -200, 300, -400], dtype=np.int16)
        scipy.io.wavfile.write(wav_path, sample_rate, mono_signal)

        signal, loaded_rate = read(str(wav_path))

        expected = mono_signal[:, np.newaxis]
        assert loaded_rate == sample_rate
        assert signal.shape == expected.shape
        assert signal.dtype == np.int16
        np.testing.assert_array_equal(signal, expected)

    def test_read_preserves_stereo_signal_shape_values_and_sample_rate(
        self,
        tmp_path: Path,
    ) -> None:
        wav_path = tmp_path / "stereo.wav"
        sample_rate = 48_000
        stereo_signal = np.array(
            [
                [1000, -1000],
                [500, -500],
                [0, 0],
            ],
            dtype=np.int16,
        )
        scipy.io.wavfile.write(wav_path, sample_rate, stereo_signal)

        signal, loaded_rate = read(wav_path)

        assert loaded_rate == sample_rate
        assert signal.shape == stereo_signal.shape
        assert signal.dtype == np.int16
        np.testing.assert_array_equal(signal, stereo_signal)
