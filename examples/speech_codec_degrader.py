"""Example of sustained speech-codec-style degradation."""

if __name__ == "__main__":
    from pathlib import Path

    import robotic

    input_filepath = Path("data/g_08.wav")
    output_filepath = Path("outputs/speech_codec_degrader.wav")
    output_filepath.parent.mkdir(parents=True, exist_ok=True)

    audio_container = robotic.audio.model.AudioContainer.from_wav(
        input_filepath
    )
    processor = robotic.audio.processor.SpeechCodecDegrader(
        prediction_order=12,
        frame_duration_ms=20.0,
        frame_hop_ms=10.0,
        voice_band_hz=(300.0, 3400.0),
        quantization_bits=6,
        pre_emphasis=0.95,
        mix=1.0,
    )
    processed = processor.process(audio_container)
    processed.save_to_wav(output_filepath)
