"""Example of sustained LPC-vocoder speech processing."""

if __name__ == "__main__":
    from pathlib import Path

    import robotic

    input_filepath = Path("data/g_08.wav")
    output_filepath = Path("outputs/lpc_vocoder.wav")
    output_filepath.parent.mkdir(parents=True, exist_ok=True)

    audio_container = robotic.audio.model.AudioContainer.from_wav(
        input_filepath
    )
    processor = robotic.audio.processor.LpcVocoder(
        prediction_order=16,
        frame_duration_ms=20.0,
        frame_hop_ms=10.0,
        pre_emphasis=0.95,
        mix=1.0,
    )
    processed = processor.process(audio_container)
    processed.save_to_wav(output_filepath)
