"""Example of robotic with a vocoder."""

if __name__ == "__main__":
    import robotic

    speech_filepath = "data/g_08.wav"

    audio_container = robotic.audio.model.AudioContainer.from_wav(
        speech_filepath
    )

    vocoder_carrier = robotic.audio.processor.SawtoothCarrier(
        frequency_hz=100.0,
    )
    vocoder = robotic.audio.processor.ChannelVocoder(
        carrier_waveform=vocoder_carrier,
        n_bands=16,
        frequency_range_hz=(80.0, 8000.0),
        envelope_smoothing_ms=10.0,
        mix=0.2,
    )
    processor = robotic.audio.processor.AudioProcessorChain(
        [
            robotic.audio.processor.SegmentProcessor(
                vocoder,
                start_sec=5.0,
                end_sec=7.0,
            ),
            robotic.audio.processor.SegmentProcessor(
                vocoder,
                start_sec=10.0,
                end_sec=12.0,
            ),
        ]
    )
    processed = processor.process(audio_container)
    processed.save_to_wav("data/robotic_vocoder.wav")
