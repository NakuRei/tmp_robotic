"""Example of robotic with a ring modulator."""

if __name__ == "__main__":
    import robotic

    speech_filepath = "data/g_08.wav"

    audio_container = robotic.audio.model.AudioContainer.from_wav(
        speech_filepath
    )

    ring_modulator = robotic.audio.processor.RingModulator(
        carrier_frequency_hz=30.0,
        mix=0.3,
    )
    processor = robotic.audio.processor.AudioProcessorChain(
        [
            robotic.audio.processor.SegmentProcessor(
                ring_modulator,
                start_sec=5.0,
                end_sec=7.0,
            ),
            robotic.audio.processor.SegmentProcessor(
                ring_modulator,
                start_sec=10.0,
                end_sec=12.0,
            ),
        ]
    )
    degraded = processor.process(audio_container)
    degraded.save_to_wav("data/robotic_ring_modulator.wav")
