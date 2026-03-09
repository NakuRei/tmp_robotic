"""Example of simulating packet loss in VoIP audio processing."""

if __name__ == "__main__":
    import robotic

    speech_filepath = "data/g_08.wav"

    audio_container = robotic.audio.model.AudioContainer.from_wav(
        speech_filepath
    )

    packet_loss_processor = robotic.audio.processor.VoipPacketLoss(
        loss_model=robotic.audio.processor.GilbertElliottPacketLoss(
            loss_rate=0.10,
            mean_burst_length=3.0,
            seed=42,
        ),
        concealment=robotic.audio.processor.PitchRepeatConcealment(
            decay_per_frame=0.9,
        ),
        crossfade_ms=5.0,
    )
    processor = robotic.audio.processor.AudioProcessorChain(
        [
            robotic.audio.processor.SegmentProcessor(
                packet_loss_processor,
                start_sec=5.0,
                end_sec=7.0,
            ),
            robotic.audio.processor.SegmentProcessor(
                packet_loss_processor,
                start_sec=10.0,
                end_sec=12.0,
            ),
        ]
    )
    degraded = processor.process(audio_container)
    degraded.save_to_wav("data/robotic_gilbert_elliott.wav")

    packet_loss_processor = robotic.audio.processor.VoipPacketLoss(
        loss_model=robotic.audio.processor.IndependentPacketLoss(
            loss_rate=0.10,
            seed=42,
        ),
        concealment=robotic.audio.processor.PitchRepeatConcealment(
            decay_per_frame=1.0
        ),
        crossfade_ms=0.0,
    )
    processor = robotic.audio.processor.AudioProcessorChain(
        [
            robotic.audio.processor.SegmentProcessor(
                packet_loss_processor,
                start_sec=5.0,
                end_sec=7.0,
            ),
            robotic.audio.processor.SegmentProcessor(
                packet_loss_processor,
                start_sec=10.0,
                end_sec=12.0,
            ),
        ]
    )
    degraded = processor.process(audio_container)
    degraded.save_to_wav("data/robotic_independent_loss.wav")
