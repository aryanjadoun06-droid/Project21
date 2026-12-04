"""Offline text-to-speech summary service using pyttsx3."""

from __future__ import annotations

from pathlib import Path
import secrets

from app.models.schemas import VoiceSummaryResponse


class VoiceService:
    """Synthesizes offline WAV speech summaries without cloud TTS APIs."""

    def __init__(self, reports_dir: Path) -> None:
        self.reports_dir = reports_dir
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def synthesize_summary(self, text: str) -> VoiceSummaryResponse:
        """Render speech locally via pyttsx3; degrade gracefully if audio drivers are absent."""
        clean_text = " ".join(text.split())
        if not clean_text:
            clean_text = "No summary text was provided for voice playback."

        voice_id = f"voice_{secrets.token_hex(6)}"
        output_path = self.reports_dir / f"{voice_id}.wav"

        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            engine.save_to_file(clean_text, str(output_path))
            engine.runAndWait()
            engine.stop()

            if output_path.is_file() and output_path.stat().st_size > 44:
                return VoiceSummaryResponse(
                    voice_id=voice_id,
                    audio_available=True,
                    audio_url=f"/api/voice/{voice_id}",
                    spoken_text=clean_text,
                    engine="pyttsx3_offline",
                    detail="Offline WAV audio summary generated locally.",
                )

            return VoiceSummaryResponse(
                voice_id=None,
                audio_available=False,
                audio_url=None,
                spoken_text=clean_text,
                engine="pyttsx3_unavailable",
                detail="Offline TTS engine ran but produced no audio file; text summary returned.",
            )
        except Exception as exc:
            output_path.unlink(missing_ok=True)
            return VoiceSummaryResponse(
                voice_id=None,
                audio_available=False,
                audio_url=None,
                spoken_text=clean_text,
                engine="text_fallback",
                detail=f"Offline TTS audio unavailable in this environment ({exc}); text summary returned.",
            )
