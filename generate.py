#!/usr/bin/env python3
"""
MusicGen melody-conditioned music generator.
Reads config.json, downloads a YouTube segment, and generates a full track.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def parse_timestamp(ts: str) -> float:
    """Convert 'm:ss' or 'ss' string to seconds."""
    parts = ts.strip().split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(parts[0])


def download_segment(url: str, start: str, end: str, out_path: str) -> None:
    start_sec = parse_timestamp(start)
    end_sec = parse_timestamp(end)
    duration = end_sec - start_sec

    if duration <= 0:
        raise ValueError(f"end ({end}) must be after start ({start})")

    print(f"Downloading segment {start}–{end} ({duration:.1f}s)...")

    with tempfile.TemporaryDirectory() as tmp:
        raw_path = os.path.join(tmp, "raw.%(ext)s")

        subprocess.run(
            [
                "yt-dlp",
                "--format", "bestaudio",
                "--extract-audio",
                "--audio-format", "wav",
                "--audio-quality", "0",
                "--output", raw_path,
                "--no-playlist",
                url,
            ],
            check=True,
        )

        raw_files = list(Path(tmp).glob("raw.*"))
        if not raw_files:
            raise RuntimeError("yt-dlp produced no output file")
        raw_file = str(raw_files[0])

        print("Trimming segment with ffmpeg...")
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", raw_file,
                "-ss", str(start_sec),
                "-t", str(duration),
                "-ar", "32000",   # MusicGen expects 32kHz
                "-ac", "1",       # mono
                out_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    print(f"Segment saved to {out_path}")


def generate(config: dict, segment_path: str) -> None:
    print("Loading MusicGen model (first run downloads ~1.5 GB)...")

    import soundfile as sf
    import torch
    import torchaudio
    from audiocraft.models import MusicGen
    from audiocraft.data.audio import audio_write

    # Use MPS on Apple Silicon if available, else CPU
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    model = MusicGen.get_pretrained(config["model"], device=device)
    model.set_generation_params(duration=config["duration_seconds"])

    # Codec decoder is memory-intensive for long durations; keep it on CPU
    # so the MPS OOM doesn't hit during the decode step.
    # Also patch generate_audio to move generated tokens to CPU before decoding,
    # since the LM runs on MPS but the codec must run on CPU.
    if device == "mps":
        import types
        model.compression_model = model.compression_model.to("cpu")

        def _patched_generate_audio(self, gen_tokens: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return self.compression_model.decode(gen_tokens.to("cpu"), None)

        model.generate_audio = types.MethodType(_patched_generate_audio, model)

    audio_data, sr = sf.read(segment_path)
    if audio_data.ndim == 1:
        audio_data = audio_data[None, :]  # (1, T)
    else:
        audio_data = audio_data.T         # (C, T)
    melody = torch.from_numpy(audio_data).float()

    print(f"Generating {config['duration_seconds']}s of audio...")
    wav = model.generate_with_chroma(
        descriptions=[config["prompt"]],
        melody_wavs=melody.unsqueeze(0).to(device),
        melody_sample_rate=sr,
        progress=True,
    )

    out = Path(config["output_file"])
    audio_write(
        str(out.with_suffix("")),   # audio_write appends .wav itself
        wav[0].cpu(),
        model.sample_rate,
        strategy="loudness",
    )
    print(f"Output written to {out.with_suffix('.wav')}")


def main() -> None:
    config_path = Path(__file__).parent / "config.json"
    if not config_path.exists():
        print(f"config.json not found at {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path) as f:
        config = json.load(f)

    required = ["youtube_url", "start", "end", "prompt", "duration_seconds", "output_file", "model"]
    missing = [k for k in required if k not in config]
    if missing:
        print(f"Missing config keys: {missing}", file=sys.stderr)
        sys.exit(1)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        segment_path = tmp.name

    try:
        download_segment(config["youtube_url"], config["start"], config["end"], segment_path)
        generate(config, segment_path)
    finally:
        if os.path.exists(segment_path):
            os.unlink(segment_path)


if __name__ == "__main__":
    main()
