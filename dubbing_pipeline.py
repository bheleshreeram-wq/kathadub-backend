"""
KathaDub Studio — Automated 6-Character Nepali Dubbing & FFmpeg Export Pipeline
Uses 100% free edge-tts (ne-NP-SagarNeural & ne-NP-HemkalaNeural) + FFmpeg.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict

import edge_tts


@dataclass(frozen=True)
class VoiceSpec:
    edge_voice: str
    pitch: str
    rate: str
    ffmpeg_pitch_factor: float
    ffmpeg_tempo: float


VOICE_MAP: Dict[str, VoiceSpec] = {
    "Male_Hero": VoiceSpec("ne-NP-SagarNeural", "+0%", "+0%", 1.00, 1.00),
    "Male_Villain_Elder": VoiceSpec("ne-NP-SagarNeural", "-12%", "-10%", 0.88, 0.90),
    "Male_Young_Boy": VoiceSpec("ne-NP-SagarNeural", "+12%", "+8%", 1.12, 1.06),
    "Female_Heroine": VoiceSpec("ne-NP-HemkalaNeural", "+0%", "+0%", 1.00, 1.00),
    "Female_Mother_Elder": VoiceSpec("ne-NP-HemkalaNeural", "-10%", "-8%", 0.90, 0.92),
    "Female_Young_Girl": VoiceSpec("ne-NP-HemkalaNeural", "+15%", "+10%", 1.15, 1.08),
}


def format_srt_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def build_srt(lines: List[dict]) -> str:
    blocks = []
    for idx, line in enumerate(lines, start=1):
        start = format_srt_time(float(line["startSec"]))
        end = format_srt_time(float(line["endSec"]))
        text = str(line["nepaliText"]).strip()
        blocks.append(f"{idx}\n{start} --> {end}\n{text}")
    return "\n\n".join(blocks) + "\n"


async def synthesize_line_edge_tts(
    text: str,
    speaker: str,
    output_mp3: Path,
) -> Path:
    """Generate a single Nepali voice line using Microsoft edge-tts."""
    spec = VOICE_MAP.get(speaker, VOICE_MAP["Male_Hero"])
    communicate = edge_tts.Communicate(
        text=text,
        voice=spec.edge_voice,
        rate=spec.rate,
        pitch=spec.pitch,
    )
    await communicate.save(str(output_mp3))
    return output_mp3


def extract_me_audio_bed(source_video: Path, me_output: Path) -> None:
    """
    Preserve Music & Effects (M&E) using FFmpeg vocal-reduction stereotools
    plus gentle EQ ducking so background scores remain intact.
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", str(source_video),
        "-vn",
        "-af", "stereotools=mlev=0.015625,highpass=f=100,lowpass=f=9000,volume=0.82",
        "-ar", "48000", "-ac", "2",
        str(me_output),
    ]
    subprocess.run(cmd, check=True)


def mix_dub_with_sidechain_ducking(
    me_bed_wav: Path,
    dub_track_wav: Path,
    mixed_output_wav: Path,
    total_duration: float | None = None,
) -> None:
    """Automatically duck original M&E bed beneath spoken Nepali dialogue across the full movie."""
    cmd = [
        "ffmpeg", "-y",
        "-i", str(me_bed_wav),
        "-i", str(dub_track_wav),
        "-filter_complex",
        "[0:a][1:a]sidechaincompress=threshold=0.03:ratio=8:attack=15:release=250[ducked];"
        "[ducked][1:a]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[out]",
        "-map", "[out]",
    ]
    if total_duration and total_duration > 0:
        cmd.extend(["-t", f"{total_duration:.2f}"])
    cmd.extend(["-ar", "48000", "-ac", "2", str(mixed_output_wav)])
    subprocess.run(cmd, check=True)


def extract_best_thumbnail(
    source_video: Path,
    output_jpg: Path,
    duration_sec: float = 0.0,
) -> Path:
    """Extract the sharpest representative frame from the movie as a 1280x720 poster thumbnail."""
    seek_sec = max(1.0, min(duration_sec * 0.22, 180.0)) if duration_sec > 5 else 1.0
    vf = (
        "thumbnail=n=60,"
        "scale='min(1280,iw)':720:force_original_aspect_ratio=decrease,"
        "pad=1280:720:(ow-iw)/2:(oh-ih)/2"
    )
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{seek_sec:.2f}",
        "-i", str(source_video),
        "-vf", vf,
        "-frames:v", "1",
        "-q:v", "2",
        "-threads", "2",
        str(output_jpg),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if proc.returncode != 0 or not output_jpg.exists() or output_jpg.stat().st_size < 1000:
        # Simpler fallback at 1s if thumbnail filter hits a very short clip
        subprocess.run([
            "ffmpeg", "-y",
            "-ss", "0.5",
            "-i", str(source_video),
            "-vf", "scale='min(1280,iw)':720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2",
            "-frames:v", "1",
            "-q:v", "2",
            "-threads", "2",
            str(output_jpg),
        ], check=True)
    return output_jpg


def render_monetization_safe_exports(
    source_video: Path,
    mixed_audio: Path,
    srt_file: Path,
    output_dir: Path,
    watermark_text: str = "KathaDub OTT · Nepali Exclusive",
    hook_start_sec: float = 0.0,
    hook_duration_sec: float = 60.0,
    total_duration_sec: float = 0.0,
) -> Dict[str, Path]:
    """
    Render (512MB RAM optimized: -preset ultrafast -crf 28 -threads 2, 720p HD):
      1. Final_Nepali_Dubbed_HD.mp4 (Full-length H.264 1280x720 + burned-in Nepali subtitles + corner watermark)
      2. Viral_60s_Promo_Clip.mp4 (9:16 720x1280 vertical Reels/Shorts clip)
      3. thumbnail.jpg (Sharpest movie frame poster)
      4. Nepali_Subtitles.srt
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    final_hd = output_dir / "Final_Nepali_Dubbed_HD.mp4"
    promo_clip = output_dir / "Viral_60s_Promo_Clip.mp4"
    thumb_jpg = output_dir / "thumbnail.jpg"

    safe_srt = str(srt_file).replace(":", "\\:")
    font_path = os.getenv("DEVANAGARI_FONT_PATH", "Noto Sans Devanagari")

    hd_vf = (
        f"scale='min(1280,iw)':720:force_original_aspect_ratio=decrease,"
        f"pad=1280:720:(ow-iw)/2:(oh-ih)/2,"
        f"subtitles='{safe_srt}':force_style='FontName={font_path},FontSize=20,"
        f"PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2,MarginV=34',"
        f"drawtext=text='{watermark_text}':x=w-tw-24:y=22:fontsize=16:"
        f"fontcolor=white@0.55:box=1:boxcolor=black@0.35:boxborderw=6"
    )

    subprocess.run([
        "ffmpeg", "-y",
        "-i", str(source_video),
        "-i", str(mixed_audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-vf", hd_vf,
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-threads", "2", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(final_hd),
    ], check=True)

    # Vertical 9:16 Reels / Shorts promo clip with blurred background fill
    promo_vf = (
        f"scale='min(1280,iw)':720:force_original_aspect_ratio=decrease,split[bg][fg];"
        f"[bg]scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,boxblur=14:6[bgb];"
        f"[fg]scale=720:-2[fgs];"
        f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,"
        f"subtitles='{safe_srt}':force_style='FontName={font_path},FontSize=18,"
        f"PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2,MarginV=90',"
        f"drawtext=text='{watermark_text}':x=(w-tw)/2:y=72:fontsize=18:"
        f"fontcolor=white@0.78:box=1:boxcolor=black@0.40:boxborderw=8"
    )

    subprocess.run([
        "ffmpeg", "-y",
        "-ss", str(hook_start_sec),
        "-t", str(min(60.0, hook_duration_sec)),
        "-i", str(source_video),
        "-ss", str(hook_start_sec),
        "-t", str(min(60.0, hook_duration_sec)),
        "-i", str(mixed_audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-filter_complex", promo_vf,
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-threads", "2", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(promo_clip),
    ], check=True)

    extract_best_thumbnail(source_video, thumb_jpg, duration_sec=total_duration_sec or hook_duration_sec)

    return {
        "hd_video": final_hd,
        "promo_video": promo_clip,
        "thumbnail": thumb_jpg,
        "srt": srt_file,
    }


async def run_batch_tts(lines: List[dict], work_dir: Path) -> List[Path]:
    """Synthesize every line of the Nepali script sequentially or concurrently."""
    work_dir.mkdir(parents=True, exist_ok=True)
    outputs: List[Path] = []
    for idx, line in enumerate(lines, start=1):
        out = work_dir / f"line_{idx:03d}_{line['speaker']}.mp3"
        await synthesize_line_edge_tts(line["nepaliText"], line["speaker"], out)
        outputs.append(out)
    return outputs
