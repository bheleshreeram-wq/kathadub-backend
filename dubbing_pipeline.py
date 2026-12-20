"""
KathaDub Studio — Automated 6-Character Nepali Dubbing & FFmpeg Export Pipeline
Uses 100% free edge-tts (ne-NP-SagarNeural & ne-NP-HemkalaNeural) + FFmpeg.
"""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional
from urllib.parse import urlparse

import edge_tts


@dataclass(frozen=True)
class VoiceSpec:
    edge_voice: str
    pitch: str
    rate: str
    ffmpeg_pitch_factor: float
    ffmpeg_tempo: float


VOICE_MAP: Dict[str, VoiceSpec] = {
    "Male_Hero": VoiceSpec("ne-NP-SagarNeural", "+0Hz", "+0%", 1.00, 1.00),
    "Male_Villain_Elder": VoiceSpec("ne-NP-SagarNeural", "-12Hz", "-10%", 0.88, 0.90),
    "Male_Young_Boy": VoiceSpec("ne-NP-SagarNeural", "+12Hz", "+8%", 1.12, 1.06),
    "Female_Heroine": VoiceSpec("ne-NP-HemkalaNeural", "+0Hz", "+0%", 1.00, 1.00),
    "Female_Mother_Elder": VoiceSpec("ne-NP-HemkalaNeural", "-10Hz", "-8%", 0.90, 0.92),
    "Female_Young_Girl": VoiceSpec("ne-NP-HemkalaNeural", "+15Hz", "+10%", 1.15, 1.08),
}


def sanitize_edge_pitch(raw_pitch: str | None) -> str:
    """
    edge-tts strictly requires pitch in signed Hz format (e.g. '+0Hz', '+12Hz', '-12Hz')
    and raises ValueError on '%' values like '+0%'. Convert any '%' or unsigned value cleanly.
    """
    value = str(raw_pitch or "").strip()
    if not value:
        return "+0Hz"
    # Replace trailing '%' with 'Hz'
    match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*(?:Hz|hz|HZ|%)?", value)
    if not match:
        return "+0Hz"
    num = int(round(float(match.group(1))))
    if num > 0:
        return f"+{num}Hz"
    if num < 0:
        return f"{num}Hz"
    return "+0Hz"


def download_with_aria2c(url: str, dest: Path) -> bool:
    """Download an Archive.org HTTPS MP4 using 16 parallel aria2c connections."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not (host == "archive.org" or host.endswith(".archive.org")):
        raise ValueError("Only HTTPS archive.org URLs are permitted for aria2c downloads.")

    aria2_bin = shutil.which("aria2c")
    if not aria2_bin:
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        try:
            dest.unlink()
        except OSError:
            pass

    cmd = [
        aria2_bin,
        "-x", "16",
        "-s", "16",
        "-k", "1M",
        "--file-allocation=none",
        "--max-tries=3",
        "--retry-wait=2",
        "--connect-timeout=20",
        "--timeout=180",
        "--allow-overwrite=true",
        "--auto-file-renaming=false",
        "--summary-interval=0",
        "--console-log-level=warn",
        "--user-agent=KathaDubStudio/2.0",
        "-d", str(dest.parent),
        "-o", dest.name,
        "--",
        url,
    ]
    try:
        proc = subprocess.run(cmd, timeout=600, check=False)
        return proc.returncode == 0 and dest.exists() and dest.stat().st_size >= 50_000
    except Exception:
        return False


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
    """Generate a single Nepali voice line using Microsoft edge-tts with strict Hz pitch."""
    spec = VOICE_MAP.get(speaker, VOICE_MAP["Male_Hero"])
    safe_pitch = sanitize_edge_pitch(spec.pitch)
    communicate = edge_tts.Communicate(
        text=text,
        voice=spec.edge_voice,
        rate=spec.rate,
        pitch=safe_pitch,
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
    watermark_text: str = "Ramailo+ · Nepali Exclusive",
    hook_start_sec: float = 0.0,
    hook_duration_sec: float = 60.0,
    total_duration_sec: float = 0.0,
    fast_audio_swap: bool = True,
) -> Dict[str, Path]:
    """
    Render cloud-optimized export package:
      1. Final_Nepali_Dubbed_HD.mp4 — Fast Audio-Swap (-c:v copy) copies original video frames
         in ~10s with zero re-encode overhead, falling back to ultrafast libx264 only if needed.
      2. Viral_60s_Promo_Clip.mp4 — 9:16 720x1280 vertical Reels/Shorts clip (<=60s, burned-in subs).
      3. thumbnail.jpg — Sharpest movie frame poster.
      4. Nepali_Subtitles.srt — Full companion Devanagari subtitle track.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    final_hd = output_dir / "Final_Nepali_Dubbed_HD.mp4"
    promo_clip = output_dir / "Viral_60s_Promo_Clip.mp4"
    thumb_jpg = output_dir / "thumbnail.jpg"

    safe_srt = str(srt_file).replace(":", "\\:")
    font_path = os.getenv("DEVANAGARI_FONT_PATH", "Noto Sans Devanagari")

    swapped_ok = False
    if fast_audio_swap:
        swap_proc = subprocess.run([
            "ffmpeg", "-y",
            "-i", str(source_video),
            "-i", str(mixed_audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            str(final_hd),
        ], check=False)
        swapped_ok = swap_proc.returncode == 0 and final_hd.exists() and final_hd.stat().st_size >= 50_000

    if not swapped_ok:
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

    # Vertical 9:16 Reels / Shorts promo clip with blurred background fill (<=60s, fast)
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
        "fast_audio_swap_used": swapped_ok,  # type: ignore[dict-item]
    }


async def run_batch_tts(
    lines: List[dict],
    work_dir: Path,
    concurrency: int = 8,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> List[Path]:
    """Synthesize Nepali script lines concurrently with a bounded semaphore, preserving order."""
    work_dir.mkdir(parents=True, exist_ok=True)
    total = len(lines)
    sem = asyncio.Semaphore(max(1, concurrency))
    completed = 0
    lock = asyncio.Lock()

    async def _worker(idx: int, line: dict) -> Path:
        nonlocal completed
        speaker = str(line.get("speaker") or "Male_Hero")
        out = work_dir / f"line_{idx:03d}_{speaker}.mp3"
        async with sem:
            await synthesize_line_edge_tts(str(line["nepaliText"]), speaker, out)
        async with lock:
            completed += 1
            if on_progress is not None:
                on_progress(completed, total)
        return out

    tasks = [_worker(idx, line) for idx, line in enumerate(lines, start=1)]
    return list(await asyncio.gather(*tasks))
