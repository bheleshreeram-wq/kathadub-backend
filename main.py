"""
KathaDub Studio — Zero-Budget FastAPI Backend (Hugging Face Spaces Ready)
Runs on port 7860 with CORS enabled for mobile & desktop browsers.
Features:
  - Live Internet Archive MP4 discovery (HD + Fast Preview URLs)
  - Optional HTTP 206 byte-range stream proxy fallback
  - Gemini 2.5 Flash 5-star Nepali audience curation
  - 6-Character Nepali edge-tts previews (ne-NP-SagarNeural & ne-NP-HemkalaNeural)
  - Full FFmpeg M&E preservation, Nepali Devanagari subtitle burn-in, watermark,
    Final_Nepali_Dubbed_HD.mp4, Viral_60s_Promo_Clip.mp4 & Nepali_Subtitles.srt
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

from dubbing_pipeline import (
    VOICE_MAP,
    build_srt,
    extract_me_audio_bed,
    mix_dub_with_sidechain_ducking,
    render_monetization_safe_exports,
    synthesize_line_edge_tts,
)

app = FastAPI(title="KathaDub Studio Cloud API", version="2.1.0")

# Open CORS so mobile & desktop web studio clients can connect to this Cloud Backend URL
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

EXPORT_DIR = Path(tempfile.gettempdir()) / "kathadub_fastapi_exports"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_JOBS: Dict[str, Dict[str, Any]] = {}

ALLOWED_EXPORT_FILES: Dict[str, str] = {
    "Final_Nepali_Dubbed_HD.mp4": "video/mp4",
    "Viral_60s_Promo_Clip.mp4": "video/mp4",
    "Nepali_Subtitles.srt": "text/plain; charset=utf-8",
    "thumbnail.jpg": "image/jpeg",
}


def _update_job(job_id: str, **fields: Any) -> Dict[str, Any]:
    job = EXPORT_JOBS.setdefault(job_id, {"job_id": job_id, "jobId": job_id})
    job.update(fields)
    job["updatedAt"] = datetime.now(timezone.utc).isoformat()
    job_dir = EXPORT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    try:
        (job_dir / "job.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return job

NEPALI_THEMES = [
    "Rich-Poor Romance (धनी-गरिब प्रेमकथा)",
    "Revenge & Betrayal (बदला र न्याय)",
    "Family Drama & Sacrifice (पारिवारिक एकता र त्याग)",
    "Opening Hook & Suspense (सुरुमै ध्यान तान्ने रहस्य)",
    "Hidden Identity / Secret CEO (गोप्य पहिचान)",
    "Heartbreak & Melodrama (असफल प्रेम र विछोड)",
    "Light Comedy & Rom-Com (हास्यव्यङ्ग्य र रमाइलो)",
    "Social & Inspirational (सामाजिक सन्देश र सङ्घर्ष)",
    "Fantasy & Time-Travel (अलौकिक शक्ति र काल्पनिक)",
    "Kids & Moral Animation (बालबालिका र नैतिक शिक्षा)",
]


def get_gemini_client(api_key_header: Optional[str] = None) -> genai.Client:
    key = api_key_header or os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(status_code=400, detail="Missing GEMINI_API_KEY environment variable.")
    return genai.Client(api_key=key)


class CurateRequest(BaseModel):
    title: str
    region: str
    synopsis: str
    transcriptSnippet: str


class ScriptLineRequest(BaseModel):
    id: Optional[str] = None
    index: Optional[int] = None
    startSec: float
    endSec: float
    speaker: str = "Male_Hero"
    emotion: str = "dramatic"
    sourceText: str = ""
    nepaliText: str


class TtsPreviewRequest(BaseModel):
    text: str
    speaker: str = "Male_Hero"


class ExportRequest(BaseModel):
    videoTitle: Optional[str] = None
    video_title: Optional[str] = None
    posterUrl: Optional[str] = None
    poster_url: Optional[str] = None
    sourceVideoUrl: Optional[str] = None
    source_video_url: Optional[str] = None
    durationSec: Optional[float] = None
    duration_sec: Optional[float] = None
    lines: List[ScriptLineRequest]


def _validate_archive_url(raw_url: str) -> str:
    parsed = urlparse(raw_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not (host == "archive.org" or host.endswith(".archive.org")):
        raise HTTPException(status_code=400, detail="Only HTTPS archive.org URLs are permitted.")
    return raw_url


async def _download_archive_mp4(url: str, dest: Path) -> None:
    """Stream-download the full real Archive.org MP4 to disk following CDN redirects safely."""
    safe_url = _validate_archive_url(url)
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=httpx.Timeout(30.0, read=300.0),
        headers={"User-Agent": "KathaDubStudio/2.0"},
    ) as client:
        async with client.stream("GET", safe_url) as resp:
            if resp.status_code >= 400:
                raise HTTPException(
                    status_code=502,
                    detail=f"Could not download source movie from Archive.org (HTTP {resp.status_code}).",
                )
            _validate_archive_url(str(resp.url))
            with dest.open("wb") as out:
                async for chunk in resp.aiter_bytes(chunk_size=1024 * 256):
                    out.write(chunk)


def _probe_video_meta(video_path: Path) -> tuple[float, bool]:
    """Return (duration_sec, has_audio) for the downloaded MP4 using ffprobe."""
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        info = json.loads(proc.stdout or "{}")
        duration = float(info.get("format", {}).get("duration") or 0.0)
        streams = info.get("streams") or []
        has_audio = any(s.get("codec_type") == "audio" for s in streams)
        return (duration if duration > 0 else 0.0, has_audio)
    except Exception:
        return (0.0, False)


@app.get("/")
def root():
    return {
        "service": "KathaDub Studio Cloud Backend",
        "status": "ok",
        "health": "/api/health",
        "keepAlive": "/api/keep-alive",
        "docs": "/docs",
    }


async def _ping_supabase() -> str:
    """Perform lightweight SELECT id FROM ott_catalog LIMIT 1 to prevent Supabase 7-day inactivity pause."""
    supabase_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not supabase_url or not supabase_key:
        return "unconfigured"
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(
                f"{supabase_url}/rest/v1/ott_catalog",
                params={"select": "id", "limit": "1"},
                headers={
                    "apikey": supabase_key,
                    "Authorization": f"Bearer {supabase_key}",
                },
            )
            if 200 <= resp.status_code < 300:
                return "active"
            return f"error_{resp.status_code}"
    except Exception:
        return "unreachable"


@app.get("/api/keep-alive")
async def keep_alive():
    """Single Cron-job.org ping endpoint to keep both Render and Supabase awake 24/7."""
    supabase_status = await _ping_supabase()
    return {
        "status": "ok",
        "render": "awake",
        "supabase": supabase_status,
    }


@app.get("/api/health")
async def health():
    supabase_status = await _ping_supabase()
    return {
        "status": "ok",
        "render": "awake",
        "supabase": supabase_status,
        "platform": "render-hf-cloud",
        "geminiModel": "gemini-2.5-flash",
        "ttsEngine": "edge-tts",
        "ffmpegAvailable": _has_ffmpeg(),
        "voices": list(VOICE_MAP.keys()),
    }


def _has_ffmpeg() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False


@app.get("/api/stream-proxy")
async def stream_proxy(url: str, request: Request):
    """Optional local fallback: stream archive.org MP4 with HTTP 206 Partial Content byte-range support."""
    target = _validate_archive_url(url)
    req_headers = {"User-Agent": "KathaDubStudio/2.0"}
    range_header = request.headers.get("range")
    if range_header:
        req_headers["Range"] = range_header

    client = httpx.AsyncClient(follow_redirects=True, timeout=httpx.Timeout(30.0, read=None))
    upstream_req = client.build_request("GET", target, headers=req_headers)
    upstream_resp = await client.send(upstream_req, stream=True)
    _validate_archive_url(str(upstream_resp.url))

    if upstream_resp.status_code not in (200, 206):
        await upstream_resp.aclose()
        await client.aclose()
        raise HTTPException(status_code=upstream_resp.status_code, detail="Upstream MP4 stream error.")

    resp_headers = {
        "Accept-Ranges": "bytes",
        "Content-Type": upstream_resp.headers.get("content-type", "video/mp4"),
        "Cache-Control": "public, max-age=3600",
    }
    if "content-range" in upstream_resp.headers:
        resp_headers["Content-Range"] = upstream_resp.headers["content-range"]
    if "content-length" in upstream_resp.headers:
        resp_headers["Content-Length"] = upstream_resp.headers["content-length"]

    async def body_iterator():
        try:
            async for chunk in upstream_resp.aiter_bytes(chunk_size=1024 * 256):
                yield chunk
        finally:
            await upstream_resp.aclose()
            await client.aclose()

    return StreamingResponse(body_iterator(), status_code=upstream_resp.status_code, headers=resp_headers)


@app.get("/api/discover")
async def discover(query: str = "drama OR thriller OR animation", rows: int = 8):
    """Fetch playable MP4 copyright-free videos from Internet Archive with HD + Fast Preview URLs."""
    url = "https://archive.org/advancedsearch.php"
    params = {
        "q": f'({query}) AND mediatype:movies AND format:MPEG4 AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*) -title:test',
        "fl[]": ["identifier", "title", "description", "downloads", "year", "avg_rating"],
        "sort[]": "downloads desc",
        "rows": rows,
        "output": "json",
    }
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        docs = resp.json().get("response", {}).get("docs", [])
        items = []
        for doc in docs:
            ident = doc.get("identifier")
            if not ident:
                continue
            meta_resp = await client.get(f"https://archive.org/metadata/{ident}/files")
            if meta_resp.status_code != 200:
                continue
            files = meta_resp.json().get("result", [])
            mp4s = [f for f in files if str(f.get("name", "")).lower().endswith(".mp4")]
            if not mp4s:
                continue
            best_hd = max(mp4s, key=lambda f: int(f.get("height") or 0))
            best_preview = min(mp4s, key=lambda f: int(f.get("size") or 9999999999))
            items.append({
                "identifier": ident,
                "title": doc.get("title"),
                "description": doc.get("description"),
                "downloads": doc.get("downloads"),
                "videoUrl": f"https://archive.org/download/{ident}/{best_hd['name']}",
                "previewVideoUrl": f"https://archive.org/download/{ident}/{best_preview['name']}",
                "sourceUrl": f"https://archive.org/details/{ident}",
                "posterUrl": f"https://archive.org/services/img/{ident}",
            })
    return {"docs": items}


@app.post("/api/curate")
def curate_video(payload: CurateRequest, x_gemini_key: Optional[str] = Header(default=None)):
    """Rate a video out of 5.0 stars across the 10 Nepali Audience Themes."""
    client = get_gemini_client(x_gemini_key)
    prompt = f"""
You are the chief Nepali OTT Content Curator.
Rate this video strictly out of 5.0 Stars across all 10 Nepali Audience Themes:
{json.dumps(NEPALI_THEMES, ensure_ascii=False)}

Video Title: {payload.title}
Region: {payload.region}
Synopsis: {payload.synopsis}
Opening Transcript: {payload.transcriptSnippet}

Return valid JSON only with keys:
- overallRating (float 0.0 to 5.0)
- passesGate (boolean: true ONLY if overallRating >= 4.5)
- nepaliViralSummary (2-3 natural Nepali sentences explaining why it will go viral in Nepal)
- hookStartSec (integer)
- hookEndSec (integer)
- themeScores (array of objects with theme, score)
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(response.text)


@app.post("/api/tts/preview")
async def tts_preview(payload: TtsPreviewRequest):
    """Synthesize a real Nepali voice preview via edge-tts."""
    out_file = EXPORT_DIR / f"preview_{uuid.uuid4().hex}.mp3"
    await synthesize_line_edge_tts(payload.text, payload.speaker, out_file)
    return FileResponse(str(out_file), media_type="audio/mpeg", filename=out_file.name)


async def _run_export_job(
    job_id: str,
    video_title: str,
    raw_source_url: str,
    line_dicts: List[dict],
) -> None:
    """Async background render worker (512MB RAM friendly)."""
    job_dir = EXPORT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    try:
        _update_job(job_id, status="running", progress_pct=10, progressPct=10, stage="Downloading real HD movie from Archive.org...")
        source_video = job_dir / "source_movie.mp4"
        await _download_archive_mp4(raw_source_url, source_video)
        if not source_video.exists() or source_video.stat().st_size < 50_000:
            raise RuntimeError("Downloaded source MP4 is empty or corrupted.")

        probed_duration, has_audio = _probe_video_meta(source_video)
        max_line_end = max(float(l["endSec"]) for l in line_dicts) + 1.5
        total_duration = probed_duration if probed_duration > 0 else max(8.0, max_line_end)

        _update_job(
            job_id,
            status="running",
            progress_pct=28,
            progressPct=28,
            stage=f"Synthesizing {len(line_dicts)} Nepali character voice lines via edge-tts...",
        )
        line_files: List[Path] = []
        for idx, line in enumerate(line_dicts, start=1):
            out_mp3 = job_dir / f"line_{idx:03d}.mp3"
            await synthesize_line_edge_tts(line["nepaliText"], line["speaker"], out_mp3)
            line_files.append(out_mp3)
            if idx % 4 == 0 or idx == len(line_dicts):
                pct = 28 + int(round((idx / max(1, len(line_dicts))) * 24))
                _update_job(
                    job_id,
                    progress_pct=pct,
                    progressPct=pct,
                    stage=f"Synthesized {idx}/{len(line_dicts)} Nepali voice lines...",
                )

        srt_content = build_srt(line_dicts)
        srt_path = job_dir / "Nepali_Subtitles.srt"
        srt_path.write_text(srt_content, encoding="utf-8")

        _update_job(job_id, progress_pct=56, progressPct=56, stage="Mixing full-length M&E soundtrack with sidechain ducking...")
        dub_master = job_dir / "dub_master.wav"
        delay_args: List[str] = []
        filter_parts: List[str] = []
        mix_inputs: List[str] = []
        for idx, (fp, line) in enumerate(zip(line_files, line_dicts)):
            delay_args.extend(["-i", str(fp)])
            ms = max(0, int(round(float(line["startSec"]) * 1000)))
            filter_parts.append(f"[{idx}:a]adelay={ms}|{ms},aresample=48000[a{idx}]")
            mix_inputs.append(f"[a{idx}]")
        amix_graph = (
            f"{';'.join(filter_parts)};"
            f"{''.join(mix_inputs)}amix=inputs={len(line_files)}:normalize=0,"
            f"apad=whole_dur={total_duration:.2f}[dub]"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", *delay_args,
                "-filter_complex", amix_graph,
                "-map", "[dub]",
                "-t", f"{total_duration:.2f}",
                "-ar", "48000", "-ac", "2",
                "-threads", "2",
                str(dub_master),
            ],
            check=True,
        )

        me_bed = job_dir / "me_bed.wav"
        if has_audio:
            extract_me_audio_bed(source_video, me_bed)
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi",
                    "-i", f"anullsrc=r=48000:cl=stereo:d={total_duration:.2f}",
                    "-ac", "2",
                    str(me_bed),
                ],
                check=True,
            )

        mixed_master = job_dir / "mixed_master.wav"
        mix_dub_with_sidechain_ducking(me_bed, dub_master, mixed_master, total_duration=total_duration)

        _update_job(
            job_id,
            progress_pct=74,
            progressPct=74,
            stage="Encoding 720p HD movie, 9:16 Reels promo & sharpest frame thumbnail...",
        )
        promo_duration = min(60.0, total_duration)
        outputs = render_monetization_safe_exports(
            source_video=source_video,
            mixed_audio=mixed_master,
            srt_file=srt_path,
            output_dir=job_dir,
            watermark_text="KathaDub OTT · Nepali Exclusive",
            hook_start_sec=0.0,
            hook_duration_sec=promo_duration,
            total_duration_sec=total_duration,
        )

        hd_path = outputs["hd_video"]
        promo_path = outputs["promo_video"]
        thumb_path = outputs["thumbnail"]

        result = {
            "jobId": job_id,
            "videoTitle": video_title,
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "durationSec": round(total_duration, 1),
            "promoDurationSec": round(promo_duration, 1),
            "files": {
                "hdVideoUrl": f"/api/export/download/{job_id}/Final_Nepali_Dubbed_HD.mp4",
                "hdVideoName": "Final_Nepali_Dubbed_HD.mp4",
                "hdVideoSizeBytes": hd_path.stat().st_size,
                "promoVideoUrl": f"/api/export/download/{job_id}/Viral_60s_Promo_Clip.mp4",
                "promoVideoName": "Viral_60s_Promo_Clip.mp4",
                "promoVideoSizeBytes": promo_path.stat().st_size,
                "thumbnailUrl": f"/api/export/download/{job_id}/thumbnail.jpg",
                "thumbnailName": "thumbnail.jpg",
                "thumbnailSizeBytes": thumb_path.stat().st_size if thumb_path.exists() else 0,
                "srtUrl": f"/api/export/download/{job_id}/Nepali_Subtitles.srt",
                "srtName": "Nepali_Subtitles.srt",
                "srtSizeBytes": srt_path.stat().st_size,
            },
            "srtPreview": srt_content,
            "ffmpegPipelineSteps": [
                {
                    "step": f"Download Real Source Movie ({round(source_video.stat().st_size / (1024 * 1024))} MB · {round(total_duration)}s)",
                    "command": f"GET {raw_source_url} -> source_movie.mp4",
                    "status": "completed",
                },
                {
                    "step": "6-Voice edge-tts Nepali Synthesis (ne-NP-SagarNeural & ne-NP-HemkalaNeural)",
                    "command": f"edge-tts --voice ne-NP-SagarNeural/HemkalaNeural ({len(line_dicts)} lines)",
                    "status": "completed",
                },
                {
                    "step": "Full-Length M&E Audio Preservation & Sidechain Dialogue Ducking",
                    "command": "stereotools=mlev=0.015625 + sidechaincompress=threshold=0.03:ratio=8",
                    "status": "completed",
                },
                {
                    "step": "Render 720p HD MP4, 9:16 Promo & Auto-Thumbnail (512MB RAM Mode)",
                    "command": "ffmpeg -c:v libx264 -preset ultrafast -crf 28 -threads 2 -movflags +faststart",
                    "status": "completed",
                },
            ],
            "dubbedLinesCount": len(line_dicts),
        }

        _update_job(
            job_id,
            status="completed",
            progress_pct=100,
            progressPct=100,
            stage="Render complete — HD MP4, promo clip, SRT & thumbnail ready.",
            error=None,
            result=result,
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            stage="Render failed",
            error=str(exc),
        )


@app.post("/api/export/render")
async def export_render(payload: ExportRequest, background_tasks: BackgroundTasks):
    """Queue an async full-length cloud render job and immediately return job_id."""
    if not payload.lines:
        raise HTTPException(status_code=400, detail="At least one script line is required.")

    video_title = payload.videoTitle or payload.video_title or "Nepali OTT Exclusive"
    raw_source_url = (payload.sourceVideoUrl or payload.source_video_url or "").strip()
    if not raw_source_url:
        raise HTTPException(
            status_code=400,
            detail="source_video_url is required so FFmpeg renders the real movie instead of a blank screen.",
        )
    _validate_archive_url(raw_source_url)

    job_id = f"job_{uuid.uuid4().hex[:12]}"
    line_dicts = [line.model_dump() for line in payload.lines]
    _update_job(
        job_id,
        status="queued",
        progress_pct=5,
        progressPct=5,
        stage="Queued for async cloud render...",
        error=None,
        result=None,
        videoTitle=video_title,
    )
    background_tasks.add_task(_run_export_job, job_id, video_title, raw_source_url, line_dicts)
    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "jobId": job_id,
            "status": "queued",
            "progress_pct": 5,
            "progressPct": 5,
            "stage": "Queued for async cloud render...",
        },
    )


@app.get("/api/export/status/{job_id}")
def export_status(job_id: str):
    """Poll async render status, percentage, stage, and final output payload."""
    if not job_id.startswith("job_"):
        raise HTTPException(status_code=400, detail="Invalid job_id.")
    if job_id in EXPORT_JOBS:
        return EXPORT_JOBS[job_id]
    job_file = EXPORT_DIR / job_id / "job.json"
    if job_file.exists():
        data = json.loads(job_file.read_text(encoding="utf-8"))
        EXPORT_JOBS[job_id] = data
        return data
    raise HTTPException(status_code=404, detail="Render job not found.")


@app.get("/api/export/download/{job_id}/{filename}")
def download_export(job_id: str, filename: str):
    if filename not in ALLOWED_EXPORT_FILES or not job_id.startswith("job_"):
        raise HTTPException(status_code=400, detail="Invalid export request.")
    file_path = EXPORT_DIR / job_id / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Export file not found.")
    return FileResponse(str(file_path), media_type=ALLOWED_EXPORT_FILES[filename], filename=filename)


@app.post("/api/export/srt")
def export_srt(payload: ExportRequest):
    job_dir = EXPORT_DIR / uuid.uuid4().hex[:10]
    job_dir.mkdir(parents=True, exist_ok=True)
    srt_path = job_dir / "Nepali_Subtitles.srt"
    srt_content = build_srt([line.model_dump() for line in payload.lines])
    srt_path.write_text(srt_content, encoding="utf-8")
    return FileResponse(str(srt_path), media_type="text/plain; charset=utf-8", filename="Nepali_Subtitles.srt")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
