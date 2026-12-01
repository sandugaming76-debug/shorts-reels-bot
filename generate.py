import asyncio
import io
import json
import os
import random
import re
import subprocess
import time
import urllib.parse
import zipfile
from pathlib import Path

import edge_tts
import googleapiclient.discovery
import requests
from google import genai
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.http import MediaFileUpload

WORK_DIR = Path("build_story")
WORK_DIR.mkdir(exist_ok=True)

YT_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

COMIC_QUERIES = [
    "collection:comics AND mediatype:texts AND (mystery OR horror OR sci-fi OR superhero OR detective)",
    "collection:comics AND mediatype:texts AND (adventure OR space OR thriller OR fantasy)",
    "collection:comics AND mediatype:texts",
]


def require_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


def fetch_and_extract_comic() -> tuple[dict, list[Path]]:
    """Fetches a public-domain comic from Internet Archive (supports loose images AND .cbz/.zip archives)."""
    headers = {"User-Agent": "Mozilla/5.0"}

    for query in COMIC_QUERIES:
        search_url = (
            "https://archive.org/advancedsearch.php?"
            f"q={urllib.parse.quote(query)}"
            "&fl[]=identifier,title,description,year"
            "&sort[]=downloads+desc"
            "&rows=60&page=1&output=json"
        )
        print(f"Searching Internet Archive comics: {query}...", flush=True)
        try:
            resp = requests.get(search_url, headers=headers, timeout=25)
            resp.raise_for_status()
            docs = resp.json().get("response", {}).get("docs", [])
            random.shuffle(docs)
        except Exception as exc:
            print(f"Search query failed: {exc}", flush=True)
            continue

        for doc in docs[:25]:
            identifier = doc.get("identifier")
            if not identifier:
                continue
            meta_url = f"https://archive.org/metadata/{identifier}"
            try:
                meta_resp = requests.get(meta_url, headers=headers, timeout=20)
                meta_resp.raise_for_status()
                files = meta_resp.json().get("files", [])

                # Option A: Loose image files directly in metadata
                page_files = sorted(
                    [
                        f["name"]
                        for f in files
                        if f.get("name", "").lower().endswith((".jpg", ".jpeg", ".png"))
                        and "thumb" not in f.get("name", "").lower()
                    ]
                )
                if len(page_files) >= 5:
                    chosen = page_files[1:5]
                    downloaded = []
                    for idx, fname in enumerate(chosen, start=1):
                        url = f"https://archive.org/download/{identifier}/{urllib.parse.quote(fname)}"
                        r = requests.get(url, headers=headers, timeout=30)
                        r.raise_for_status()
                        suffix = Path(fname).suffix.lower() or ".jpg"
                        out_p = WORK_DIR / f"comic_page_{idx}{suffix}"
                        out_p.write_bytes(r.content)
                        downloaded.append(out_p)
                    return (
                        {
                            "identifier": identifier,
                            "title": str(doc.get("title", "Classic Golden Age Comic")),
                            "year": str(doc.get("year", "1940s")),
                            "description": str(doc.get("description", ""))[:500],
                        },
                        downloaded,
                    )

                # Option B: .cbz or .zip comic archive (standard Comic Book Plus format)
                archives = [
                    f
                    for f in files
                    if f.get("name", "").lower().endswith((".cbz", ".zip"))
                    and int(f.get("size", 0) or 0) < 80_000_000
                ]
                if archives:
                    arc_name = archives[0]["name"]
                    arc_url = f"https://archive.org/download/{identifier}/{urllib.parse.quote(arc_name)}"
                    print(f"Downloading comic archive {identifier}/{arc_name}...", flush=True)
                    arc_resp = requests.get(arc_url, headers=headers, timeout=60)
                    arc_resp.raise_for_status()

                    with zipfile.ZipFile(io.BytesIO(arc_resp.content)) as zf:
                        img_entries = sorted(
                            [
                                name
                                for name in zf.namelist()
                                if name.lower().endswith((".jpg", ".jpeg", ".png"))
                                and not name.startswith("__MACOSX")
                            ]
                        )
                        if len(img_entries) >= 5:
                            chosen_entries = img_entries[1:5]
                            downloaded = []
                            for idx, entry in enumerate(chosen_entries, start=1):
                                suffix = Path(entry).suffix.lower() or ".jpg"
                                out_p = WORK_DIR / f"comic_page_{idx}{suffix}"
                                out_p.write_bytes(zf.read(entry))
                                downloaded.append(out_p)
                            return (
                                {
                                    "identifier": identifier,
                                    "title": str(doc.get("title", "Classic Golden Age Comic")),
                                    "year": str(doc.get("year", "1940s")),
                                    "description": str(doc.get("description", ""))[:500],
                                },
                                downloaded,
                            )
            except Exception as exc:
                print(f"Skipping comic {identifier}: {exc}", flush=True)

    raise RuntimeError("Could not find a public-domain comic issue with readable pages.")


def generate_comic_narration(api_key: str, comic: dict) -> dict:
    client = genai.Client(api_key=api_key)
    prompt = (
        f"Create a dramatic 25-32 second YouTube Short script recapping a public-domain Golden Age comic.\n"
        f"Comic Title: {comic['title']} ({comic['year']})\n"
        f"Context: {comic['description']}\n\n"
        "Write 65-80 spoken words that sound like an exciting comic narrator with brief dramatic dialogue lines "
        "(do not put speaker labels like 'Narrator:' that should be spoken aloud; keep the text natural for voiceover).\n"
        "Return ONLY valid JSON (no markdown fences):\n"
        "{\n"
        '  "yt_title": "Catchy Comic Story Title #Shorts",\n'
        '  "yt_description": "Short description crediting public domain classic comics #Shorts #Comics",\n'
        '  "tags": ["shorts", "comics", "goldenagecomics", "motioncomic"],\n'
        '  "narration": "Full spoken voiceover and dialogue lines."\n'
        "}"
    )

    candidate_models = (
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-flash-latest",
    )

    for model_name in candidate_models:
        for attempt in range(2):
            try:
                print(f"Generating comic script with {model_name} (attempt {attempt + 1})...", flush=True)
                response = client.models.generate_content(model=model_name, contents=prompt)
                raw_text = (response.text or "").strip()
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.DOTALL).strip()
                data = json.loads(cleaned)
                if data.get("narration"):
                    title = str(data.get("yt_title", f"{comic['title']} #Shorts"))[:95]
                    if "#shorts" not in title.lower():
                        title = f"{title} #Shorts"[:100]
                    return {
                        "title": title,
                        "description": str(data.get("yt_description", "Public domain comic recap #Shorts")),
                        "tags": [str(t) for t in data.get("tags", ["shorts", "comics"])][:10],
                        "narration": str(data["narration"]).strip(),
                    }
            except Exception as exc:
                print(f"Model {model_name} attempt {attempt + 1} failed: {exc}", flush=True)
                time.sleep(3 * (attempt + 1))

    # Last-resort fallback so a 503 outage does not fail the entire workflow
    fallback_title = f"{comic['title'][:80]} #Shorts"
    fallback_narration = (
        f"Inside {comic['title']}, danger strikes when nobody expects it. "
        "A hidden threat awakens, forcing a desperate stand against impossible odds. "
        "Every turn of the page raises the stakes higher than before. "
        "Will they survive what comes next, or fall right into the trap?"
    )
    print("All Gemini models temporarily unavailable; using fallback narration script.", flush=True)
    return {
        "title": fallback_title[:100],
        "description": f"Classic comic motion recap of {comic['title']} #Shorts #Comics",
        "tags": ["shorts", "comics", "goldenagecomics", "motioncomic"],
        "narration": fallback_narration,
    }
def format_srt_time(seconds: float) -> str:
    seconds = max(seconds, 0.0)
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def get_audio_duration(audio_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return max(float(res.stdout.strip()), 8.0)


def generate_voice_and_subtitles(narration: str, out_mp3: Path, out_srt: Path) -> None:
    clean_text = re.sub(r"[—–]+", ", ", narration)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()

    voices = [
        "en-US-ChristopherNeural",
        "en-US-GuyNeural",
        "en-GB-RyanNeural",
        "en-US-AndrewNeural",
    ]
    word_timings = []
    audio_saved = False

    async def _try_edge(voice_name: str):
        timings = []
        buf = bytearray()
        comm = edge_tts.Communicate(text=clean_text, voice=voice_name)
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start_s = chunk["offset"] / 10_000_000.0
                dur_s = chunk["duration"] / 10_000_000.0
                timings.append((start_s, max(start_s + dur_s, start_s + 0.25), chunk["text"]))
        if len(buf) > 1000:
            out_mp3.write_bytes(bytes(buf))
            return timings
        raise RuntimeError("Empty audio buffer from edge-tts")

    for voice in voices:
        for attempt in range(2):
            try:
                print(f"Trying edge-tts voice {voice} (attempt {attempt + 1})...", flush=True)
                word_timings = asyncio.run(_try_edge(voice))
                audio_saved = True
                print(f"Voiceover generated via edge-tts ({voice}).", flush=True)
                break
            except Exception as exc:
                print(f"edge-tts {voice} attempt {attempt + 1} failed: {exc}", flush=True)
                time.sleep(2)
        if audio_saved:
            break

    if not audio_saved:
        try:
            print("Falling back to gTTS for voiceover...", flush=True)
            from gtts import gTTS

            gTTS(text=clean_text, lang="en", slow=False).save(str(out_mp3))
            if out_mp3.exists() and out_mp3.stat().st_size > 1000:
                audio_saved = True
                print("Voiceover generated via gTTS.", flush=True)
        except Exception as exc:
            print(f"gTTS fallback failed: {exc}", flush=True)

    if not audio_saved:
        wav_tmp = WORK_DIR / "tts_fallback.wav"
        subprocess.run(
            ["espeak-ng", "-v", "en-us", "-s", "165", "-w", str(wav_tmp), clean_text],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(wav_tmp), "-c:a", "libmp3lame", "-q:a", "4", str(out_mp3)],
            check=True,
        )
        audio_saved = True
        print("Voiceover generated via espeak-ng fallback.", flush=True)

    duration = get_audio_duration(out_mp3)
    words = clean_text.split()
    if len(word_timings) < max(len(words) // 2, 1) and words:
        step = duration / len(words)
        word_timings = [(i * step, (i + 1) * step, w) for i, w in enumerate(words)]

    srt_blocks = []
    chunk_size = 4
    cue_num = 1
    for i in range(0, len(word_timings), chunk_size):
        group = word_timings[i : i + chunk_size]
        start_t = group[0][0]
        end_t = min(group[-1][1], duration)
        if end_t <= start_t:
            end_t = min(start_t + 0.8, duration)
        caption = " ".join(item[2] for item in group)
        srt_blocks.append(f"{cue_num}\n{format_srt_time(start_t)} --> {format_srt_time(end_t)}\n{caption}\n")
        cue_num += 1

    out_srt.write_text("\n".join(srt_blocks), encoding="utf-8")
    print(f"Wrote {cue_num - 1} synced subtitle blocks to {out_srt}", flush=True)


def render_motion_comic(image_paths: list[Path], audio_path: Path, srt_path: Path, output_mp4: Path) -> None:
    print("Rendering 3D-style parallax motion comic with captions...", flush=True)
    total_duration = get_audio_duration(audio_path)
    overlap = 0.45
    num_clips = len(image_paths)
    clip_dur = (total_duration + overlap * (num_clips - 1)) / num_clips
    fps = 24
    frames = max(int(clip_dur * fps), 24)

    motion_presets = [
        (
            "z='1.05+0.15*on/240':x='(iw-iw/zoom)*0.25':y='(ih-ih/zoom)*(on/240)'",
            "perspective=x0=0:y0=0:x1=W:y1=H*0.04:x2=0:y2=H:x3=W:y3=H*0.96:sense=destination",
        ),
        (
            "z='1.18-0.12*on/240':x='(iw-iw/zoom)*(1-on/240)':y='(ih-ih/zoom)*0.3'",
            "perspective=x0=W*0.04:y0=0:x1=W:y1=0:x2=W*0.04:y2=H:x3=W:y3=H:sense=destination",
        ),
        (
            "z='1.04+0.16*on/240':x='(iw-iw/zoom)*(on/240)':y='(ih-ih/zoom)*0.75'",
            "perspective=x0=0:y0=H*0.04:x1=W:y1=0:x2=0:y2=H*0.96:x3=W:y3=H:sense=destination",
        ),
        (
            "z='1.06+0.14*on/240':x='(iw-iw/zoom)*0.5':y='(ih-ih/zoom)*(1-on/240)'",
            "perspective=x0=0:y0=0:x1=W*0.96:y1=H*0.04:x2=0:y2=H:x3=W*0.96:y3=H*0.96:sense=destination",
        ),
    ]

    clip_files = []
    for idx, img in enumerate(image_paths):
        clip_path = WORK_DIR / f"motion_clip_{idx}.mp4"
        zp_expr, persp_expr = motion_presets[idx % len(motion_presets)]
        vf = (
            f"scale=1280:2272:force_original_aspect_ratio=increase,"
            f"crop=1280:2272,"
            f"zoompan={zp_expr}:d={frames}:s=1080x1920:fps={fps},"
            f"{persp_expr},"
            f"scale=1080:1920,format=yuv420p"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                str(img),
                "-vf",
                vf,
                "-t",
                f"{clip_dur:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                str(clip_path),
            ],
            check=True,
        )
        clip_files.append(clip_path)

    inputs = []
    for c in clip_files:
        inputs.extend(["-i", str(c)])

    filter_parts = []
    prev_label = "[0:v]"
    for i in range(1, len(clip_files)):
        offset = max(i * (clip_dur - overlap), 0.1)
        out_label = f"[v{i}]"
        filter_parts.append(
            f"{prev_label}[{i}:v]xfade=transition=fade:duration={overlap}:offset={offset:.3f}{out_label}"
        )
        prev_label = out_label

    escaped_srt = str(srt_path.resolve()).replace("\\", "/").replace(":", "\\:")
    style = (
        "FontName=DejaVu Sans,FontSize=17,Bold=1,"
        "PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,BackColour=&H99000000,"
        "BorderStyle=3,Outline=2,Shadow=1,Alignment=2,MarginV=130"
    )
    filter_parts.append(
        f"{prev_label}subtitles='{escaped_srt}':force_style='{style}',format=yuv420p[vout]"
    )

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            *inputs,
            "-i",
            str(audio_path),
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-map",
            f"{len(clip_files)}:a",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            str(output_mp4),
        ],
        check=True,
    )
    print(f"Rendered final video: {output_mp4}", flush=True)


def upload_to_youtube_short(video_path: Path, story: dict) -> str:
    print("Uploading Short to YouTube...", flush=True)
    client_id = require_env("YT_CLIENT_ID")
    client_secret = require_env("YT_CLIENT_SECRET")
    refresh_token = require_env("YT_REFRESH_TOKEN")

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
        scopes=YT_SCOPES,
    )
    creds.refresh(Request())

    youtube = googleapiclient.discovery.build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": story["title"],
            "description": story["description"],
            "tags": story["tags"],
            "categoryId": "24",
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(str(video_path), chunksize=-1, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        _, response = request.next_chunk()

    video_id = response["id"]
    print(f"Uploaded YouTube Short successfully! Watch at: https://youtube.com/shorts/{video_id}", flush=True)
    return video_id


def main() -> None:
    gemini_key = require_env("GEMINI_API_KEY")
    require_env("YT_CLIENT_ID")
    require_env("YT_CLIENT_SECRET")
    require_env("YT_REFRESH_TOKEN")

    comic, pages = fetch_and_extract_comic()
    print(f"Selected comic: {comic['title']} ({comic['identifier']})", flush=True)

    story = generate_comic_narration(gemini_key, comic)
    print("Generated title:", story["title"], flush=True)

    voice_mp3 = WORK_DIR / "voiceover.mp3"
    subs_srt = WORK_DIR / "captions.srt"
    generate_voice_and_subtitles(story["narration"], voice_mp3, subs_srt)

    final_mp4 = WORK_DIR / "short.mp4"
    render_motion_comic(pages, voice_mp3, subs_srt, final_mp4)
    upload_to_youtube_short(final_mp4, story)


if __name__ == "__main__":
    main()
