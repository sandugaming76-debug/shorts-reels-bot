import asyncio
import json
import os
import random
import re
import subprocess
import sys
import urllib.parse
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

# Public-domain Golden Age comic searches (matching Comic Book Plus catalog)
COMIC_TOPICS = [
    "golden age sci fi comic",
    "golden age mystery comic",
    "golden age horror comic",
    "golden age superhero comic",
    "golden age crime detective comic",
    "golden age adventure comic",
]


def require_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


def fetch_public_domain_comic() -> dict:
    """Fetches a random public-domain Golden Age comic issue & page URLs from Internet Archive."""
    headers = {"User-Agent": "Mozilla/5.0"}
    query_topic = random.choice(COMIC_TOPICS)
    search_url = (
        "https://archive.org/advancedsearch.php?"
        f"q={urllib.parse.quote(query_topic)}+AND+mediatype:texts+AND+collection:comics"
        "&fl[]=identifier,title,description,year"
        "&rows=30&page=1&output=json"
    )

    print(f"Searching public-domain comics for: {query_topic}...", flush=True)
    resp = requests.get(search_url, headers=headers, timeout=25)
    resp.raise_for_status()
    docs = resp.json().get("response", {}).get("docs", [])
    random.shuffle(docs)

    for doc in docs[:10]:
        identifier = doc.get("identifier")
        if not identifier:
            continue
        meta_url = f"https://archive.org/metadata/{identifier}"
        try:
            meta_resp = requests.get(meta_url, headers=headers, timeout=20)
            meta_resp.raise_for_status()
            meta = meta_resp.json()
            files = meta.get("files", [])

            # Find JP2 or JPG comic page files (skip cover page 0000)
            page_files = sorted(
                [
                    f["name"]
                    for f in files
                    if f.get("name", "").lower().endswith((".jpg", ".jpeg", ".jp2"))
                    and "thumb" not in f.get("name", "").lower()
                ]
            )

            # Use internal story pages (indices 2 to 6) if available
            story_pages = page_files[2:7] if len(page_files) >= 7 else page_files[1:5]
            if len(story_pages) >= 3:
                page_urls = [
                    f"https://archive.org/download/{identifier}/{urllib.parse.quote(p)}"
                    for p in story_pages[:4]
                ]
                return {
                    "identifier": identifier,
                    "title": str(doc.get("title", "Classic Golden Age Comic")),
                    "year": str(doc.get("year", "1940s")),
                    "description": str(doc.get("description", ""))[:500],
                    "page_urls": page_urls,
                }
        except Exception as exc:
            print(f"Skipping comic {identifier}: {exc}", flush=True)

    raise RuntimeError("Could not find a public-domain comic issue with readable pages.")


def download_comic_pages(page_urls: list[str]) -> list[Path]:
    headers = {"User-Agent": "Mozilla/5.0"}
    downloaded = []
    for idx, url in enumerate(page_urls, start=1):
        out_file = WORK_DIR / f"comic_page_{idx}.jpg"
        print(f"Downloading comic page {idx}...", flush=True)
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
        out_file.write_bytes(resp.content)
        downloaded.append(out_file)
    return downloaded


def generate_comic_narration(api_key: str, comic: dict) -> dict:
    client = genai.Client(api_key=api_key)
    prompt = (
        f"You are narrating a fast-paced, dramatic 25-32 second YouTube Short recapping a real "
        f"public-domain Golden Age comic book.\n"
        f"Comic Title: {comic['title']} ({comic['year']})\n"
        f"Archive Description: {comic['description']}\n\n"
        "Write an exciting, hooked narration (65-80 spoken words) that introduces this vintage comic "
        "issue and builds suspense like a comic recap Short. "
        "Return ONLY valid JSON (no markdown fences) with this exact structure:\n"
        "{\n"
        '  "yt_title": "Catchy Comic Story Title #Shorts",\n'
        '  "yt_description": "Short engaging description crediting public domain classic comics #Shorts #Comics",\n'
        '  "tags": ["shorts", "comics", "goldenagecomics", "comicrecap"],\n'
        '  "narration": "Full spoken voiceover text."\n'
        "}"
    )

    for model_name in ("gemini-3.8-flash", "gemini-3.5-flash", "gemini-2.5-flash"):
        try:
            print(f"Generating comic script with {model_name}...", flush=True)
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
            print(f"Model {model_name} failed: {exc}", flush=True)

    raise RuntimeError("Failed to generate comic narration from Gemini.")


def format_srt_time(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


async def generate_voice_and_subtitles(narration: str, out_mp3: Path, out_srt: Path) -> None:
    """Generates voiceover MP3 and synced 3-4 word caption chunks in SRT format."""
    communicate = edge_tts.Communicate(text=narration, voice="en-US-AndrewNeural")
    audio_bytes = bytearray()
    word_timings = []

    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_bytes.extend(chunk["data"])
        elif chunk["type"] == "WordBoundary":
            start_sec = chunk["offset"] / 10_000_000.0
            dur_sec = chunk["duration"] / 10_000_000.0
            word_timings.append((start_sec, start_sec + dur_sec, chunk["text"]))

    out_mp3.write_bytes(bytes(audio_bytes))

    # Group into punchy 3-word Shorts captions
    srt_lines = []
    chunk_size = 3
    idx = 1
    for i in range(0, len(word_timings), chunk_size):
        group = word_timings[i : i + chunk_size]
        start_t = group[0][0]
        end_t = group[-1][1]
        caption_text = " ".join(w[2] for w in group).upper()
        srt_lines.append(f"{idx}\n{format_srt_time(start_t)} --> {format_srt_time(end_t)}\n{caption_text}\n")
        idx += 1

    # Fallback if WordBoundary events were empty
    if not srt_lines:
        srt_lines.append(f"1\n00:00:00,000 --> 00:00:25,000\n{narration[:90].upper()}\n")

    out_srt.write_text("\n".join(srt_lines), encoding="utf-8")
    print(f"Generated voiceover ({out_mp3}) and {idx - 1} subtitle cues ({out_srt})", flush=True)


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


def render_comic_short(image_paths: list[Path], audio_path: Path, srt_path: Path, output_mp4: Path) -> None:
    print("Rendering vertical comic video with burned-in subtitles...", flush=True)
    total_duration = get_audio_duration(audio_path)
    per_clip = total_duration / len(image_paths)
    fps = 24
    frames_per_clip = max(int(per_clip * fps), 24)

    clip_files = []
    for idx, img in enumerate(image_paths):
        clip_path = WORK_DIR / f"clip_{idx}.mp4"
        # Pan/zoom smoothly across the comic page so panels feel dynamic
        vf = (
            f"scale=1080:1920:force_original_aspect_ratio=increase,"
            f"crop=1080:1920,"
            f"zoompan=z='min(zoom+0.0012,1.18)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames_per_clip}:s=1080x1920:fps={fps},"
            f"format=yuv420p"
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-i",
            str(img),
            "-vf",
            vf,
            "-t",
            f"{per_clip:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            str(clip_path),
        ]
        subprocess.run(cmd, check=True)
        clip_files.append(clip_path)

    concat_list = WORK_DIR / "clips.txt"
    concat_list.write_text(
        "\n".join(f"file '{c.resolve()}'" for c in clip_files) + "\n",
        encoding="utf-8",
    )

    merged_video = WORK_DIR / "merged_silent.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(merged_video),
        ],
        check=True,
    )

    # Burn bold centered subtitles onto the vertical video
    escaped_srt = str(srt_path.resolve()).replace("\\", "/").replace(":", "\\:")
    subtitle_style = (
        "FontName=DejaVu Sans,FontSize=18,Bold=1,"
        "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H80000000,"
        "BorderStyle=1,Outline=3,Shadow=1,Alignment=2,MarginV=120"
    )

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(merged_video),
            "-i",
            str(audio_path),
            "-vf",
            f"subtitles='{escaped_srt}':force_style='{subtitle_style}'",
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
    print(f"Rendered subtitled comic Short: {output_mp4}", flush=True)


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
            "categoryId": "24",  # Entertainment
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

    comic = fetch_public_domain_comic()
    print(f"Selected comic: {comic['title']} ({comic['identifier']})", flush=True)

    pages = download_comic_pages(comic["page_urls"])
    story = generate_comic_narration(gemini_key, comic)
    print("Generated title:", story["title"], flush=True)

    voice_mp3 = WORK_DIR / "voiceover.mp3"
    subs_srt = WORK_DIR / "captions.srt"
    asyncio.run(generate_voice_and_subtitles(story["narration"], voice_mp3, subs_srt))

    final_mp4 = WORK_DIR / "short.mp4"
    render_comic_short(pages, voice_mp3, subs_srt, final_mp4)
    upload_to_youtube_short(final_mp4, story)


if __name__ == "__main__":
    main()
