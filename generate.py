import json
import os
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


def require_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


def generate_story_plan(api_key: str) -> dict:
    client = genai.Client(api_key=api_key)
    prompt = (
        "Create a short, engaging 25-35 second vertical story script for YouTube Shorts "
        "(about 65-85 spoken words, clear and vivid). "
        "Return ONLY valid JSON (no markdown fences) with this exact structure:\n"
        "{\n"
        '  "title": "Catchy Short Title #Shorts",\n'
        '  "description": "Short engaging description with #Shorts",\n'
        '  "tags": ["shorts", "story", "ai"],\n'
        '  "narration": "Full spoken voiceover text.",\n'
        '  "image_prompts": [\n'
        '    "Detailed vertical scene prompt 1, cinematic lighting, 8k",\n'
        '    "Detailed vertical scene prompt 2, cinematic lighting, 8k",\n'
        '    "Detailed vertical scene prompt 3, cinematic lighting, 8k",\n'
        '    "Detailed vertical scene prompt 4, cinematic lighting, 8k"\n'
        "  ]\n"
        "}"
    )

    # Try current Flash model first, with fallback if needed
    for model_name in ("gemini-3.8-flash", "gemini-3.5-flash", "gemini-2.5-flash"):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            raw_text = (response.text or "").strip()
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.DOTALL).strip()
            data = json.loads(cleaned)
            if data.get("narration") and len(data.get("image_prompts", [])) >= 1:
                title = str(data.get("title", "Daily AI Story #Shorts"))[:95]
                if "#shorts" not in title.lower():
                    title = f"{title} #Shorts"[:100]
                return {
                    "title": title,
                    "description": str(data.get("description", "Auto-generated story #Shorts")),
                    "tags": [str(t) for t in data.get("tags", ["shorts", "story"])][:10],
                    "narration": str(data["narration"]).strip(),
                    "image_prompts": [str(p).strip() for p in data["image_prompts"][:5]],
                }
        except Exception as exc:
            print(f"Model {model_name} attempt failed: {exc}")

    raise RuntimeError("Failed to generate valid story JSON from Gemini.")


def download_images(prompts: list[str]) -> list[Path]:
    image_paths = []
    headers = {"User-Agent": "Mozilla/5.0"}

    for idx, p in enumerate(prompts, start=1):
        out_file = WORK_DIR / f"scene_{idx}.jpg"
        encoded = urllib.parse.quote(p)
        keywords = urllib.parse.quote(",".join(p.replace(",", " ").split()[:3]) or "cinematic,night")

        candidates = [
            f"https://image.pollinations.ai/prompt/{encoded}?width=1080&height=1920&nologo=true",
            f"https://loremflickr.com/1080/1920/{keywords}?lock={idx}",
            f"https://picsum.photos/1080/1920?random={idx}",
        ]

        saved = False
        for url in candidates:
            try:
                resp = requests.get(url, headers=headers, timeout=90)
                resp.raise_for_status()
                if len(resp.content) > 5000:
                    out_file.write_bytes(resp.content)
                    image_paths.append(out_file)
                    print(f"Downloaded image {idx} from {url.split('/')[2]}: {out_file}")
                    saved = True
                    break
            except Exception as exc:
                print(f"Image source {url.split('/')[2]} failed for scene {idx}: {exc}")

        if not saved:
            raise RuntimeError(f"Could not download image {idx} from any free source.")

    return image_paths


async def create_voiceover(narration: str, out_mp3: Path) -> None:
    communicate = edge_tts.Communicate(text=narration, voice="en-US-AndrewNeural")
    await communicate.save(str(out_mp3))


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


def render_vertical_video(image_paths: list[Path], audio_path: Path, output_mp4: Path) -> None:
    total_duration = get_audio_duration(audio_path)
    per_clip = total_duration / len(image_paths)
    fps = 30
    frames_per_clip = max(int(per_clip * fps), 30)

    clip_files = []
    for idx, img in enumerate(image_paths):
        clip_path = WORK_DIR / f"clip_{idx}.mp4"
        # Smooth zoom-in motion on 1080x1920 vertical canvas
        vf = (
            f"scale=1080:1920:force_original_aspect_ratio=increase,"
            f"crop=1080:1920,"
            f"zoompan=z='min(zoom+0.0008,1.15)':d={frames_per_clip}:s=1080x1920:fps={fps},"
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
            "fast",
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

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(merged_video),
            "-i",
            str(audio_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            str(output_mp4),
        ],
        check=True,
    )
    print(f"Rendered video: {output_mp4}")


def upload_to_youtube_short(video_path: Path, story: dict) -> str:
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
            "categoryId": "22",  # People & Blogs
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
    print(f"Uploaded YouTube Short successfully! Video ID: {video_id}")
    return video_id


def main() -> None:
    gemini_key = require_env("GEMINI_API_KEY")
    # Ensure YouTube secrets exist before spending time rendering
    require_env("YT_CLIENT_ID")
    require_env("YT_CLIENT_SECRET")
    require_env("YT_REFRESH_TOKEN")

    story = generate_story_plan(gemini_key)
    print("Generated title:", story["title"])

    images = download_images(story["image_prompts"])
    voice_mp3 = WORK_DIR / "voiceover.mp3"
    subprocess.run(
        [sys.executable, "-c", f"""
import asyncio, edge_tts
async def run():
    c = edge_tts.Communicate({json.dumps(story["narration"])}, "en-US-AndrewNeural")
    await c.save({json.dumps(str(voice_mp3))})
asyncio.run(run())
"""],
        check=True,
    )

    final_mp4 = WORK_DIR / "short.mp4"
    render_vertical_video(images, voice_mp3, final_mp4)
    upload_to_youtube_short(final_mp4, story)

    ig_user = os.environ.get("IG_USER_ID", "").strip()
    ig_token = os.environ.get("IG_ACCESS_TOKEN", "").strip()
    if not ig_user or not ig_token:
        print("Skipping Instagram Reels upload (IG_USER_ID / IG_ACCESS_TOKEN not configured).")


if __name__ == "__main__":
    main()
