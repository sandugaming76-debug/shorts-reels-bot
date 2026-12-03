import asyncio
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import edge_tts
import googleapiclient.discovery
import requests
from google import genai
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.http import MediaFileUpload

KIT_DIR = Path("telugu_comedy_kit")
CLIPS_DIR = Path("clips")
YT_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

DARK_COMEDY_SCENARIOS = [
    "Saampwa (cheeky green 3D snake) opens a 'Free Forest Therapy' clinic—only to trap stressed frogs for dinner.",
    "Saampwa tries to act innocent in front of Sheru Bhai (a muscular 3D tiger/lion) after eating Sheru's lunch.",
    "Saampwa gives a motivational speech to a pigeon about 'trusting strangers' while hiding a fork behind its tail.",
    "Saampwa swears to Sheru Bhai that it turned vegetarian—while chewing on a suspiciously mouse-shaped 'leaf'.",
    "Saampwa sells fake 'snake-bite insurance' in the jungle right before sneaking behind the buyer.",
    "Saampwa tries to hypnotize a crow to drop its cheese—and accidentally hypnotizes itself.",
]


def require_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


def _parse_kit_json(raw: str) -> dict | None:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()
    data = json.loads(cleaned)
    narration = str(data.get("narration", "")).strip()
    scenes = data.get("scenes")
    if not narration or not isinstance(scenes, list) or len(scenes) < 2:
        return None

    title = str(data.get("title", "సాంప్వా డార్క్ కామెడీ 🐍💀 #Shorts")).strip()[:95]
    if "#shorts" not in title.lower():
        title = f"{title} #Shorts"[:100]

    description = str(
        data.get(
            "description",
            "సాంప్వా & షేరు భాయ్ తెలుగు 3D డార్క్ కామెడీ! #Shorts #TeluguComedy #DarkComedy #3DAnimation",
        )
    ).strip()

    raw_tags = data.get("tags", ["shorts", "telugucomedy", "darkcomedy", "3danimation", "telugu"])
    tags = [str(t).strip() for t in raw_tags if str(t).strip()][:10]

    clean_scenes = []
    for idx, sc in enumerate(scenes[:4], start=1):
        if isinstance(sc, dict):
            clean_scenes.append(
                {
                    "clip_name": f"clip_{idx}.mp4",
                    "expression": str(sc.get("expression", "mischievous")),
                    "ai_video_prompt": str(sc.get("ai_video_prompt", "")).strip(),
                }
            )

    return {
        "title": title,
        "description": description,
        "tags": tags,
        "narration": narration,
        "scenes": clean_scenes,
    }


def generate_script_and_prompts(gemini_key: str) -> dict:
    scenario = random.choice(DARK_COMEDY_SCENARIOS)
    prompt = (
        "You are a viral Telugu dark-comedy Reels/Shorts creator (like Saampwa & Sheru Bhai 3D animal reels).\n"
        f"Scenario: {scenario}\n\n"
        "Requirements:\n"
        "1. Write 'narration' in natural, punchy spoken Telugu script (తెలుగు) ONLY—around 32-42 words (~14-17 seconds).\n"
        "2. First 1.5 seconds MUST be an instant comedic hook.\n"
        "3. End with a sharp dark-comedy twist punchline (ironic/funny, never graphic).\n"
        "4. No speaker labels like 'సాంప్వా:' or stage directions inside 'narration'.\n"
        "5. Provide 3 or 4 'scenes' with detailed English prompts for an AI 3D video generator (Kling/Hailuo/Runway) "
        "featuring a Pixar-style expressive green forest snake with big eyes and smooth scales.\n\n"
        "Return ONLY valid JSON without markdown fences:\n"
        "{\n"
        '  "title": "Catchy Telugu Title #Shorts",\n'
        '  "description": "Telugu description with hashtags #Shorts #TeluguComedy #DarkComedy",\n'
        '  "tags": ["shorts", "telugucomedy", "darkcomedy", "3danimation", "telugu"],\n'
        '  "narration": "Spoken Telugu hook, setup, and dark comedy twist.",\n'
        '  "scenes": [\n'
        '    {"expression": "happy", "ai_video_prompt": "Pixar 3D animation, close-up of a cute green forest snake smiling innocently with big eyes, shallow depth of field, cinematic sunlight, vertical 9:16"},\n'
        '    {"expression": "mischievous", "ai_video_prompt": "Pixar 3D animation, same green snake narrowing eyes with a sneaky smirk, dramatic camera push-in, forest background, vertical 9:16"},\n'
        '    {"expression": "surprised", "ai_video_prompt": "Pixar 3D animation, green snake jaw dropping in shock as a huge shadow falls over it, dynamic whip zoom, vertical 9:16"}\n'
        "  ]\n"
        "}"
    )

    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key:
        for groq_model in ("openai/gpt-oss-120b", "qwen/qwen3.6-27b", "llama-3.3-70b-versatile"):
            try:
                print(f"Generating Telugu script & AI prompts with Groq ({groq_model})...", flush=True)
                resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {groq_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": groq_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.9,
                    },
                    timeout=30,
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                parsed = _parse_kit_json(content)
                if parsed:
                    print(f"Generated via Groq ({groq_model}).", flush=True)
                    return parsed
            except Exception as exc:
                print(f"Groq model {groq_model} failed: {exc}", flush=True)

    if gemini_key:
        client = genai.Client(api_key=gemini_key)
        for model_name in ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"):
            for attempt in range(2):
                try:
                    print(f"Generating with Gemini ({model_name}, attempt {attempt + 1})...", flush=True)
                    res = client.models.generate_content(model=model_name, contents=prompt)
                    parsed = _parse_kit_json(res.text or "")
                    if parsed:
                        print(f"Generated via Gemini ({model_name}).", flush=True)
                        return parsed
                except Exception as exc:
                    print(f"Gemini {model_name} attempt {attempt + 1} error: {exc}", flush=True)
                    time.sleep(2 * (attempt + 1))

    return {
        "title": "ఫ్రీ థెరపీ అని పిలిచిన సాంప్వా.. చివరికి! 💀🐍 #Shorts",
        "description": "సాంప్వా తెలుగు 3D డార్క్ కామెడీ! #Shorts #TeluguComedy #DarkComedy #3DAnimation",
        "tags": ["shorts", "telugucomedy", "darkcomedy", "3danimation", "telugu"],
        "narration": (
            "టెన్షన్ తగ్గిస్తా అంటూ సాంప్వా ఫ్రీ థెరపీ బోర్డు పెట్టింది. "
            "కళ్ళు మూసుకోండి, అన్ని బాధలు మాయమవుతాయి అంది. "
            "కళ్ళు తెరిచేసరికి కప్ప కడుపులో ఉంది! వెనుక షేరు భాయ్ ఆకలిగా చూస్తున్నాడు!"
        ),
        "scenes": [
            {
                "clip_name": "clip_1.mp4",
                "expression": "happy",
                "ai_video_prompt": "Pixar 3D animation, close-up of a cute green forest snake smiling warmly with big expressive eyes in a sunlit jungle, vertical 9:16",
            },
            {
                "clip_name": "clip_2.mp4",
                "expression": "mischievous",
                "ai_video_prompt": "Pixar 3D animation, same green snake squinting with a sneaky wicked grin, slow camera zoom in, moody forest lighting, vertical 9:16",
            },
            {
                "clip_name": "clip_3.mp4",
                "expression": "surprised",
                "ai_video_prompt": "Pixar 3D animation, green snake eyes bulging in terror as a giant tiger shadow covers the ground, fast dramatic zoom out, vertical 9:16",
            },
        ],
    }


def format_srt_time(sec: float) -> str:
    sec = max(sec, 0.0)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def get_audio_duration(audio_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ],
        text=True,
    ).strip()
    return max(float(out), 4.0)


def generate_telugu_voice_and_srt(narration: str, out_mp3: Path, out_srt: Path) -> None:
    clean_text = re.sub(r"[—–]+", ", ", narration)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()

    telugu_voices = ["te-IN-MohanNeural", "te-IN-ShrutiNeural"]
    timings = []
    saved = False

    async def _edge(v_name: str):
        t_list = []
        buf = bytearray()
        comm = edge_tts.Communicate(text=clean_text, voice=v_name, rate="+10%")
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                st = chunk["offset"] / 10_000_000.0
                du = chunk["duration"] / 10_000_000.0
                t_list.append((st, max(st + du, st + 0.2), chunk["text"]))
        if len(buf) > 1000:
            out_mp3.write_bytes(bytes(buf))
            return t_list
        raise RuntimeError("Empty edge-tts Telugu audio")

    for v in telugu_voices:
        for attempt in range(2):
            try:
                timings = asyncio.run(_edge(v))
                saved = True
                print(f"Telugu voiceover saved via {v}.", flush=True)
                break
            except Exception as exc:
                print(f"edge-tts ({v}) failed: {exc}", flush=True)
                time.sleep(2)
        if saved:
            break

    if not saved:
        try:
            from gtts import gTTS

            gTTS(text=clean_text, lang="te", slow=False).save(str(out_mp3))
            saved = out_mp3.exists() and out_mp3.stat().st_size > 1000
        except Exception as exc:
            print(f"gTTS failed: {exc}", flush=True)

    if not saved:
        wav_p = KIT_DIR / "fallback.wav"
        subprocess.run(["espeak-ng", "-v", "te", "-s", "165", "-w", str(wav_p), clean_text], check=True)
        subprocess.run(["ffmpeg", "-y", "-i", str(wav_p), "-c:a", "libmp3lame", "-q:a", "4", str(out_mp3)], check=True)

    duration = get_audio_duration(out_mp3)
    words = clean_text.split()
    if len(timings) < max(len(words) // 2, 1) and words:
        step = duration / len(words)
        timings = [(i * step, (i + 1) * step, w) for i, w in enumerate(words)]

    lines = []
    cue = 1
    for i in range(0, len(timings), 3):
        grp = timings[i : i + 3]
        t0 = grp[0][0]
        t1 = min(max(grp[-1][1], t0 + 0.4), duration)
        txt = " ".join(x[2] for x in grp)
        lines.append(f"{cue}\n{format_srt_time(t0)} --> {format_srt_time(t1)}\n{txt}\n")
        cue += 1

    out_srt.write_text("\n".join(lines), encoding="utf-8")


def run_prepare_mode() -> None:
    KIT_DIR.mkdir(exist_ok=True)
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    kit = generate_script_and_prompts(gemini_key)

    voice_mp3 = KIT_DIR / "voiceover.mp3"
    subs_srt = KIT_DIR / "captions.srt"
    generate_telugu_voice_and_srt(kit["narration"], voice_mp3, subs_srt)

    meta_path = KIT_DIR / "story_meta.json"
    meta_path.write_text(json.dumps(kit, ensure_ascii=False, indent=2), encoding="utf-8")

    guide_lines = [
        f"TITLE: {kit['title']}",
        f"DESCRIPTION: {kit['description']}",
        f"TELUGU NARRATION: {kit['narration']}",
        f"VOICE DURATION: {get_audio_duration(voice_mp3):.2f}s",
        "",
        "=== AI VIDEO PROMPTS (Generate each clip in Kling / Hailuo / Wan / Pika using assets/snake_expressions.jpg as character reference) ===",
    ]
    for sc in kit["scenes"]:
        guide_lines.append(f"\n[{sc['clip_name']}] (Expression: {sc['expression']})")
        guide_lines.append(sc["ai_video_prompt"])

    guide_text = "\n".join(guide_lines)
    (KIT_DIR / "PROMPTS_AND_SCRIPT.txt").write_text(guide_text, encoding="utf-8")
    print("\n" + guide_text + "\n", flush=True)


def run_stitch_mode() -> None:
    require_env("YT_CLIENT_ID")
    require_env("YT_CLIENT_SECRET")
    require_env("YT_REFRESH_TOKEN")

    if not CLIPS_DIR.exists():
        raise RuntimeError("Missing 'clips/' folder. Upload clip_1.mp4, clip_2.mp4, voiceover.mp3, captions.srt, and story_meta.json into clips/ first.")

    clip_files = sorted(CLIPS_DIR.glob("clip_*.mp4"))
    if not clip_files:
        raise RuntimeError("No clip_*.mp4 files found inside clips/.")

    voice_mp3 = CLIPS_DIR / "voiceover.mp3"
    subs_srt = CLIPS_DIR / "captions.srt"
    meta_json = CLIPS_DIR / "story_meta.json"
    if not voice_mp3.exists() or not subs_srt.exists():
        raise RuntimeError("clips/ must contain voiceover.mp3 and captions.srt from your telugu_comedy_kit.")

    story = (
        json.loads(meta_json.read_text(encoding="utf-8"))
        if meta_json.exists()
        else {
            "title": "సాంప్వా తెలుగు 3D డార్క్ కామెడీ 🐍💀 #Shorts",
            "description": "తెలుగు 3D యానిమేషన్ డార్క్ కామెడీ! #Shorts #TeluguComedy #DarkComedy #3DAnimation",
            "tags": ["shorts", "telugucomedy", "darkcomedy", "3danimation", "telugu"],
        }
    )

    audio_dur = get_audio_duration(voice_mp3)
    per_clip_dur = max(audio_dur / len(clip_files), 2.5)
    norm_dir = Path("build_stitch")
    norm_dir.mkdir(exist_ok=True)

    concat_entries = []
    for idx, cf in enumerate(clip_files, start=1):
        norm_clip = norm_dir / f"norm_{idx}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-stream_loop",
                "-1",
                "-i",
                str(cf),
                "-t",
                f"{per_clip_dur:.3f}",
                "-vf",
                "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,format=yuv420p",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                str(norm_clip),
            ],
            check=True,
        )
        concat_entries.append(f"file '{norm_clip.resolve()}'")

    concat_list = norm_dir / "concat.txt"
    concat_list.write_text("\n".join(concat_entries), encoding="utf-8")

    stitched_silent = norm_dir / "stitched_silent.mp4"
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
            str(stitched_silent),
        ],
        check=True,
    )

    escaped_srt = str(subs_srt.resolve()).replace("\\", "/").replace(":", "\\:")
    style = (
        "FontName=Noto Sans Telugu,FontSize=20,Bold=1,"
        "PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,BackColour=&H99000000,"
        "BorderStyle=3,Outline=2,Shadow=1,Alignment=2,MarginV=145"
    )
    final_mp4 = norm_dir / "final_telugu_short.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(stitched_silent),
            "-i",
            str(voice_mp3),
            "-vf",
            f"subtitles='{escaped_srt}':force_style='{style}',format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            str(final_mp4),
        ],
        check=True,
    )

    creds = Credentials(
        token=None,
        refresh_token=require_env("YT_REFRESH_TOKEN"),
        token_uri="https://oauth2.googleapis.com/token",
        client_id=require_env("YT_CLIENT_ID"),
        client_secret=require_env("YT_CLIENT_SECRET"),
        scopes=YT_SCOPES,
    )
    creds.refresh(Request())
    youtube = googleapiclient.discovery.build("youtube", "v3", credentials=creds)

    body = {
        "snippet": {
            "title": story["title"],
            "description": story["description"],
            "tags": story["tags"],
            "categoryId": "23",
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(str(final_mp4), chunksize=-1, resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    while resp is None:
        _, resp = req.next_chunk()

    print(f"Uploaded AI 3D Telugu Short: https://youtube.com/shorts/{resp['id']}", flush=True)


def main() -> None:
    mode = sys.argv[1].strip().lower() if len(sys.argv) > 1 else "prepare"
    if mode == "stitch":
        run_stitch_mode()
    else:
        run_prepare_mode()


if __name__ == "__main__":
    main()
