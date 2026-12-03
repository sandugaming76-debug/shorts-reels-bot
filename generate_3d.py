import asyncio
import json
import math
import os
import random
import re
import subprocess
import time
from pathlib import Path

import edge_tts
import googleapiclient.discovery
import requests
from google import genai
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.http import MediaFileUpload
from PIL import Image

WORK_DIR = Path("build_3d_snake_telugu")
WORK_DIR.mkdir(exist_ok=True)

SNAKE_SHEET_PATH = Path("assets/snake_expressions.jpg")
YT_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

# 2x3 expression boxes (normalized 0..1000):
# Top: HAPPY, CURIOUS, SURPRISED
# Bottom: MISCHIEVOUS, THOUGHTFUL, DETERMINED
EXPRESSION_BOXES = {
    "happy": (12, 18, 325, 485),
    "curious": (340, 18, 660, 485),
    "surprised": (672, 18, 988, 485),
    "mischievous": (12, 515, 325, 965),
    "thoughtful": (340, 515, 660, 965),
    "determined": (672, 515, 988, 965),
}

TELUGU_DARK_COMEDY_IDEAS = [
    "అడవిలో ఒక పాము ఫ్రీ హగ్స్ ఇస్తానని పిలుస్తుంది—కానీ దాని పక్కన నాప్‌కిన్ ఎందుకు ఉందో ఎవరూ గమనించరు.",
    "చేప పట్టే గాలానికి చిక్కుకున్న కప్పకు పాము పెద్ద మోటివేషన్ క్లాస్ ఇస్తుంది.",
    "ఇక ఎవరినీ కరవను అని ప్రమాణం చేసిన పాము—ముక్కు మీద దోమ వాలగానే సీన్ మారుతుంది.",
    "అడవిలో మంటలు వస్తే ప్రశాంతంగా ఉండాలని పాము ప్లాన్ వేస్తుంది—కానీ స్టవ్ ఆఫ్ చేశానా లేదా అనే డౌట్ వస్తుంది.",
    "పాము బాగా కోపం తగ్గించుకోవడానికి ధ్యానం చేస్తుంది—చివరికి తానే ముడిపడిపోతుంది.",
    "దారి అడిగిన బాటసారికి పాము నవ్వుతూ దారి చూపిస్తుంది—చేతిలో వంట పుస్తకం పట్టుకుని.",
]


def require_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


def prepare_expression_crops() -> dict[str, Path]:
    crops: dict[str, Path] = {}
    if not SNAKE_SHEET_PATH.exists():
        print(f"Warning: {SNAKE_SHEET_PATH} not found.", flush=True)
        return crops

    img = Image.open(SNAKE_SHEET_PATH).convert("RGB")
    w, h = img.size

    for name, (l_n, t_n, r_n, b_n) in EXPRESSION_BOXES.items():
        box = (
            int(w * l_n / 1000),
            int(h * t_n / 1000),
            int(w * r_n / 1000),
            int(h * b_n / 1000),
        )
        out_path = (WORK_DIR / f"expr_{name}.png").resolve()
        img.crop(box).save(out_path, format="PNG")
        crops[name] = out_path

    print(f"Prepared {len(crops)} expression crops.", flush=True)
    return crops


def _parse_telugu_dark_json(raw: str) -> dict | None:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()
    data = json.loads(cleaned)
    narration = str(data.get("narration", "")).strip()
    if not narration:
        return None

    title = str(data.get("title", "పాము డార్క్ కామెడీ #Shorts")).strip()[:95]
    if "#shorts" not in title.lower():
        title = f"{title} #Shorts"[:100]

    description = str(
        data.get(
            "description",
            "తెలుగు డార్క్ కామెడీ 3D పాము షార్ట్! #Shorts #TeluguComedy #DarkComedy #3DAnimation",
        )
    ).strip()

    raw_tags = data.get("tags", ["shorts", "telugucomedy", "darkcomedy", "3danimation", "telugu"])
    tags = [str(t).strip() for t in raw_tags if str(t).strip()][:10]

    beats = data.get("expression_beats")
    if not isinstance(beats, list) or not beats:
        beats = ["happy", "mischievous", "curious", "surprised", "determined"]
    valid_beats = [str(b).lower() for b in beats if str(b).lower() in EXPRESSION_BOXES]
    if not valid_beats:
        valid_beats = ["happy", "mischievous", "surprised", "determined"]

    return {
        "title": title,
        "description": description,
        "tags": tags,
        "narration": narration,
        "expression_beats": valid_beats,
    }


def generate_telugu_dark_script(gemini_key: str) -> dict:
    idea = random.choice(TELUGU_DARK_COMEDY_IDEAS)
    prompt = (
        "నీవు ఒక సూపర్ ఫాస్ట్ తెలుగు డార్క్ కామెడీ షార్ట్స్ రైటర్‌వి.\n"
        f"ఐడియా: {idea}\n\n"
        "నియమాలు:\n"
        "- మొత్తం స్క్రిప్ట్ కేవలం తెలుగు లిపిలో (తెలుగులో మాత్రమే) ఉండాలి.\n"
        "- చాలా చిన్నగా, 12-16 సెకన్లలో పూర్తయ్యేలా (సుమారు 30-40 తెలుగు పదాలు మాత్రమే) రాయాలి.\n"
        "- మొదటి 1.5 సెకన్లలోనే బలమైన హుక్ ఉండాలి.\n"
        "- డార్క్ కామెడీ ట్విస్ట్/పంచ్‌లైన్‌తో ముగించాలి (ఎలాంటి హింస/రక్తపాతం లేకుండా ఫన్నీ ఐరనీగా).\n"
        "- 'పాము:', 'నవ్వుతూ:' వంటి లేబుల్స్ వాయిస్‌ఓవర్ టెక్స్ట్‌లో పెట్టవద్దు.\n"
        "- expression_beats లో ఇవి మాత్రమే వాడాలి: happy, curious, surprised, mischievous, thoughtful, determined.\n\n"
        "కేవలం JSON మాత్రమే ఇవ్వండి (markdown fences వద్దు):\n"
        "{\n"
        '  "title": "తెలుగు టైటిల్ #Shorts",\n'
        '  "description": "తెలుగు డిస్క్రిప్షన్ #Shorts #TeluguComedy #DarkComedy",\n'
        '  "tags": ["shorts", "telugucomedy", "darkcomedy", "3danimation", "telugu"],\n'
        '  "expression_beats": ["happy", "mischievous", "curious", "surprised", "determined"],\n'
        '  "narration": "వేగవంతమైన తెలుగు డార్క్ కామెడీ డైలాగ్ మరియు ట్విస్ట్."\n'
        "}"
    )

    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key:
        for groq_model in ("openai/gpt-oss-120b", "qwen/qwen3.6-27b", "llama-3.3-70b-versatile"):
            try:
                print(f"Generating Telugu dark comedy script with Groq ({groq_model})...", flush=True)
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
                parsed = _parse_telugu_dark_json(content)
                if parsed:
                    print(f"Telugu script generated via Groq ({groq_model}).", flush=True)
                    return parsed
            except Exception as exc:
                print(f"Groq model {groq_model} failed: {exc}", flush=True)

    if gemini_key:
        client = genai.Client(api_key=gemini_key)
        for model_name in ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"):
            for attempt in range(2):
                try:
                    print(f"Generating Telugu script with Gemini ({model_name}, attempt {attempt + 1})...", flush=True)
                    res = client.models.generate_content(model=model_name, contents=prompt)
                    parsed = _parse_telugu_dark_json(res.text or "")
                    if parsed:
                        print(f"Telugu script generated via Gemini ({model_name}).", flush=True)
                        return parsed
                except Exception as exc:
                    print(f"Gemini {model_name} attempt {attempt + 1} error: {exc}", flush=True)
                    time.sleep(2 * (attempt + 1))

    return {
        "title": "ఫ్రీ హగ్స్ అని పిలిచింది.. కానీ! 💀🐍 #Shorts",
        "description": "తెలుగు డార్క్ కామెడీ 3D షార్ట్! #Shorts #TeluguComedy #DarkComedy #3DAnimation",
        "tags": ["shorts", "telugucomedy", "darkcomedy", "3danimation", "telugu"],
        "expression_beats": ["happy", "mischievous", "curious", "surprised", "determined"],
        "narration": (
            "ఫ్రీ హగ్స్ అంటూ పాము నవ్వుతూ పిలిచింది. "
            "ఇక కరవను అని ప్రామిస్ చేశా, కానీ గట్టిగా హత్తుకుంటే సిగ్నల్ కట్ అవుతుంది! "
            "అయ్యో.. ఆ ఉడుత ఎందుకు నవ్వుతోంది?"
        ),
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
    return max(float(out), 5.0)


def generate_telugu_voice_and_srt(narration: str, out_mp3: Path, out_srt: Path) -> None:
    clean_text = re.sub(r"[—–]+", ", ", narration)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()

    telugu_voices = ["te-IN-MohanNeural", "te-IN-ShrutiNeural"]
    timings = []
    saved = False

    async def _edge(v_name: str):
        t_list = []
        buf = bytearray()
        comm = edge_tts.Communicate(text=clean_text, voice=v_name, rate="+12%")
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
                print(f"Telugu voiceover generated via {v}.", flush=True)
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
            if saved:
                print("Telugu voiceover generated via gTTS.", flush=True)
        except Exception as exc:
            print(f"gTTS Telugu failed: {exc}", flush=True)

    if not saved:
        wav_p = WORK_DIR / "fallback_te.wav"
        subprocess.run(["espeak-ng", "-v", "te", "-s", "170", "-w", str(wav_p), clean_text], check=True)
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


def render_fast
