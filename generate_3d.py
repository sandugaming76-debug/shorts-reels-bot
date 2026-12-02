import asyncio
import io
import json
import math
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

WORK_DIR = Path("build_3d_story")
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


def fetch_comic_assets() -> tuple[dict, list[Path]]:
    headers = {"User-Agent": "Mozilla/5.0"}

    for query in COMIC_QUERIES:
        search_url = (
            "https://archive.org/advancedsearch.php?"
            f"q={urllib.parse.quote(query)}"
            "&fl[]=identifier,title,description,year"
            "&sort[]=downloads+desc"
            "&rows=50&page=1&output=json"
        )
        try:
            resp = requests.get(search_url, headers=headers, timeout=25)
            resp.raise_for_status()
            docs = resp.json().get("response", {}).get("docs", [])
            random.shuffle(docs)
        except Exception as exc:
            print(f"Search failed for '{query}': {exc}", flush=True)
            continue

        for doc in docs[:20]:
            identifier = doc.get("identifier")
            if not identifier:
                continue
            try:
                meta = requests.get(
                    f"https://archive.org/metadata/{identifier}",
                    headers=headers,
                    timeout=20,
                ).json()
                files = meta.get("files", [])

                archives = [
                    f
                    for f in files
                    if f.get("name", "").lower().endswith((".cbz", ".zip"))
                    and int(f.get("size", 0) or 0) < 80_000_000
                ]
                if archives:
                    arc_name = archives[0]["name"]
                    arc_url = f"https://archive.org/download/{identifier}/{urllib.parse.quote(arc_name)}"
                    arc_bytes = requests.get(arc_url, headers=headers, timeout=60).content
                    with zipfile.ZipFile(io.BytesIO(arc_bytes)) as zf:
                        imgs = sorted(
                            [
                                n
                                for n in zf.namelist()
                                if n.lower().endswith((".jpg", ".jpeg", ".png"))
                                and not n.startswith("__MACOSX")
                            ]
                        )
                        if len(imgs) >= 4:
                            saved = []
                            for i, name in enumerate(imgs[1:4], start=1):
                                ext = Path(name).suffix.lower() or ".jpg"
                                out = (WORK_DIR / f"panel_{i}{ext}").resolve()
                                out.write_bytes(zf.read(name))
                                saved.append(out)
                            return (
                                {
                                    "identifier": identifier,
                                    "title": str(doc.get("title", "3D Comic Chronicle")),
                                    "year": str(doc.get("year", "Classic")),
                                    "description": str(doc.get("description", ""))[:400],
                                },
                                saved,
                            )
            except Exception as exc:
                print(f"Skipping {identifier}: {exc}", flush=True)

    raise RuntimeError("Could not retrieve comic assets for 3D scene.")


def _parse_story_json(raw: str, comic: dict) -> dict | None:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()
    data = json.loads(cleaned)
    if not data.get("narration"):
        return None
    title = str(data.get("title", f"{comic['title']} 3D #Shorts"))[:95]
    if "#shorts" not in title.lower():
        title = f"{title} #Shorts"[:100]
    return {
        "title": title,
        "description": str(data.get("description", "3D animated comic story short #Shorts #3DAnimation")),
        "tags": [str(t) for t in data.get("tags", ["shorts", "3danimation", "comics"])][:10],
        "narration": str(data["narration"]).strip(),
    }


def generate_script(gemini_key: str, comic: dict) -> dict:
    prompt = (
        f"Write a punchy 24-30 second YouTube Short narration with lively dialogue beats based on this comic:\n"
        f"Title: {comic['title']} ({comic['year']})\n"
        f"Details: {comic['description']}\n\n"
        "Keep it around 60-75 spoken words, energetic and dramatic, with natural spoken lines "
        "(no stage/speaker prefixes like 'Narrator:').\n"
        "Return ONLY valid JSON without markdown:\n"
        "{\n"
        '  "title": "3D Comic Story Title #Shorts",\n'
        '  "description": "3D animated comic story short #Shorts #3DAnimation #Comics",\n'
        '  "tags": ["shorts", "3danimation", "comics", "blender3d"],\n'
        '  "narration": "Spoken story and dialogue text."\n'
        "}"
    )

    # 1. Try Groq first if GROQ_API_KEY is configured
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key:
        for groq_model in ("openai/gpt-oss-120b", "qwen/qwen3.6-27b", "llama-3.3-70b-versatile"):
            try:
                print(f"Generating script with Groq ({groq_model})...", flush=True)
                g_resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {groq_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": groq_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.8,
                    },
                    timeout=30,
                )
                g_resp.raise_for_status()
                content = g_resp.json()["choices"][0]["message"]["content"]
                parsed = _parse_story_json(content, comic)
                if parsed:
                    print(f"Script generated via Groq ({groq_model}).", flush=True)
                    return parsed
            except Exception as exc:
                print(f"Groq model {groq_model} failed: {exc}", flush=True)

    # 2. Try Gemini models as fallback
    if gemini_key:
        client = genai.Client(api_key=gemini_key)
        for model_name in ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"):
            for attempt in range(2):
                try:
                    print(f"Generating script with Gemini ({model_name}, attempt {attempt + 1})...", flush=True)
                    res = client.models.generate_content(model=model_name, contents=prompt)
                    parsed = _parse_story_json(res.text or "", comic)
                    if parsed:
                        print(f"Script generated via Gemini ({model_name}).", flush=True)
                        return parsed
                except Exception as exc:
                    print(f"Gemini {model_name} attempt {attempt + 1} error: {exc}", flush=True)
                    time.sleep(2 * (attempt + 1))

    # 3. Deterministic fallback so the pipeline never stalls
    return {
        "title": f"{comic['title'][:75]} 3D #Shorts"[:100],
        "description": "3D animated comic story short #Shorts #3DAnimation",
        "tags": ["shorts", "3danimation", "comics"],
        "narration": (
            f"Step inside {comic['title']}. Every shadow hides a secret, and every turn brings a twist. "
            "Watch out behind you, they know we are here! The adventure has only just begun."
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
    return max(float(out), 8.0)


def generate_voice_and_srt(narration: str, out_mp3: Path, out_srt: Path) -> None:
    clean_text = re.sub(r"[—–]+", ", ", narration)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    voices = ["en-US-ChristopherNeural", "en-US-GuyNeural", "en-GB-RyanNeural", "en-US-AndrewNeural"]
    timings = []
    saved = False

    async def _edge(v_name: str):
        t_list = []
        buf = bytearray()
        comm = edge_tts.Communicate(text=clean_text, voice=v_name)
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                st = chunk["offset"] / 10_000_000.0
                du = chunk["duration"] / 10_000_000.0
                t_list.append((st, max(st + du, st + 0.25), chunk["text"]))
        if len(buf) > 1000:
            out_mp3.write_bytes(bytes(buf))
            return t_list
        raise RuntimeError("Empty edge-tts output")

    for v in voices:
        for attempt in range(2):
            try:
                timings = asyncio.run(_edge(v))
                saved = True
                break
            except Exception as exc:
                print(f"edge-tts ({v}) failed: {exc}", flush=True)
                time.sleep(2)
        if saved:
            break

    if not saved:
        try:
            from gtts import gTTS

            gTTS(text=clean_text, lang="en", slow=False).save(str(out_mp3))
            saved = out_mp3.exists() and out_mp3.stat().st_size > 1000
        except Exception as exc:
            print(f"gTTS failed: {exc}", flush=True)

    if not saved:
        wav_p = WORK_DIR / "fallback.wav"
        subprocess.run(["espeak-ng", "-v", "en-us", "-s", "165", "-w", str(wav_p), clean_text], check=True)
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
        t1 = min(max(grp[-1][1], t0 + 0.5), duration)
        txt = " ".join(x[2] for x in grp)
        lines.append(f"{cue}\n{format_srt_time(t0)} --> {format_srt_time(t1)}\n{txt}\n")
        cue += 1

    out_srt.write_text("\n".join(lines), encoding="utf-8")


def render_3d_blender_video(panel_paths: list[Path], audio_path: Path, srt_path: Path, final_mp4: Path) -> None:
    duration = get_audio_duration(audio_path)
    fps = 24
    total_frames = max(int(math.ceil(duration * fps)), 192)
    frames_dir = (WORK_DIR / "frames").resolve()
    frames_dir.mkdir(exist_ok=True)
    p_str = [str(p.resolve()) for p in panel_paths[:3]]

    blender_code = """
import math
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 12
scene.render.resolution_x = 1080
scene.render.resolution_y = 1920
scene.render.fps = __FPS__
scene.frame_start = 1
scene.frame_end = __TOTAL_FRAMES__

# World lighting
world = bpy.data.worlds.new("World3D")
scene.world = world
if not world.use_nodes:
    world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.04, 0.06, 0.12, 1.0)
    bg.inputs[1].default_value = 1.2

# 3D Floor stage
bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, -2.2))
floor = bpy.context.active_object
floor_mat = bpy.data.materials.new("StageMat")
if not floor_mat.use_nodes:
    floor_mat.use_nodes = True
bsdf = floor_mat.node_tree.nodes.get("Principled BSDF")
bsdf.inputs["Base Color"].default_value = (0.08, 0.09, 0.14, 1.0)
bsdf.inputs["Roughness"].default_value = 0.25
floor.data.materials.append(floor_mat)

# Key & rim lights
bpy.ops.object.light_add(type='AREA', location=(3.5, -4.5, 4.0))
key = bpy.context.active_object
key.data.energy = 450
key.data.color = (1.0, 0.92, 0.8)

bpy.ops.object.light_add(type='POINT', location=(-3.0, -2.0, 1.5))
rim = bpy.context.active_object
rim.data.energy = 250
rim.data.color = (0.35, 0.65, 1.0)

# Place 3D comic diorama cards in depth
panel_files = __PANEL_FILES__
positions = [(-1.8, 1.5, 0.2), (0.0, 0.0, 0.5), (1.8, 1.6, 0.1)]
rotations = [(0.0, 0.0, 0.25), (0.0, 0.0, 0.0), (0.0, 0.0, -0.25)]

for idx, img_path in enumerate(panel_files):
    bpy.ops.mesh.primitive_plane_add(size=3.2, location=positions[idx % len(positions)])
    card = bpy.context.active_object
    card.scale = (1.0, 1.35, 1.0)
    card.rotation_euler = rotations[idx % len(rotations)]

    mat = bpy.data.materials.new(f"PanelMat_{idx}")
    if not mat.use_nodes:
        mat.use_nodes = True
    nt = mat.node_tree
    m_bsdf = nt.nodes.get("Principled BSDF")
    tex_img = nt.nodes.new("ShaderNodeTexImage")
    tex_img.image = bpy.data.images.load(img_path)
    nt.links.new(tex_img.outputs["Color"], m_bsdf.inputs["Base Color"])
    m_bsdf.inputs["Roughness"].default_value = 0.45
    card.data.materials.append(mat)

# Animated 3D camera sweeping through the diorama
bpy.ops.object.camera_add(location=(0.0, -6.5, 0.4))
cam = bpy.context.active_object
scene.camera = cam

for f in range(1, __TOTAL_FRAMES__ + 1, 4):
    t = (f - 1) / max(__TOTAL_FRAMES__ - 1, 1)
    cam.location.x = math.sin(t * math.pi * 1.5) * 1.6
    cam.location.y = -6.8 + t * 2.2
    cam.location.z = 0.2 + math.sin(t * math.pi) * 0.6
    cam.rotation_euler = (math.radians(86), 0.0, -cam.location.x * 0.12)
    cam.keyframe_insert(data_path="location", frame=f)
    cam.keyframe_insert(data_path="rotation_euler", frame=f)

# Render PNG frames and assemble with FFmpeg
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = "__FRAMES_DIR__/frame_"
bpy.ops.render.render(animation=True)
"""
    blender_code = (
        blender_code.replace("__FPS__", str(fps))
        .replace("__TOTAL_FRAMES__", str(total_frames))
        .replace("__PANEL_FILES__", json.dumps(p_str))
        .replace("__FRAMES_DIR__", str(frames_dir))
    )

    blender_script = WORK_DIR / "scene_3d.py"
    blender_script.write_text(blender_code, encoding="utf-8")

    print("Rendering 3D frames in Blender...", flush=True)
    subprocess.run(["blender", "--background", "--python", str(blender_script)], check=True)

    png_frames = sorted(frames_dir.glob("frame_*.png"))
    if not png_frames:
        raise RuntimeError("Blender did not render any PNG frames.")

    escaped_srt = str(srt_path.resolve()).replace("\\", "/").replace(":", "\\:")
    style = (
        "FontName=DejaVu Sans,FontSize=18,Bold=1,"
        "PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,BackColour=&H99000000,"
        "BorderStyle=3,Outline=2,Shadow=1,Alignment=2,MarginV=135"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frames_dir / "frame_%04d.png"),
            "-i",
            str(audio_path),
            "-vf",
            f"subtitles='{escaped_srt}':force_style='{style}',format=yuv420p",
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
            str(final_mp4),
        ],
        check=True,
    )
    print(f"Final 3D video with captions ready: {final_mp4}", flush=True)

def upload_to_youtube_short(video_path: Path, story: dict) -> str:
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
            "categoryId": "24",
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(str(video_path), chunksize=-1, resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    while resp is None:
        _, resp = req.next_chunk()

    vid = resp["id"]
    print(f"Uploaded 3D YouTube Short: https://youtube.com/shorts/{vid}", flush=True)
    return vid


def main() -> None:
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    require_env("YT_CLIENT_ID")
    require_env("YT_CLIENT_SECRET")
    require_env("YT_REFRESH_TOKEN")

    comic, pages = fetch_comic_assets()
    story = generate_script(gemini_key, comic)

    voice_mp3 = WORK_DIR / "voiceover.mp3"
    subs_srt = WORK_DIR / "captions.srt"
    generate_voice_and_srt(story["narration"], voice_mp3, subs_srt)

    final_mp4 = WORK_DIR / "short_3d.mp4"
    render_3d_blender_video(pages, voice_mp3, subs_srt, final_mp4)
    upload_to_youtube_short(final_mp4, story)


if __name__ == "__main__":
    main()
