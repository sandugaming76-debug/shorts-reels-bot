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


def render_fast_3d_snake_video(
    expression_beats: list[str],
    crops: dict[str, Path],
    audio_path: Path,
    srt_path: Path,
    final_mp4: Path,
) -> None:
    duration = min(get_audio_duration(audio_path), 18.0)
    fps = 20
    total_frames = max(int(math.ceil(duration * fps)), 120)
    frames_dir = (WORK_DIR / "frames_fast_3d").resolve()
    frames_dir.mkdir(exist_ok=True)

    ordered_paths = [str(crops[b]) for b in expression_beats if b in crops]
    if not ordered_paths and crops:
        ordered_paths = [str(p) for p in crops.values()]

    blender_code = """
import math
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 6
scene.cycles.use_denoising = False
scene.render.resolution_x = 720
scene.render.resolution_y = 1280
scene.render.fps = __FPS__
scene.frame_start = 1
scene.frame_end = __TOTAL_FRAMES__

world = bpy.data.worlds.new("DarkForestWorld")
scene.world = world
if not world.use_nodes:
    world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.03, 0.07, 0.04, 1.0)
    bg.inputs[1].default_value = 0.9

def make_mat(name, rgba, rough=0.32):
    mat = bpy.data.materials.new(name)
    if not mat.use_nodes:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = rough
    return mat

# Forest floor
bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, -1.6))
ground = bpy.context.active_object
ground.data.materials.append(make_mat("ForestMoss", (0.07, 0.16, 0.05, 1.0), rough=0.85))

# 3D spline-coiled snake body
curve_data = bpy.data.curves.new("SnakeSpineCurve", type='CURVE')
curve_data.dimensions = '3D'
curve_data.resolution_u = 20
curve_data.bevel_depth = 0.34
curve_data.bevel_resolution = 6

spline = curve_data.splines.new('BEZIER')
pts = [
    (-1.1, 0.8, -1.25),
    (-0.4, 0.1, -0.95),
    (0.6, 0.5, -1.10),
    (0.2, -0.4, -0.55),
    (-0.2, -0.8, 0.15),
    (0.0, -1.05, 0.85),
]
spline.bezier_points.add(len(pts) - 1)
for i, p in enumerate(pts):
    bp = spline.bezier_points[i]
    bp.co = p
    bp.handle_left_type = 'AUTO'
    bp.handle_right_type = 'AUTO'
    bp.radius = 0.25 + 0.85 * (i / max(len(pts) - 1, 1))

snake_body = bpy.data.objects.new("SnakeBody3D", curve_data)
scene.collection.objects.link(snake_body)
snake_body.data.materials.append(make_mat("SnakeScaleGreen", (0.14, 0.62, 0.14, 1.0), rough=0.28))

# Sculpted 3D snake head + eyes
head_parent = bpy.data.objects.new("SnakeHeadRoot", None)
head_parent.location = (0.0, -1.05, 1.05)
scene.collection.objects.link(head_parent)

bpy.ops.mesh.primitive_uv_sphere_add(segments=18, ring_count=12, radius=0.52, location=(0.0, 0.0, 0.0))
cranium = bpy.context.active_object
cranium.scale = (1.12, 1.25, 0.82)
cranium.parent = head_parent
cranium.data.materials.append(make_mat("SnakeHeadGreen", (0.16, 0.68, 0.15, 1.0), rough=0.25))

bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.38, location=(0.0, -0.35, -0.06))
snout = bpy.context.active_object
snout.scale = (1.05, 1.2, 0.72)
snout.parent = head_parent
snout.data.materials.append(make_mat("SnakeSnoutGreen", (0.22, 0.76, 0.18, 1.0), rough=0.25))

for side in (-0.30, 0.30):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.14, location=(side, -0.24, 0.22))
    eye = bpy.context.active_object
    eye.parent = head_parent
    eye.data.materials.append(make_mat(f"SnakeEye_{side}", (0.95, 0.82, 0.12, 1.0), rough=0.08))

    bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=8, radius=0.065, location=(side * 1.08, -0.35, 0.22))
    pupil = bpy.context.active_object
    pupil.parent = head_parent
    pupil.data.materials.append(make_mat(f"SnakePupil_{side}", (0.02, 0.02, 0.02, 1.0), rough=0.05))

# Expression panels in 3D space
expr_files = __EXPR_FILES__
expr_planes = []
if expr_files:
    for idx, img_path in enumerate(expr_files):
        bpy.ops.mesh.primitive_plane_add(size=1.8, location=(0.0, 1.35, 0.95))
        pl = bpy.context.active_object
        pl.rotation_euler = (math.radians(90), 0.0, 0.0)
        pl.hide_render = (idx != 0)
        pl.hide_viewport = (idx != 0)

        mat = bpy.data.materials.new(f"ExprMat_{idx}")
        if not mat.use_nodes:
            mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(img_path)
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.5
        pl.data.materials.append(mat)
        expr_planes.append(pl)

# Lighting
bpy.ops.object.light_add(type='SUN', location=(3.5, -3.5, 6.0))
sun = bpy.context.active_object
sun.data.energy = 3.0

bpy.ops.object.light_add(type='POINT', location=(-2.5, -1.8, 2.0))
rim = bpy.context.active_object
rim.data.energy = 260
rim.data.color = (0.35, 0.95, 0.55)

# Camera
bpy.ops.object.camera_add(location=(0.0, -4.4, 0.95))
cam = bpy.context.active_object
scene.camera = cam

num_expr = len(expr_planes)
for f in range(1, __TOTAL_FRAMES__ + 1, 3):
    t = (f - 1) / max(__TOTAL_FRAMES__ - 1, 1)

    head_parent.location.x = math.sin(t * math.pi * 4.0) * 0.28
    head_parent.location.z = 1.05 + abs(math.sin(t * math.pi * 5.0)) * 0.18
    head_parent.rotation_euler = (
        math.radians(8 + math.sin(t * math.pi * 6.0) * 12),
        math.cos(t * math.pi * 3.0) * 0.14,
        math.sin(t * math.pi * 3.0) * 0.35,
    )
    head_parent.keyframe_insert(data_path="location", frame=f)
    head_parent.keyframe_insert(data_path="rotation_euler", frame=f)

    hook_zoom = max(0.0, 1.0 - (t / 0.22))
    cam.location.x = math.sin(t * math.pi * 2.5) * 0.65
    cam.location.y = -4.6 + hook_zoom * 1.15 + math.sin(t * math.pi) * 0.45
    cam.location.z = 0.95 + math.cos(t * math.pi * 2.0) * 0.18
    cam.rotation_euler = (math.radians(84), 0.0, -cam.location.x * 0.14)
    cam.keyframe_insert(data_path="location", frame=f)
    cam.keyframe_insert(data_path="rotation_euler", frame=f)

    if num_expr > 0:
        active_idx = min(int(t * num_expr), num_expr - 1)
        for p_idx, pl in enumerate(expr_planes):
            hidden = (p_idx != active_idx)
            pl.hide_render = hidden
            pl.hide_viewport = hidden
            pl.keyframe_insert(data_path="hide_render", frame=f)
            pl.keyframe_insert(data_path="hide_viewport", frame=f)

scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = "__FRAMES_DIR__/frame_"
bpy.ops.render.render(animation=True)
"""
    blender_code = (
        blender_code.replace("__FPS__", str(fps))
        .replace("__TOTAL_FRAMES__", str(total_frames))
        .replace("__EXPR_FILES__", json.dumps(ordered_paths))
        .replace("__FRAMES_DIR__", str(frames_dir))
    )

    blender_script = WORK_DIR / "scene_3d_telugu_fast.py"
    blender_script.write_text(blender_code, encoding="utf-8")

    print(f"Rendering {total_frames} fast 3D frames at 720x1280 (6 samples)...", flush=True)
    subprocess.run(["blender", "--background", "--python", str(blender_script)], check=True)

    png_frames = sorted(frames_dir.glob("frame_*.png"))
    if not png_frames:
        raise RuntimeError("Blender did not render any frames.")

    escaped_srt = str(srt_path.resolve()).replace("\\", "/").replace(":", "\\:")
    style = (
        "FontName=Noto Sans Telugu,FontSize=18,Bold=1,"
        "PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,BackColour=&H99000000,"
        "BorderStyle=3,Outline=2,Shadow=1,Alignment=2,MarginV=120"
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
            f"subtitles='{escaped_srt}':force_style='{style}',scale=1080:1920,format=yuv420p",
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
    print(f"Final Telugu 3D dark comedy Short ready: {final_mp4}", flush=True)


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
            "categoryId": "23",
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
    print(f"Uploaded Telugu 3D Dark Comedy Short: https://youtube.com/shorts/{vid}", flush=True)
    return vid


def main() -> None:
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    require_env("YT_CLIENT_ID")
    require_env("YT_CLIENT_SECRET")
    require_env("YT_REFRESH_TOKEN")

    crops = prepare_expression_crops()
    story = generate_telugu_dark_script(gemini_key)
    print("Generated Telugu title:", story["title"], flush=True)

    voice_mp3 = WORK_DIR / "telugu_voice.mp3"
    subs_srt = WORK_DIR / "telugu_captions.srt"
    generate_telugu_voice_and_srt(story["narration"], voice_mp3, subs_srt)

    final_mp4 = WORK_DIR / "telugu_snake_dark_comedy.mp4"
    render_fast_3d_snake_video(story["expression_beats"], crops, voice_mp3, subs_srt, final_mp4)
    upload_to_youtube_short(final_mp4, story)


if __name__ == "__main__":
    main()
