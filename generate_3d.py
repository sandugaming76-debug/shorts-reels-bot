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
