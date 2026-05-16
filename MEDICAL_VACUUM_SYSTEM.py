# MEDICAL_VACUUM_SYSTEM.py — Unified Vacuum Master
# Handles camera + voice + Xbox simultaneously using the Vacuum Pump.
#
# ─────────────────────────────────────────────────────────────
# 🚀 UNIFIED FEATURES:
#   - CIRCLES MODE   : X/A/B = blue/green/red circle (camera).
#   - SQUARES MODE   : X/A/B = blue/green/red square (camera).
#   - MEDICAL ZONE 2 : green_capsule / yellow_capsule / forceps (fixed paths).
#   - MEDICAL WORKSPACE: YOLO detection (bottle/scissors/scalpel).
#   - HOVER WAYPOINT: robot passes through conveyor joints before every place.
#   - AUTO-COLLISION CLEARING: Recovers from hits automatically.
#   - VACUUM SAFETY: Calls update_tool() for correct Z-height.
#
# 🎮 XBOX CONTROLS:
#   - [RB] Button  : Cycle modes → Circles → Squares → Medical Zone 2 → Medical Workspace.
#   - [LB] Button  : Greeting nod.
#   - [X] [A] [B]  : Pick object in current mode.
#   - [R3]         : (disabled — does nothing).
#   - [Y] Button   : Move to HOME pose.
#   - [Back] Button: Switch to Voice Control.
#   - [RT] / [LT]  : Vacuum SUCK / Vacuum RELEASE manually.
#   - Sticks/D-Pad : Smooth manual jogging (0.20 deadzone).
#
# 🎤 VOICE COMMANDS:
#   - Say "Hello"                  : Wake word + robot nod.
#   - "Pick [colour] circle/square": Pick kit object via camera.
#   - "green capsule" / "yellow capsule" / "forceps": Medical Zone 2 fixed path.
#   - "bottle" / "scissors" / "scalpel": Medical Workspace (camera + YOLO).
#   - "Switch"                     : Switch back to Xbox Mode.
#
# 📦 TRAJECTORY:
#   Camera objects : OBSERVE_JOINTS → detect → pick → hover → place → HOME
#   Med Zone 2     : Fixed approach joints → pick → fixed place joints → HOME
# ─────────────────────────────────────────────────────────────

import math
import os
import re
import threading
import time

import cv2
import numpy as np
import speech_recognition as sr

from pyniryo import NiryoRobot, ObjectColor, ObjectShape, JointsPosition

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    import pygame
except ImportError:
    pygame = None

# ROBOT_IP is selected at startup via the connection menu (Hotspot / Ethernet / Simulation).
# Do not hardcode here — main() sets it before connect_robot() is called.
ROBOT_IP = None
# Pick workspace saved on the robot (Niryo Studio → Vision → Workspaces).
PICK_WORKSPACE = os.environ.get("NED2_PICK_WORKSPACE", "bundle_workspace")
WAKE_WORD = "hello"
HOME_JOINTS = [0.0, 0.499, -1.25, 0.0, 0.0, 0.0]
# Full view of workspace before vision (approach pose).
OBSERVE_JOINTS = [-1.5688, 0.4539, -0.3371, -0.0198, -1.6905, 0.1304]
# Mode 2: map bbox centre in the image to workspace 0..1 (crude linear fit — tweak if picks miss).
REL_MARGIN_X = 0.12
REL_MARGIN_Y = 0.15
YOLO_PICK_CONF = 0.30
# Re-check camera before "not found" + home (Niryo vision + YOLO).
VISION_LOOK_SEC = 10.0
VISION_LOOK_SLEEP = 0.5

PICK_WORDS = ["pick", "grab", "take", "get", "move", "give me", "prepare"]
STOP_WORDS = ["stop", "exit", "quit", "cancel", "terminate", "shutdown", "halt"]
SWITCH_SYNONYMS = ["switch", "controller", "xbox", "gamepad"]
VOICE_SYNONYMS = ["voice", "microphone", "mic", "listen"]

# Joint limits (Ned2 rad) 
JOINT_LIMITS = [
    (-2.96, 2.96),
    (-1.83, 0.61),
    (-1.34, 1.57),
    (-2.09, 2.09),
    (-1.92, 1.05),
    (-2.53, 2.53),
]

# Six kit objects: name in speech -> (color, shape) for vision_pick
# Circles are the DEFAULT detection targets (X/A/B buttons).
# Squares are picked only via L3/R3 stick-click or voice "square" command.
OBJECTS = {
    "red circle":   (ObjectColor.RED,   ObjectShape.CIRCLE),
    "blue circle":  (ObjectColor.BLUE,  ObjectShape.CIRCLE),
    "green circle": (ObjectColor.GREEN, ObjectShape.CIRCLE),
    "red square":   (ObjectColor.RED,   ObjectShape.SQUARE),
    "blue square":  (ObjectColor.BLUE,  ObjectShape.SQUARE),
    "green square": (ObjectColor.GREEN, ObjectShape.SQUARE),
}

# ─── HOVER (conveyor joints) ───────────────────────────────────────────────────
# Robot moves to these joints BEFORE and AFTER every place operation.
CONVEYOR_JOINTS = [0.0, 0.5, -1.251, -0.005, -0.011, -0.038]

# ─── HARDCODED PLACE POSITIONS (per item) ──────────────────────────────────────
# Format: (x_mm, y_mm, z_mm, rx, ry, rz)  — converted to metres inside place_on_conveyor.
# Key matches OBJECTS dict keys exactly.
ITEM_PLACE_POSITIONS = {
    "red circle":   (211.0, -150.0, 64.0, 2.771, 1.515, 2.460),
    "blue circle":  (211.0, -100.0, 64.0, 2.771, 1.515, 2.460),
    "green circle": (211.0,  -50.0, 64.0, 2.800, 1.400, 2.876),
    "green square": (211.0,    0.0, 64.0, 2.400, 1.470, 2.916),
    "blue square":  (211.0,   70.0, 64.0, 1.590, 1.436, 2.332),
    "red square":   (211.0,  140.0, 64.0, 1.590, 1.436, 2.332),
}


def kit_object_label(color, shape):
    """Human-readable e.g. 'red circle' for logs (not ObjectColor.RED …)."""
    for name, (c, s) in OBJECTS.items():
        if c == color and s == shape:
            return name
    return f"{color} {shape}"


robot = None
lock = threading.Lock()
# camera overlay: None = all, or ("RED","CIRCLE") etc.
show_only = None
running = True
status = ""
is_routine_running = False
xbox_armed = False
# Voice picks / overlay / home
voice_session_active = False
hello_primed = False  
joystick = None  # pygame joystick, set in init_joystick()

_last_xbox_lb_nod_time = 0.0
_last_xbox_rb_pressed = False
_last_xbox_y_pressed  = False   # edge-detect Y for emergency home
# RB cycles: "circles" -> "squares" -> "med_zone2" -> "med_workspace"
_xbox_mode = "circles"
_xbox_lt_was_pressed = False
_xbox_rt_was_pressed = False
abort_requested = False   # set True by emergency_home() to signal running routines

# Vision: "1" = kit shapes, "2" = YOLO medical (set at startup only).
vision_mode = "1"
yolo_model = None  # set when vision mode 2 is chosen at startup

MODE_CYCLE = ["circles", "squares", "med_zone2", "med_workspace"]
MODE_NAMES = {
    "circles":       "CIRCLES MODE",
    "squares":       "SQUARES MODE",
    "med_zone2":     "MEDICAL ZONE 2 MODE",
    "med_workspace": "MEDICAL WORKSPACE MODE",
}

# ─── MEDICAL ZONE 2 — Fixed pick-and-place paths ─────────────────────────────
# Trajectory per object:  path1 → path2 → pick → path2 → path1 → place → ascend → HOME
#   poses[0] = Pick  (Locker / object location)
#   poses[1] = Place (Conveyor / destination)
#   poses[2] = Path1 (Safe Transit — also reused as post-place ascend)
#   poses[3] = Path2 (Approach near pick zone)
#
# Only "drug" (bottle) is active. red_circle and blue_circle are commented out
# — those colours go through the camera workspace instead.
OBJECT_ROUTES = {
    # ── vitamin — X button ─────────────────────────────────────────
    "vitamin": {
        "poses": [
            [-2.37, -0.58, -0.59, -0.09, -0.47,  0.02],   # [0] Pick  (Locker)
            [ 0.56, -0.29, -0.60,  0.09, -0.61,  0.22],   # [1] Place (Conveyor)
            [ 0.00,  0.30, -0.50,  0.00, -1.57,  0.00],   # [2] Path1 (Safe Transit)
            [-2.53, -0.06, -0.18,  0.01, -1.42, -0.02],   # [3] Path2 (Approach)
        ],
        "color": ObjectColor.RED,
        "shape": ObjectShape.CIRCLE,
    },

    # ── bottle — A button ─────────────────────────────────────────
    "bottle": {
        "poses": [
            [-2.35, -0.75, -0.24, -0.14, -0.61,  1.318],  # [0] Pick
            [ 0.09, -0.19, -0.79,  0.02, -0.64, -1.38],   # [1] Place
            [ 0.00,  0.30, -0.50,  0.00, -1.57,  0.00],   # [2] Path1 / Ascend
            [-2.53, -0.06, -0.18,  0.01, -1.42,  1.318],  # [3] Path2
        ],
        "color": ObjectColor.BLUE,
        "shape": ObjectShape.CIRCLE,
    },

    # ── drug (bottle) — B button ─────────────────────────────────────────
    "drug": {
        "poses": [
            [-2.25, -0.74, -0.02, -0.13, -0.85, -0.17],   # [0] Pick
            [-0.40, -0.11, -0.65, -0.06, -0.88, -0.27],   # [1] Place
            [ 0.00,  0.30, -0.50,  0.00, -1.57,  0.00],   # [2] Path1 / Ascend
            [-2.348,-0.057, 0.183, 0.011,-1.428,-0.018],  # [3] Path2
        ],
        "color": ObjectColor.GREEN,
        "shape": ObjectShape.CIRCLE,
    },
}
# Backwards-compat alias used internally
MED_ZONE2_PATHS = OBJECT_ROUTES

# Voice aliases for med fixed zone (fixed path, no camera).
# IMPORTANT: Do NOT put colour+shape words here (e.g. "red circle", "blue circle").
# Those must reach the camera workspace — only unique trigger words go here.
MED_ZONE2_ALIASES = {
    "vitamin": "vitamin",
    "bottle":  "bottle",
    "drug":    "drug",
}

# YOLO coco ids (medical mapping uses toothbrush as "scalpel")
BOTTLE, SCISSORS, SCALPEL = 39, 76, 79
YOLO_LABELS = {
    BOTTLE: "bottle",
    SCISSORS: "scissors",
    SCALPEL: "scalpel",
}
YOLO_CONF_THRESH = {
    BOTTLE: YOLO_PICK_CONF,
    SCISSORS: YOLO_PICK_CONF,
    # Lower threshold so pen-like slim objects can be treated as a "scalpel" proxy.
    SCALPEL: 0.22,
}
# YOLO pick tuning: small rel offsets from bbox center (workspace frame).
# Positive dy means "slightly farther" in workspace Y.
YOLO_GRASP_OFFSETS = {
    BOTTLE: (0.00, 0.04),
    SCISSORS: (0.00, 0.03),
    SCALPEL: (0.00, 0.02),
}
YOLO_STABLE_HITS = 5


def pixel_to_workspace_rel(cx, cy, fw, fh):
    """Image pixel (cx,cy) -> relative workspace x,y in [0,1] (simple student mapping)."""
    mx, my = REL_MARGIN_X, REL_MARGIN_Y
    xr = (cx - fw * mx) / (fw * (1 - 2 * mx))
    yr = 1.0 - (cy - fh * my) / (fh * (1 - 2 * my))
    return max(0.02, min(0.98, xr)), max(0.02, min(0.98, yr))


def log(level, message):
    icons = {
        "INFO": "ℹ️ ",
        "ACTION": "⚙️ ",
        "SUCCESS": "✅ ",
        "ERROR": "❌ ",
        "ROBOT": "🤖 ",
        "VOICE": "🎤 ",
        "WARN": "⚠️ ",
        "XBOX": "🎮 ",
    }
    print(f"{icons.get(level, '• ')} [{level}] {message}")


def connect_robot():
    global robot
    try:
        log("ROBOT", f"Attempting connection to {ROBOT_IP}...")
        robot = NiryoRobot(ROBOT_IP)
        robot.clear_collision_detected()
        try:
            robot.set_learning_mode(False)
        except Exception:
            pass
        robot.calibrate_auto()
        log("ROBOT", "Updating tool and setting smoothness...")
        robot.update_tool()
        robot.set_arm_max_velocity(60)  # Smooth motion for 'super accurate' picking
        log("SUCCESS", "Real Arm connected, updated, and calibrated.")
        return True
    except Exception as e:
        log("ERROR", f"Failed to connect: {e}")
        return False


def resolve_workspaces():
    """Confirm pick workspace name exists on the robot."""
    global PICK_WORKSPACE
    if robot is None:
        return
    try:
        ws = robot.get_workspace_list()
    except Exception as e:
        log("WARN", f"Could not list workspaces: {e}")
        return
    log("INFO", f"Workspaces on robot: {ws if ws else '(none)'}")
    if PICK_WORKSPACE in ws:
        log("SUCCESS", f"Pick workspace '{PICK_WORKSPACE}' OK.")
    else:
        log(
            "ERROR",
            f"Pick workspace '{PICK_WORKSPACE}' missing (-302 on pick). "
            "Save it in Studio or set NED2_PICK_WORKSPACE.",
        )
        if ws:
            alt = input(f"Type pick workspace name from {ws!r} (Enter = keep name): ").strip()
            if alt in ws:
                PICK_WORKSPACE = alt
                log("SUCCESS", f"Using pick workspace '{PICK_WORKSPACE}'.")


def move_joints(j, is_emergency=False):
    if robot is None:
        return
    if abort_requested and not is_emergency:
        raise Exception("Abort requested by emergency home")
    with lock:
        if abort_requested and not is_emergency:
            raise Exception("Abort requested by emergency home")
        robot.move(JointsPosition(*j))


def place_on_conveyor(item_label):
    """
    Trajectory after pick:
      1. move_joints(CONVEYOR_JOINTS)   — hover / safe transit pose.
      2. robot.move_pose(x,y,z,rx,ry,rz) — move to item's fixed place position.
      3. push_air_vacuum_pump()         — release item.
      4. move_joints(CONVEYOR_JOINTS)   — lift back to hover.

    Positions in ITEM_PLACE_POSITIONS are (x_mm, y_mm, z_mm, rx_rad, ry_rad, rz_rad).
    x/y/z are converted to metres before sending to the robot.
    """
    if robot is None:
        return
    with lock:
        try: robot.clear_collision_detected()
        except: pass

    raw = ITEM_PLACE_POSITIONS.get(item_label)
    if raw is None:
        log("WARN", f"No place position for '{item_label}' — releasing at hover.")
        move_joints(CONVEYOR_JOINTS)
        with lock:
            robot.push_air_vacuum_pump()
        return

    # Convert mm → metres; orientations are already in radians, pass as-is.
    xm  = raw[0] / 1000.0
    ym  = raw[1] / 1000.0
    zm  = raw[2] / 1000.0
    rx, ry, rz = raw[3], raw[4], raw[5]

    log("ACTION", f"Hover → CONVEYOR_JOINTS before placing '{item_label}'")

    # Step 1 — hover
    move_joints(CONVEYOR_JOINTS)
    time.sleep(0.25)

    # Step 2 — place
    try:
        log("ACTION", f"Placing '{item_label}' at x={xm:.3f} y={ym:.3f} z={zm:.3f} m | rx={rx} ry={ry} rz={rz} rad")
        with lock:
            robot.move_pose(xm, ym, zm, rx, ry, rz)
        time.sleep(0.15)

        # Step 3 — release
        with lock:
            robot.push_air_vacuum_pump()
        time.sleep(0.25)

        # Step 4 — back to hover
        move_joints(CONVEYOR_JOINTS)

    except Exception as e:
        log("WARN", f"Place pose failed for '{item_label}' ({e}); releasing at hover.")
        with lock:
            try: robot.clear_collision_detected()
            except: pass
        move_joints(CONVEYOR_JOINTS)
        with lock:
            robot.push_air_vacuum_pump()


def greeting_motion():
    """Small nod after wake word (ack)."""
    if robot is None:
        return
    log("ROBOT", "Performing greeting motion...")
    with lock:
        try:
            robot.clear_collision_detected()
        except Exception:
            pass
        current = list(robot.get_joints())
    nod_up = current[:]
    nod_up[4] = current[4] + 0.3
    nod_down = current[:]
    nod_down[4] = current[4] - 0.3
    move_joints(nod_up)
    time.sleep(0.3)
    move_joints(nod_down)
    time.sleep(0.3)
    move_joints(current)


def get_camera_frame():
    """
    Grab one frame from the Niryo camera.
    Handles both pyniryo API styles and catches UnicodeDecodeError.
    """
    if robot is None:
        return None
    for _attempt in range(3):
        try:
            with lock:
                raw = robot.get_img_compressed()
            if isinstance(raw, tuple):
                data = raw[1] if len(raw) >= 2 else raw[0]
            else:
                data = raw
            if data is None or (isinstance(data, (bytes, bytearray)) and len(data) == 0):
                return None
            if isinstance(data, np.ndarray) and data.ndim == 3:
                return data
            if isinstance(data, str):
                data = data.encode("latin-1")
            buf = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if frame is not None:
                return frame
        except UnicodeDecodeError:
            log("WARN", "Camera frame decode error (UnicodeDecodeError) — retrying...")
            time.sleep(0.15)
        except Exception as e:
            log("WARN", f"Camera frame error: {e}")
            time.sleep(0.15)
    return None


def vision_pick_and_place(color, shape):
    """
    Full trajectory:
      OBSERVE_JOINTS  → detect on bundle_workspace
      → pick pose     → HOVER (209,0,300)
      → place slot    → HOVER (lift)
      → HOME_JOINTS
    """
    global status, is_routine_running, abort_requested, routine_thread
    is_routine_running = True
    abort_requested = False
    routine_thread = threading.current_thread()
    log("ROBOT", f"PICK {kit_object_label(color, shape)}")
    try:
        # 1. Move to observation pose
        move_joints(OBSERVE_JOINTS)
        time.sleep(0.5)

        # 2. Detect in bundle_workspace
        t_end = time.time() + VISION_LOOK_SEC
        found, pose, sh, col = False, None, None, None
        while time.time() < t_end:
            time.sleep(VISION_LOOK_SLEEP)
            with lock:
                found, pose, sh, col = robot.get_target_pose_from_cam(
                    PICK_WORKSPACE, 0.0, shape, color
                )
            if found:
                time.sleep(0.2)
                break
        if not found:
            status = "not found"
            log("WARN", f"Object not in workspace after {VISION_LOOK_SEC:.0f}s — going home.")
            move_joints(HOME_JOINTS)
            return

        # 3. Pick
        log("INFO", f"Detected {kit_object_label(col, sh)} — picking.")
        with lock:
            try: robot.clear_collision_detected()
            except: pass
            robot.push_air_vacuum_pump()
            time.sleep(0.3)
            robot.pick(pose)
        log("SUCCESS", "Pick complete.")

        # 4. Hover → place → hover (inside place_on_conveyor)
        item_label = kit_object_label(color, shape)
        log("ACTION", f"Trajectory: pick done → hover → place '{item_label}' → hover → home")
        place_on_conveyor(item_label)

        # 5. Home
        move_joints(HOME_JOINTS)
        with lock:
            robot.push_air_vacuum_pump()
        status = "done"
    except Exception as e:
        status = "error"
        log("ERROR", str(e))
        with lock:
            try: robot.clear_collision_detected()
            except: pass
    finally:
        if threading.current_thread() == routine_thread:
            is_routine_running = False
            routine_thread = None


def yolo_target_pose_from_cam(model, coco_id):
    """
    get_target_pose_from_cam-like helper for YOLO mode.
    Returns (found, pose, conf, xr, yr, saw_frame) after a short stable detection window.
    """
    t_end = time.time() + VISION_LOOK_SEC
    hits = []
    saw_frame = False
    conf = 0.0
    while time.time() < t_end:
        if abort_requested:
            raise Exception("Abort requested by emergency home")
        img = get_camera_frame()
        if img is None:
            time.sleep(VISION_LOOK_SLEEP)
            continue
        saw_frame = True
        r = model(img, verbose=False)[0]
        best = None
        conf = 0.0
        for b in r.boxes:
            if int(b.cls[0]) != coco_id:
                continue
            c = float(b.conf[0])
            if c > conf:
                conf, best = c, b
        min_conf = YOLO_CONF_THRESH.get(coco_id, YOLO_PICK_CONF)
        if best is None or conf < min_conf:
            time.sleep(VISION_LOOK_SLEEP)
            continue
 
        x1, y1, x2, y2 = map(float, best.xyxy[0])
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        # Bias grasp point slightly down inside the box for elongated medical objects.
        cy += 0.08 * (y2 - y1)
        fh, fw = img.shape[:2]
        xr, yr = pixel_to_workspace_rel(cx, cy, fw, fh)
        dx, dy = YOLO_GRASP_OFFSETS.get(coco_id, (0.0, 0.0))
        xr = max(0.02, min(0.98, xr + dx))
        yr = max(0.02, min(0.98, yr + dy))

        hits.append((xr, yr, conf))
        if len(hits) > YOLO_STABLE_HITS:
            hits.pop(0)
        if len(hits) < YOLO_STABLE_HITS:
            time.sleep(VISION_LOOK_SLEEP)
            continue

        xs = [h[0] for h in hits]
        ys = [h[1] for h in hits]
        cs = [h[2] for h in hits]
        xr_avg = float(np.mean(xs))
        yr_avg = float(np.mean(ys))
        conf_avg = float(np.mean(cs))
        pose = robot.get_target_pose_from_rel(PICK_WORKSPACE, 0.0, xr_avg, yr_avg, 0.0)
        return True, pose, conf_avg, xr_avg, yr_avg, saw_frame

    return False, None, conf, None, None, saw_frame


def yolo_pick_and_place(model, coco_id):
    """Mode 2: YOLO detect -> pick -> hover -> place slot -> hover -> home."""
    global status, is_routine_running, abort_requested, routine_thread
    is_routine_running = True
    abort_requested = False
    routine_thread = threading.current_thread()
    name = YOLO_LABELS.get(coco_id, f"class-{coco_id}")
    log("ROBOT", f"PICK {name}")
    try:
        move_joints(OBSERVE_JOINTS)
        time.sleep(0.5)
        found, pose, conf, xr, yr, saw_frame = yolo_target_pose_from_cam(model, coco_id)
        if not saw_frame:
            status = "no cam"
            log("WARN", "No camera frame from robot.")
            move_joints(HOME_JOINTS)
            return
        if not found:
            status = "not found"
            log("WARN", f"Object not in workspace after {VISION_LOOK_SEC:.0f}s — going home.")
            move_joints(HOME_JOINTS)
            return
        log("INFO", f"Detected {name} — moving to pick.")
        log("INFO", f"YOLO stable target -> rel x={xr:.2f} y={yr:.2f} (conf~{conf:.2f})")
        with lock:
            try: robot.clear_collision_detected()
            except: pass
            robot.push_air_vacuum_pump()
            time.sleep(0.3)
            robot.pick(pose)
        log("SUCCESS", f"Pick complete — trajectory: hover → place '{name}' → hover → home")
        place_on_conveyor(name)
        move_joints(HOME_JOINTS)
        with lock:
            robot.push_air_vacuum_pump()
        status = "done"
    except Exception as e:
        status = "error"
        log("ERROR", str(e))
        with lock:
            try: robot.clear_collision_detected()
            except: pass
    finally:
        if threading.current_thread() == routine_thread:
            is_routine_running = False
            routine_thread = None


def init_joystick():
    """Init pygame and the first connected Xbox controller."""
    global joystick
    joystick = None
    if pygame is None:
        log("WARN", "pygame not installed — Xbox disabled (pip install pygame).")
        return
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        log("WARN", "No Xbox controller — voice only until you plug in a pad (USB).")
        return
    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    log("XBOX", f"Controller connected: {joystick.get_name()}")


def _xbox_start_vision_pick(color, shape):
    if is_routine_running:
        return
    threading.Thread(target=vision_pick_and_place, args=(color, shape), daemon=True).start()


def _xbox_start_yolo(model, coco_id):
    if is_routine_running or model is None:
        return
    threading.Thread(target=yolo_pick_and_place, args=(model, coco_id), daemon=True).start()


# ─────────────────────────────────────────────────────────────
# 🎮  XBOX MODE 
# ─────────────────────────────────────────────────────────────


def _xbox_lr_trigger_edges(joystick):
    """LT axis 4 / RT axis 5 — rising edges for open (LT) and close (RT)."""
    global _xbox_lt_was_pressed, _xbox_rt_was_pressed
    n = joystick.get_numaxes()
    def down(i):
        return n > i and float(joystick.get_axis(i)) > 0.38
    lp, rp = down(4), down(5)
    le, re = lp and not _xbox_lt_was_pressed, rp and not _xbox_rt_was_pressed
    _xbox_lt_was_pressed, _xbox_rt_was_pressed = lp, rp
    return le, re


# ─────────────────────────────────────────────────────────────
# Emergency Home — interrupts any routine, ascends, then homes
# ─────────────────────────────────────────────────────────────

def emergency_home():
    """
    Interrupt any in-progress routine, release vacuum, ascend to a safe
    intermediate pose (CONVEYOR_JOINTS), then go to HOME_JOINTS.
    Triggered by Xbox Y button (always) or voice 'home' command.
    """
    global is_routine_running, abort_requested

    if not is_routine_running:
        log("ACTION", "No routine running. Releasing vacuum and moving to HOME_JOINTS...")
        with lock:
            try: robot.push_air_vacuum_pump()
            except Exception: pass
        time.sleep(0.2)
        move_joints(HOME_JOINTS)
        return

    abort_requested = True
    log("ROBOT", "⚡ EMERGENCY HOME — interrupting current routine...")
    try:
        # 1. Stop any robot motion in progress
        with lock:
            try: robot.stop_move()
            except Exception: pass
        # 2. Release vacuum so object is not dragged
        with lock:
            try: robot.push_air_vacuum_pump()
            except Exception: pass
        time.sleep(0.2)
        # 3. Ascend to safe intermediate pose to avoid collisions
        log("ACTION", "Emergency: ascending to safe pose (CONVEYOR_JOINTS)...")
        move_joints(CONVEYOR_JOINTS, is_emergency=True)
        time.sleep(0.3)
        # 4. Move to HOME
        log("ACTION", "Emergency: moving to HOME_JOINTS...")
        move_joints(HOME_JOINTS, is_emergency=True)
        log("SUCCESS", "Emergency home complete.")
    except Exception as e:
        log("ERROR", f"Emergency home error: {e}")
    finally:
        is_routine_running = False
        routine_thread = None


# ─────────────────────────────────────────────────────────────
# Medical Zone 2 pick-and-place (fixed joints, no camera)
# ─────────────────────────────────────────────────────────────

def med_zone2_pick_and_place(obj_key):
    """
    Fixed-path trajectory (no camera):
      path1 → path2 → pick → suck vacuum → path2 → path1 → place → ascend → home

    poses index map:
      [0] Pick   — object location (Locker)
      [1] Place  — destination (Conveyor)
      [2] Path1  — safe transit; also reused as post-place ascend
      [3] Path2  — approach waypoint near pick zone
    """
    global status, is_routine_running, abort_requested, routine_thread
    is_routine_running = True
    abort_requested = False
    routine_thread = threading.current_thread()
    route = OBJECT_ROUTES.get(obj_key)
    if route is None:
        log("WARN", f"No route defined for Med Zone 2 object: '{obj_key}'")
        is_routine_running = False
        return
    poses = route["poses"]
    pick_j, place_j, path1_j, path2_j = poses[0], poses[1], poses[2], poses[3]
    log("ROBOT", f"Medical Zone 2 — starting route for '{obj_key}'")
    try:
        with lock:
            try: robot.clear_collision_detected()
            except: pass

        # ── Step 1: Path1 (Safe Transit) ────────────────────────────────
        log("ACTION", f"[{obj_key}] Step 1/8 — Path1 (Safe Transit)")
        move_joints(path1_j)
        time.sleep(0.3)

        # ── Step 2: Path2 (Approach toward pick zone) ────────────────────
        log("ACTION", f"[{obj_key}] Step 2/8 — Path2 (Approach)")
        move_joints(path2_j)
        time.sleep(0.3)

        # ── Step 3: Move to Pick position ───────────────────────────────
        log("ACTION", f"[{obj_key}] Step 3/8 — Moving to Pick position")
        move_joints(pick_j)
        time.sleep(0.3)

        # ── Step 3b: Activate vacuum suck (arm is now at object) ─────────
        log("ACTION", f"[{obj_key}] Step 3b/8 — Vacuum SUCK ON")
        with lock:
            robot.push_air_vacuum_pump()   # purge any residual pressure
            time.sleep(0.15)
            robot.pull_air_vacuum_pump()   # suck ON
        time.sleep(0.4)
        log("SUCCESS", f"[{obj_key}] Pick complete.")

        # ── Step 4: Retrace Path2 (back through approach) ────────────────
        log("ACTION", f"[{obj_key}] Step 4/8 — Retrace Path2")
        move_joints(path2_j)
        time.sleep(0.3)

        # ── Step 5: Retrace Path1 (back to safe transit) ────────────────
        log("ACTION", f"[{obj_key}] Step 5/8 — Retrace Path1 (Safe Transit)")
        move_joints(path1_j)
        time.sleep(0.3)

        # ── Step 6: Place ────────────────────────────────────────────────
        log("ACTION", f"[{obj_key}] Step 6/8 — Place")
        move_joints(place_j)
        time.sleep(0.4)
        with lock:
            robot.push_air_vacuum_pump()   # release object
        time.sleep(0.25)
        log("SUCCESS", f"[{obj_key}] Released.")

        # ── Step 7: Ascend (back to Path1 / Safe Transit) ───────────────
        # Lifts arm clear of capsule/bottle before homing.
        log("ACTION", f"[{obj_key}] Step 7/8 — Ascend (safe transit)")
        move_joints(path1_j)
        time.sleep(0.3)

        # ── Step 8: Home ─────────────────────────────────────────────────
        log("ACTION", f"[{obj_key}] Step 8/8 — Returning Home")
        move_joints(HOME_JOINTS)
        status = "done"
        log("SUCCESS", f"Med Zone 2 complete — '{obj_key}' placed and arm homed.")
    except Exception as e:
        status = "error"
        log("ERROR", str(e))
        with lock:
            try: robot.clear_collision_detected()
            except: pass
    finally:
        if threading.current_thread() == routine_thread:
            is_routine_running = False
            routine_thread = None


def _xbox_start_med_zone2(obj_key):
    if is_routine_running:
        return
    threading.Thread(target=med_zone2_pick_and_place, args=(obj_key,), daemon=True).start()


def poll_xbox_control(mode_key, yolo_model):
    """
    One frame of Xbox logic.
    Mode 1: X=blue circle, A=green circle, B=red circle, Y=home.
    Mode 2: X=bottle, A=scissors, B=scalpel, Y=home.
    """
    global xbox_armed, joystick, voice_session_active, hello_primed, _last_xbox_lb_nod_time
    global _xbox_mode, _last_xbox_rb_pressed, _last_xbox_y_pressed
    if joystick is None or not xbox_armed:
        return

    pygame.event.pump()

    # --- BACK BUTTON: leave Xbox; voice picks only if hello was done once this session ---
    if joystick.get_button(6):  # BACK
        log("ACTION", "Back button pressed. Switching to Voice Control.")
        if robot:
            try:
                robot.clear_collision_detected()
            except Exception:
                pass
        xbox_armed = False
        voice_session_active = hello_primed
        if not hello_primed:
            log("INFO", "Say hello on the mic once (nod) to arm voice picks.")
        pygame.time.wait(500)
        return

    # --- LB: greeting nod (confirm robot while Xbox is on) ---
    if not is_routine_running and joystick.get_button(4):
        t = time.time()
        if t - _last_xbox_lb_nod_time > 1.6:
            _last_xbox_lb_nod_time = t
            log("XBOX", "LB — greeting nod")
            greeting_motion()
            pygame.time.wait(200)

    # --- RB BUTTON: Cycle through 4 modes ---
    rb_pressed = joystick.get_button(5)
    if rb_pressed and not _last_xbox_rb_pressed:
        cur_idx = MODE_CYCLE.index(_xbox_mode)
        _xbox_mode = MODE_CYCLE[(cur_idx + 1) % len(MODE_CYCLE)]
        log("XBOX", f"MODE SWITCH -> {MODE_NAMES[_xbox_mode]}")
        print(f"  🎮  Active Mode: {MODE_NAMES[_xbox_mode]}")
        pygame.time.wait(200)
    _last_xbox_rb_pressed = rb_pressed

    # Smaller step + lower deadzone + shorter frame wait = smoother jogging.
    step = 0.032
    stick_dead = 0.20 # Increased to 0.20 to stop ghost movements/drift

    # --- 1. LETTER BUTTONS (only when no routine is running) ---
    # Y — EMERGENCY HOME: always active, interrupts any running routine
    y_pressed = joystick.get_button(3)
    if y_pressed and not _last_xbox_y_pressed:
        log("XBOX", "Y — Emergency Home")
        threading.Thread(target=emergency_home, daemon=True).start()
        pygame.time.wait(200)
    _last_xbox_y_pressed = y_pressed

    if not is_routine_running:
        # ── CIRCLES MODE ─────────────────────────────────────────
        if _xbox_mode == "circles":
            if joystick.get_button(2):      # X — blue circle
                _xbox_start_vision_pick(ObjectColor.BLUE,  ObjectShape.CIRCLE)
            elif joystick.get_button(0):    # A — green circle
                _xbox_start_vision_pick(ObjectColor.GREEN, ObjectShape.CIRCLE)
            elif joystick.get_button(1):    # B — red circle
                _xbox_start_vision_pick(ObjectColor.RED,   ObjectShape.CIRCLE)
            # R3 (button 9) does nothing in this mode

        # ── SQUARES MODE ─────────────────────────────────────────
        elif _xbox_mode == "squares":
            if joystick.get_button(2):      # X — blue square
                _xbox_start_vision_pick(ObjectColor.BLUE,  ObjectShape.SQUARE)
            elif joystick.get_button(0):    # A — green square
                _xbox_start_vision_pick(ObjectColor.GREEN, ObjectShape.SQUARE)
            elif joystick.get_button(1):    # B — red square
                _xbox_start_vision_pick(ObjectColor.RED,   ObjectShape.SQUARE)
            # R3 (button 9) does nothing in this mode

        # ── MEDICAL ZONE 2 MODE ──────────────────────────────────
        elif _xbox_mode == "med_zone2":
            if joystick.get_button(2):      # X — vitamin
                _xbox_start_med_zone2("vitamin")
            elif joystick.get_button(0):    # A — bottle
                _xbox_start_med_zone2("bottle")
            elif joystick.get_button(1):    # B — drug
                _xbox_start_med_zone2("drug")
            # R3 (button 9) does nothing in this mode

        # ── MEDICAL WORKSPACE MODE (YOLO) ────────────────────────
        elif _xbox_mode == "med_workspace":
            if joystick.get_button(2):      # X — bottle
                _xbox_start_yolo(yolo_model, BOTTLE)
            elif joystick.get_button(0):    # A — scissors
                _xbox_start_yolo(yolo_model, SCISSORS)
            elif joystick.get_button(1):    # B — scalpel
                _xbox_start_yolo(yolo_model, SCALPEL)
            # R3 (button 9) does nothing in this mode

    # --- 2. CLEAR ERRORS (Start Button) ---
    if joystick.get_button(7):  # START
        log("ROBOT", "Clearing collisions.")
        if robot:
            with lock:
                try:
                    robot.clear_collision_detected()
                except Exception:
                    pass
        pygame.time.wait(200)

    # --- 3. VACUUM: RT Pull (Suck), LT Push (Release) ---
    lt_open, rt_close = _xbox_lr_trigger_edges(joystick)
    if not is_routine_running and rt_close and robot:
        with lock:
            robot.pull_air_vacuum_pump()
        log("XBOX", "RT — VACUUM SUCK")
        pygame.time.wait(200)
    elif not is_routine_running and lt_open and robot:
        with lock:
            robot.push_air_vacuum_pump()
        log("XBOX", "LT — VACUUM RELEASE")
        pygame.time.wait(200)

    # --- 4. ANALOG JOGGING (MANUAL) ---
    if not is_routine_running and robot is not None:
        move_needed = False
        with lock:
            current = list(robot.get_joints())
        new = current.copy()

        def stick_scale(v):
            """Slightly softer near center, full speed at edge (smoother feel)."""
            if abs(v) < stick_dead:
                return 0.0
            s = (abs(v) - stick_dead) / (1.0 - stick_dead)
            s = min(1.0, s) ** 1.15
            return (1.0 if v > 0 else -1.0) * s

        ax0 = stick_scale(joystick.get_axis(0))  # Left X — base
        if ax0 != 0.0:
            new[0] += ax0 * step
            move_needed = True
        ax1 = stick_scale(joystick.get_axis(1))  # Left Y — shoulder
        if ax1 != 0.0:
            new[1] -= ax1 * step
            move_needed = True

        ax2 = stick_scale(joystick.get_axis(2))  # Right X — forearm twist
        if ax2 != 0.0:
            new[3] -= ax2 * step
            move_needed = True
        ax3 = stick_scale(joystick.get_axis(3))  # Right Y — elbow
        if ax3 != 0.0:
            new[2] -= ax3 * step
            move_needed = True

        try:
            hat = joystick.get_hat(0)
            if hat[0] != 0:
                new[5] += hat[0] * step
                move_needed = True
            if hat[1] != 0:
                new[4] += hat[1] * step
                move_needed = True
        except (pygame.error, AttributeError):
            pass

        if move_needed:
            for i in range(6):
                new[i] = max(JOINT_LIMITS[i][0], min(JOINT_LIMITS[i][1], new[i]))
            try:
                move_joints(new)
            except Exception:
                pass

    pygame.time.wait(2)


def draw_shapes_overlay(img, filt):
    """
    HSV colour + shape detection overlay on the robot image.
    DEFAULT behaviour: draws CIRCLES only (squares are picked via L3/R3, not the main pipeline).
    filt = None         → show all circles (all 3 colours)
    filt = ("RED","CIRCLE") etc. → show only that colour/shape combo
    filt = ("RED","SQUARE") etc. → show that square (when L3/R3 square mode is active)
    """
    if img is None:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out = img.copy()
    bands = {
        "RED":   [([0, 120, 70], [10, 255, 255]), ([160, 120, 70], [180, 255, 255])],
        "GREEN": [([35, 100, 70], [85, 255, 255])],
        "BLUE":  [([100, 100, 70], [140, 255, 255])],
    }
    colors_bgr = {"RED": (0, 0, 255), "GREEN": (0, 255, 0), "BLUE": (255, 0, 0)}

    # When filt specifies a shape, respect it; otherwise default to CIRCLE only.
    target_shape = filt[1] if (filt and len(filt) == 2) else "CIRCLE"

    for name, ranges in bands.items():
        if filt and filt[0] != name:
            continue
        m = None
        for lo, hi in ranges:
            mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
            m = mask if m is None else cv2.bitwise_or(m, mask)
        m = cv2.dilate(cv2.erode(m, None, 1), None, 2)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            a = cv2.contourArea(cnt)
            if a < 400:
                continue
            peri = cv2.arcLength(cnt, True)
            apx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            circularity = 4 * 3.14159 * a / (peri * peri + 1e-6)
            detected_sh = "SQUARE" if len(apx) == 4 else "CIRCLE" if 0.65 < circularity < 1.35 else ""
            if not detected_sh:
                continue
            # Filter: only draw shapes matching target_shape
            if detected_sh != target_shape:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            c = colors_bgr[name]
            cv2.rectangle(out, (x, y), (x + w, y + h), c, 2)
            cv2.putText(out, f"{name} {detected_sh}", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
    return out


def draw_yolo(img, model, show):
    out = img.copy()
    r = model(out, verbose=False)[0]
    for b in r.boxes:
        cid = int(b.cls[0])
        if cid not in (BOTTLE, SCISSORS, SCALPEL):
            continue
        lab = YOLO_LABELS.get(cid, f"class-{cid}")
        if show == "bottle" and cid != BOTTLE:
            continue
        if show == "scissors" and cid != SCISSORS:
            continue
        if show == "scalpel" and cid != SCALPEL:
            continue
        conf = float(b.conf[0])
        if conf < YOLO_CONF_THRESH.get(cid, YOLO_PICK_CONF):
            continue
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.putText(out, f"{lab} {conf:.2f}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)
    return out


def configure_recognizer(r):
    """Recognizer tuning for clearer phrase boundaries."""
    r.pause_threshold = 0.85
    r.non_speaking_duration = 0.45
    r.dynamic_energy_threshold = True
    r.energy_threshold = max(250, int(r.energy_threshold * 0.85))


def _norm_heard(s):
    s = (s or "").lower().strip()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def match_pick_target(heard):
    """
    Return (label, (ObjectColor, ObjectShape)) or (None, None).
    Matches full phrases first, then loose color+shape in any order (speech errors).
    """
    h = _norm_heard(heard)
    for phrase in sorted(OBJECTS.keys(), key=len, reverse=True):
        if phrase in h:
            return phrase, OBJECTS[phrase]
    color_map = {
        "red": ObjectColor.RED,
        "read": ObjectColor.RED,
        "blue": ObjectColor.BLUE,
        "blew": ObjectColor.BLUE,
        "green": ObjectColor.GREEN,
        "gree": ObjectColor.GREEN,
    }
    shape_map = {
        "circle": ObjectShape.CIRCLE,
        "cycle": ObjectShape.CIRCLE,
        "square": ObjectShape.SQUARE,
    }
    col, sp = None, None
    for w, oc in color_map.items():
        if re.search(rf"\b{re.escape(w)}\b", h) or f" {w} " in f" {h} ":
            col = oc
            break
    for w, osm in shape_map.items():
        if re.search(rf"\b{re.escape(w)}\b", h) or w in h.split():
            sp = osm
            break
    if col and sp:
        lbl = f"{col.name.lower()} {sp.name.lower()}"
        if lbl in OBJECTS:
            return lbl, OBJECTS[lbl]
        return lbl, (col, sp)
    return None, None


def voice_unified():
    """Mic: Switch / wake / voice-disarm Xbox; hello+nod once primes voice for the session."""
    global show_only, running, status, xbox_armed, vision_mode, yolo_model, voice_session_active, hello_primed
    r = sr.Recognizer()
    configure_recognizer(r)

    # Check microphone availability before entering the main loop.
    try:
        with sr.Microphone() as src:
            r.adjust_for_ambient_noise(src, duration=1)
    except OSError as e:
        log("WARN", f"No microphone detected ({e}) — voice control disabled. Use Xbox only.")
        return
    except Exception as e:
        log("WARN", f"Microphone init failed ({e}) — voice control disabled.")
        return

    log(
        "INFO",
        f"Say '{WAKE_WORD}' once (nod) to confirm the robot — voice commands. On Xbox, LB does the nod.",
    )
    while running:
        # Keep microphone logic fully idle while Xbox mode is armed.
        if xbox_armed:
            time.sleep(0.15)
            continue
        try:
            with sr.Microphone() as src:
                if not voice_session_active:
                    audio = r.listen(src, timeout=None, phrase_time_limit=4)
                else:
                    audio = r.listen(src, timeout=120, phrase_time_limit=10)
            heard = r.recognize_google(audio, language="en-US").lower()
        except OSError:
            log("WARN", "Microphone disconnected — voice control paused.")
            time.sleep(2.0)
            continue
        except (sr.WaitTimeoutError, sr.UnknownValueError):
            continue
        except Exception as e:
            if xbox_armed:
                continue
            log("ERROR", f"Voice: {e}")
            continue

        log("VOICE", f"Observed command: '{heard}'")
        hn = _norm_heard(heard)

        # ── SWITCH MODE  ──
        if any(syn in heard for syn in SWITCH_SYNONYMS):
            if joystick is None:
                log("WARN", "No Xbox connected — stay on voice (plug a controller to use Xbox).")
                continue
            log("ACTION", "Switch command received. Changing to XBOX Mode.")
            xbox_armed = True
            voice_session_active = False
            continue

        if any(w in heard for w in STOP_WORDS):
            voice_session_active = False
            show_only = None
            log("VOICE", "Stop command — triggering emergency home.")
            threading.Thread(target=emergency_home, daemon=True).start()
            continue

        # Disarm Xbox by voice (same gating as Back: picks only if hello was done once).
        if xbox_armed and any(s in hn for s in VOICE_SYNONYMS):
            xbox_armed = False
            voice_session_active = hello_primed
            if hello_primed:
                log("ACTION", "Voice priority — Xbox disarmed. Voice picks active.")
            else:
                log("ACTION", "Xbox disarmed — say hello on the mic once (nod) to arm voice picks.")
            continue

        if not voice_session_active:
            if WAKE_WORD in heard:
                if xbox_armed:
                    log(
                        "VOICE",
                        "Wake ignored while Xbox is on — press Back or say voice/mic for voice control.",
                    )
                    continue
                voice_session_active = True
                if not hello_primed:
                    hello_primed = True
                    log("VOICE", "Wake word detected!")
                    greeting_motion()
                    log("VOICE", "Robot confirmed — voice picks armed for this session.")
                else:
                    log("VOICE", "Voice session on (hello — nod was already done this run).")
                move_joints(HOME_JOINTS)
                heard = heard.replace(WAKE_WORD, "").strip()
                if not heard:
                    continue
            else:
                continue

        if not heard:
            continue

        if xbox_armed:
            continue

        if not hello_primed:
            continue

        # --- UNIFIED PICKING ---
        if "home" in hn:
            log("VOICE", "Home command — triggering emergency home.")
            threading.Thread(target=emergency_home, daemon=True).start()
            continue

        # 1. Check for Medical Zone 2 objects FIRST (fixed paths, no camera)
        mz2_key = None
        for alias, canonical in MED_ZONE2_ALIASES.items():
            if alias in hn:
                mz2_key = canonical
                break
        if mz2_key:
            log("ACTION", f"Voice → Medical Zone 2: {mz2_key}")
            threading.Thread(target=med_zone2_pick_and_place, args=(mz2_key,), daemon=True).start()
            continue

        # 2. Check for Kit Objects (circles / squares — camera workspace)
        label, pair = match_pick_target(heard)
        if pair:
            col, shp = pair
            show_only = (col.name, shp.name)
            log("ACTION", f"Voice Pick Kit: {label} — camera workspace")
            threading.Thread(target=vision_pick_and_place, args=(col, shp), daemon=True).start()
            continue

        # 3. Check for Medical Workspace objects (YOLO camera)
        pick_cue = any(w in hn for w in PICK_WORDS) or any(m in hn for m in ["bottle", "scissor", "scalpel", "pen"])
        if pick_cue:
            if "bottle" in hn:
                show_only = "bottle"
                log("ACTION", "Voice → Medical Workspace: bottle (camera)")
                threading.Thread(target=yolo_pick_and_place, args=(yolo_model, BOTTLE), daemon=True).start()
            elif "scissor" in hn:
                show_only = "scissors"
                log("ACTION", "Voice → Medical Workspace: scissors (camera)")
                threading.Thread(target=yolo_pick_and_place, args=(yolo_model, SCISSORS), daemon=True).start()
            elif "scalpel" in hn or "pen" in hn:
                show_only = "scalpel"
                log("ACTION", "Voice → Medical Workspace: scalpel (camera)")
                threading.Thread(target=yolo_pick_and_place, args=(yolo_model, SCALPEL), daemon=True).start()


def main():
    global running, show_only, xbox_armed, vision_mode, yolo_model, voice_session_active, hello_primed, ROBOT_IP

    # ── CONNECTION MENU ────────────────────────────────────────────────────────
    print()
    print("╔══════════════════════════════════════╗")
    print("║     NED2  —  VACUUM MASTER SYSTEM    ║")
    print("╠══════════════════════════════════════╣")
    print("║  Select connection type:             ║")
    print("║    [1]  Hotspot         10.10.10.10  ║")
    print("║    [2]  Direct Ethernet 169.254.200.200 ║")
    print("║    [3]  Simulation      127.0.0.1    ║")
    print("╚══════════════════════════════════════╝")
    conn_map = {
        "1": ("10.10.10.10",       "Hotspot"),
        "2": ("169.254.200.200",   "Direct Ethernet"),
        "3": ("127.0.0.1",         "Simulation"),
    }
    while True:
        conn_choice = input("Connection [1/2/3]: ").strip()
        if conn_choice in conn_map:
            ROBOT_IP, conn_label = conn_map[conn_choice]
            break
        print("  ⚠  Please enter 1, 2, or 3.")

    print(f"  ✅  Using {conn_label} → {ROBOT_IP}")
    print()
    # ── CONTROL MODE ──────────────────────────────────────────────────────────
    print("=== MEDICAL_VACUUM_SYSTEM ===")
    print("[1] Start with voice (mic)   [2] Start with Xbox control")
    ctl = input("Control mode [1/2]: ").strip()
    xbox_armed = ctl == "2"
    voice_session_active = False
    hello_primed = False

    # Load YOLO by default for unified mode
    if YOLO is not None:
        yolo_model = YOLO("yolov8n.pt")
    
    log("INFO", "Unified Vacuum Ready: Kit Shapes, Medical Zone 2 & YOLO Medical active.")
    print("    Mic: say 'Switch' / 'xbox' / 'gamepad' for Xbox; Back = voice.")
    print("    First voice picks: say hello")
    print(f"  🎮  Active Mode: {MODE_NAMES[_xbox_mode]}")

    if not connect_robot():
        return
    resolve_workspaces()
    init_joystick()
    if joystick is None and xbox_armed:
        log("INFO", "No Xbox connected — voice control only (mic). Xbox mode is off.")
        xbox_armed = False

    vt = threading.Thread(target=voice_unified, daemon=True)
    vt.start()
    win = "NED2 camera"

    try:
        while True:
            img = get_camera_frame()
            if img is None:
                img = np.zeros((480, 640, 3), np.uint8)
                cv2.putText(img, "no image", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            # UNIFIED DETECTION (Running both modes at once)
            img = draw_shapes_overlay(img, show_only)
            if yolo_model is not None:
                img = draw_yolo(img, yolo_model, show_only)

            xb = "xbox ON" if xbox_armed else "voice (xbox off)"
            hp = "hello OK" if hello_primed else "say hello"
            bar = f"vision {vision_mode} | pick:{PICK_WORKSPACE} | {xb} | {hp} | {status}"
            cv2.putText(img, bar, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
            cv2.putText(
                img,
                "q / Esc quit",
                (8, 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (200, 255, 200),
                1,
            )
            cv2.imshow(win, img)
            poll_xbox_control(vision_mode, yolo_model)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
    except KeyboardInterrupt:
        pass
    finally:
        running = False
        time.sleep(0.3)
        if robot is not None:
            robot.close_connection()
        cv2.destroyAllWindows()
        if pygame is not None:
            try:
                pygame.quit()
            except Exception:
                pass
        log("INFO", "Application terminated.")


if __name__ == "__main__":
    main()
