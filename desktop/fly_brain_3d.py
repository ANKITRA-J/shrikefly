"""
desktop/fly_brain_3d.py
=======================
Main 3D Ursina Interactive Neuroscience Laboratory for ShrikeFly.
Supports Reference CPU/C++, Hardware Live ESP32-S3, Replay, and Preview modes.

Usage:
    .venv/bin/python desktop/fly_brain_3d.py --mode reference
    .venv/bin/python desktop/fly_brain_3d.py --mode hardware --port auto
    .venv/bin/python desktop/fly_brain_3d.py --mode replay --trace results/behavior/trace.jsonl
"""
from __future__ import annotations

import argparse
import atexit
import sys
from pathlib import Path
from typing import List, Tuple

from panda3d.core import TransparencyAttrib
from ursina import (
    Button,
    Entity,
    Slider,
    Text,
    Ursina,
    Vec3,
    camera,
    color,
    held_keys,
    mouse,
    time as utime,
    window,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from desktop.arena import FlyArena3D
from desktop.backends import (
    ExperimentRecorder,
    HardwareBackend,
    PreviewBackend,
    ReferenceBackend,
    ReplayBackend,
)
from desktop.brain_viewer import HolographicBrain3D
from desktop.serial_link import detect_board_ports, list_candidate_ports
from reference.sensory import ABSENT_ANGLE_CDEG, SensoryInput, wrap_angle_cdeg


def _layout_button_row(specs: List[Tuple[str, float, tuple, object]], y: float, gap: float = 0.011) -> dict:
    """Compute exact centered X positions so buttons never overlap or clip."""
    total_w = sum(w for _, w, _, _ in specs) + gap * max(0, len(specs) - 1)
    x_left = -0.5 * total_w
    buttons = {}
    for key, width, col, cb in specs:
        cx = x_left + 0.5 * width
        buttons[key] = Button(
            text=key,
            scale=(width, 0.042),
            position=(cx, y),
            color=col,
            on_click=cb,
        )
        buttons[key].text_entity.scale *= 0.78
        x_left += width + gap
    return buttons


class ShrikeFlyController(Entity):
    """Scene entity whose .update() Ursina invokes every frame cleanly."""

    def __init__(self, on_step):
        super().__init__()
        self._on_step = on_step

    def update(self) -> None:
        self._on_step()


def build_app(args: argparse.Namespace) -> Ursina:
    app = Ursina(
        title="ShrikeFly — Connectome SNN Neuroscience Laboratory",
        borderless=False,
        size=(1440, 860),
    )
    window.color = color.rgb(10, 14, 22)
    window.fps_counter.enabled = False
    camera.fov = 44
    camera.position = (0.0, 2.9, -16.4)
    camera.rotation_x = 10.5

    sfly_path = Path(args.sfly)
    manifest_path = Path(args.manifest) if args.manifest else None
    brain_json = Path(args.brain_json)

    arena = FlyArena3D(origin=Vec3(-3.7, 0.25, 0.0))
    brain = HolographicBrain3D(brain_json, origin=Vec3(3.8, 0.45, 0.0))

    # Subtle vertical center divider separating Behavioral Arena and Brain Stages
    divider = Entity(
        parent=camera.ui,
        model="quad",
        scale=(0.0022, 0.62),
        position=(0.0, 0.09),
        color=color.rgba(85, 130, 185, 95),
    )
    divider.setTransparency(TransparencyAttrib.MAlpha)

    recorder = ExperimentRecorder(ROOT / "results" / "behavior")

    def create_backend(mode: str):
        if mode == "hardware":
            if args.port and args.port != "auto":
                return HardwareBackend(args.port, sfly_path, manifest_path)
            cands = detect_board_ports(prefer="cdc")
            if not cands:
                ports = list_candidate_ports()
                raise RuntimeError(
                    f"No Shrike-Fi USB port detected (--port). Available serial ports: {[p['device'] for p in ports]}"
                )
            errors = []
            for port in cands:
                try:
                    return HardwareBackend(port, sfly_path, manifest_path)
                except Exception as exc:
                    errors.append(f"{port}: {exc}")
            raise RuntimeError(
                "Could not establish Protocol v1 HELLO handshake on detected ports.\n  "
                + "\n  ".join(errors)
                + "\nTip: Ensure the dual-port firmware is flashed (plug into CH9102 UART port once and run tools/build_firmware.py --port auto without unplugging until finished)."
            )
        if mode == "replay":
            return ReplayBackend(Path(args.trace))
        if mode == "preview":
            return PreviewBackend()
        return ReferenceBackend(sfly_path, manifest_path, use_cpp=True)

    backend = create_backend(args.mode)
    atexit.register(backend.close)
    state = {"backend": backend, "step_once": False, "recording": False}

    # --- Top Status Banner ---
    banner_bg = Entity(parent=camera.ui, model="quad", scale=(1.72, 0.052), position=(0.0, 0.468), color=color.rgba(16, 24, 38, 235))
    banner_bg.setTransparency(TransparencyAttrib.MAlpha)
    mode_text = Text(parent=camera.ui, text="", position=(-0.80, 0.468), origin=(-0.5, 0.0), scale=0.92, color=color.cyan)
    prov_text = Text(
        parent=camera.ui,
        text=f"DATA: {brain.provenance_mode} | COORDS: {brain.coord_provenance}",
        position=(0.79, 0.468),
        origin=(0.5, 0.0),
        scale=0.80,
        color=color.light_gray,
    )
    fault_text = Text(parent=camera.ui, text="", position=(0.0, 0.422), origin=(0.0, 0.0), scale=0.95, color=color.red)

    # --- Telemetry HUD Strip + Legend Strip ---
    hud_bg = Entity(parent=camera.ui, model="quad", scale=(1.72, 0.255), position=(0.0, -0.375), color=color.rgba(14, 20, 32, 235))
    hud_bg.setTransparency(TransparencyAttrib.MAlpha)

    Text(parent=camera.ui, text="STAGE A — 3D BEHAVIOUR ARENA", position=(-0.80, -0.220), origin=(-0.5, 0.0), scale=0.80, color=color.rgb(160, 205, 255))
    Text(parent=camera.ui, text="STAGE B — 3D FLYWIRE CONNECTOME (Right-drag / Arrows: Orbit)", position=(0.04, -0.220), origin=(-0.5, 0.0), scale=0.76, color=color.rgb(160, 205, 255))

    metrics_text = Text(parent=camera.ui, text="", position=(-0.80, -0.264), origin=(-0.5, 0.5), scale=0.71, color=color.white)
    legend_text = Text(
        parent=camera.ui,
        text="Cyan=EPG  |  Green=PEN  |  Purple=Delta7  |  Gold=PFL  |  Orange=LPLC2  |  Pink=GF",
        position=(0.04, -0.264),
        origin=(-0.5, 0.5),
        scale=0.69,
        color=color.rgb(185, 205, 230),
    )
    _ = legend_text

    # --- Row 1: Sliders (clean above-bar labels, zero left clipping) + Quick Cue Presets ---
    sun_label = Text(parent=camera.ui, text="Landmark Angle: +0 deg", position=(-0.80, -0.348), origin=(-0.5, 0.0), scale=0.74, color=color.rgb(215, 225, 240))
    sun_slider = Slider(min=-180, max=180, default=0, text="", position=(-0.80, -0.388), scale=0.64, dynamic=True)
    for attr in ("label", "text_entity"):
        if hasattr(sun_slider, attr) and getattr(sun_slider, attr) is not None:
            getattr(sun_slider, attr).enabled = False
    if hasattr(sun_slider, "knob") and hasattr(sun_slider.knob, "text_entity") and sun_slider.knob.text_entity is not None:
        sun_slider.knob.text_entity.enabled = False

    vel_label = Text(parent=camera.ui, text="Angular Vel: +0 deg/s", position=(-0.34, -0.348), origin=(-0.5, 0.0), scale=0.74, color=color.rgb(215, 225, 240))
    vel_slider = Slider(min=-180, max=180, default=0, text="", position=(-0.34, -0.388), scale=0.64, dynamic=True)
    for attr in ("label", "text_entity"):
        if hasattr(vel_slider, attr) and getattr(vel_slider, attr) is not None:
            getattr(vel_slider, attr).enabled = False
    if hasattr(vel_slider, "knob") and hasattr(vel_slider.knob, "text_entity") and vel_slider.knob.text_entity is not None:
        vel_slider.knob.text_entity.enabled = False

    def on_sun_change():
        arena.sun_angle_deg = float(sun_slider.value)
        sun_label.text = f"Landmark Angle: {arena.sun_angle_deg:+.0f} deg"

    def on_vel_change():
        arena.angular_vel_deg_s = float(vel_slider.value)
        vel_label.text = f"Angular Vel: {arena.angular_vel_deg_s:+.0f} deg/s"

    sun_slider.on_value_changed = on_sun_change
    vel_slider.on_value_changed = on_vel_change

    def set_sun_preset(deg: float):
        sun_slider.value = deg
        on_sun_change()

    def toggle_walk():
        arena.walk_enabled = not arena.walk_enabled
        preset_btns["Walk"].text = f"Walk: {'ON' if arena.walk_enabled else 'OFF'}"
        preset_btns["Walk"].color = color.rgb(42, 95, 130) if arena.walk_enabled else color.rgb(45, 58, 78)

    def toggle_auto_loom():
        arena.auto_loom = not arena.auto_loom
        preset_btns["AutoLoom"].text = f"Threat: {'AUTO' if arena.auto_loom else 'MAN'}"
        preset_btns["AutoLoom"].color = color.rgb(135, 55, 42) if arena.auto_loom else color.rgb(45, 58, 78)

    def toggle_orbit():
        brain.auto_orbit = not brain.auto_orbit
        preset_btns["Auto-Orbit"].text = f"Orbit: {'ON' if brain.auto_orbit else 'OFF'}"
        preset_btns["Auto-Orbit"].color = color.rgb(42, 95, 130) if brain.auto_orbit else color.rgb(45, 58, 78)

    preset_btns = {
        "-90 Cue": Button(text="-90 Cue", scale=(0.076, 0.036), position=(0.145, -0.376), color=color.rgb(42, 58, 82), on_click=lambda: set_sun_preset(-90.0)),
        "0 Cue": Button(text="0 Cue", scale=(0.068, 0.036), position=(0.223, -0.376), color=color.rgb(42, 58, 82), on_click=lambda: set_sun_preset(0.0)),
        "+90 Cue": Button(text="+90 Cue", scale=(0.076, 0.036), position=(0.301, -0.376), color=color.rgb(42, 58, 82), on_click=lambda: set_sun_preset(90.0)),
        "0 Vel": Button(text="0 Vel", scale=(0.068, 0.036), position=(0.380, -0.376), color=color.rgb(42, 58, 82), on_click=lambda: [setattr(vel_slider, "value", 0), on_vel_change()]),
        "Walk": Button(text="Walk: ON", scale=(0.095, 0.036), position=(0.470, -0.376), color=color.rgb(42, 95, 130), on_click=toggle_walk),
        "AutoLoom": Button(text="Threat: MAN", scale=(0.115, 0.036), position=(0.583, -0.376), color=color.rgb(45, 58, 78), on_click=toggle_auto_loom),
        "Auto-Orbit": Button(text="Orbit: ON", scale=(0.098, 0.036), position=(0.698, -0.376), color=color.rgb(42, 95, 130), on_click=toggle_orbit),
    }
    for b in preset_btns.values():
        b.text_entity.scale *= 0.76

    # --- Row 2: Strictly non-overlapping button dock ---
    ab_btns = {}

    def toggle_darkness():
        arena.darkness = not arena.darkness
        row_btns["Dark: OFF"].text = f"Dark: {'ON' if arena.darkness else 'OFF'}"
        row_btns["Dark: OFF"].color = color.orange if arena.darkness else color.rgb(45, 58, 78)

    def toggle_pause():
        b = state["backend"]
        new_paused = not b.paused
        if hasattr(b, "set_paused"):
            b.set_paused(new_paused)
        else:
            b.paused = new_paused
        row_btns["Pause"].text = "Resume" if b.paused else "Pause"

    def do_step():
        b = state["backend"]
        if hasattr(b, "set_paused"):
            b.set_paused(True)
        else:
            b.paused = True
        row_btns["Pause"].text = "Resume"
        state["step_once"] = True

    def do_reset():
        state["backend"].reset()
        arena.reset_pose()
        row_btns["Pause"].text = "Pause"
        for btn in ab_btns.values():
            btn.color = color.rgb(48, 60, 76)

    def do_record():
        if not state["recording"]:
            p = recorder.start(args.mode)
            state["recording"] = True
            row_btns["Record"].text = "Stop Log"
            row_btns["Record"].color = color.red
            fault_text.text = f"Logging telemetry -> {p.name}"
            fault_text.color = color.lime
        else:
            p = recorder.stop()
            state["recording"] = False
            row_btns["Record"].text = "Record"
            row_btns["Record"].color = color.rgb(45, 58, 78)
            fault_text.text = f"Saved: {p.name}" if p else ""

    def mk_ablate_cb(gname: str):
        def _fn():
            b = state["backend"]
            b.toggle_ablation(gname)
            is_ab = hasattr(b, "active_ablations") and gname in b.active_ablations
            ab_btns[gname].color = color.red if is_ab else color.rgb(48, 60, 76)
        return _fn

    def do_restore_all():
        state["backend"].restore_all()
        for btn in ab_btns.values():
            btn.color = color.rgb(48, 60, 76)

    button_specs = [
        ("Dark: OFF", 0.106, color.rgb(45, 58, 78), toggle_darkness),
        ("Trigger Loom", 0.145, color.rgb(165, 42, 42), lambda: arena.trigger_looming(0.5, 5.5)),
        ("Pause", 0.088, color.rgb(45, 58, 78), toggle_pause),
        ("Step +1ms", 0.114, color.rgb(45, 58, 78), do_step),
        ("Reset", 0.082, color.rgb(45, 58, 78), do_reset),
        ("Record", 0.092, color.rgb(45, 58, 78), do_record),
        ("Abl EPG", 0.095, color.rgb(48, 60, 76), mk_ablate_cb("EPG")),
        ("Abl PEN", 0.095, color.rgb(48, 60, 76), mk_ablate_cb("PEN")),
        ("Abl Delta7", 0.110, color.rgb(48, 60, 76), mk_ablate_cb("Delta7")),
        ("Abl LPLC2", 0.112, color.rgb(48, 60, 76), mk_ablate_cb("LPLC2")),
        ("Abl GF", 0.088, color.rgb(48, 60, 76), mk_ablate_cb("GF")),
        ("Restore All", 0.118, color.rgb(38, 108, 72), do_restore_all),
    ]
    row_btns = _layout_button_row(button_specs, y=-0.456, gap=0.010)
    for gname in ("EPG", "PEN", "Delta7", "LPLC2", "GF"):
        ab_btns[gname] = row_btns[f"Abl {gname}"]

    def step_frame(fixed_dt: float = None):
        dt = float(utime.dt) if fixed_dt is None else fixed_dt
        dt = max(1e-4, min(dt, 0.05))

        # Manual brain orbit controls via right-drag or arrow keys
        if held_keys.get("right mouse", 0):
            brain.rotate_view(-mouse.velocity.x * 160.0, mouse.velocity.y * 120.0)
        if held_keys.get("left arrow", 0):
            brain.rotate_view(90.0 * dt, 0.0)
        if held_keys.get("right arrow", 0):
            brain.rotate_view(-90.0 * dt, 0.0)
        if held_keys.get("up arrow", 0):
            brain.rotate_view(0.0, 60.0 * dt)
        if held_keys.get("down arrow", 0):
            brain.rotate_view(0.0, -60.0 * dt)

        b = state["backend"]
        single = state["step_once"]
        state["step_once"] = False

        rel_lm_cdeg = (
            ABSENT_ANGLE_CDEG
            if arena.darkness
            else wrap_angle_cdeg(int(round((arena.sun_angle_deg - arena.fly_yaw_deg) * 100.0)))
        )
        vel_cdeg_s = int(round(arena.angular_vel_deg_s * 100.0))
        sensory = SensoryInput(
            landmark_cdeg=rel_lm_cdeg,
            angular_vel_cdeg_s=vel_cdeg_s,
            loom_u16=arena.current_loom_u16,
        )

        snap = b.step(sensory, n_substeps=max(1, min(33, int(round(dt * 1000.0)))), single_step=single)

        if state["recording"]:
            recorder.log(sensory, snap)

        if snap.stale_or_fault:
            fault_text.text = f"FAULT / FROZEN: {snap.fault_message}"
            fault_text.color = color.red
            mode_text.text = f"{snap.mode_label} [FROZEN]"
            mode_text.color = color.red
            return

        if not state["recording"]:
            fault_text.text = ""

        if snap.escape_delta > 0:
            arena.trigger_gf_jump()

        arena.step_physics(dt, snap.heading_cdeg, snap.heading_conf, snap.motor_left, snap.motor_right)
        brain.update_activity(snap.cluster_rates, dt, snap.neuron_activity)

        mode_text.text = f"{snap.mode_label}  |  SHA={snap.model_sha256[:10]}  |  N={snap.n_neurons:,}  M={snap.n_edges:,}"
        mode_text.color = color.lime if "LIVE ESP32" in snap.mode_label else color.cyan

        h_str = "ABSENT" if snap.heading_cdeg == ABSENT_ANGLE_CDEG else f"{snap.heading_cdeg / 100.0:+5.1f} deg ({snap.heading_conf:.2f})"
        heap_str = f"  |  Heap={snap.free_heap_bytes // 1024} KiB" if snap.free_heap_bytes > 0 else ""
        metrics_text.text = (
            f"Tick={snap.tick:,} ms  |  EPG={h_str}  |  Yaw={arena.fly_yaw_deg:+5.1f} deg  |  Esc={snap.escape_event_count}\n"
            f"Step={snap.latest_tick_us:.0f} us (p99={snap.p99_tick_us:.0f} us)  |  Miss={snap.missed_deadlines}  |  L/R={snap.motor_left}/{snap.motor_right}{heap_str}  |  FPS={int(1.0 / dt)}"
        )

    ShrikeFlyController(step_frame)
    # Render real initial snapshot immediately so frame 0 never shows "initializing..."
    step_frame(fixed_dt=0.016)
    return app


def main() -> int:
    ap = argparse.ArgumentParser(description="ShrikeFly 3D Neuroscience Laboratory")
    ap.add_argument("--mode", choices=["reference", "hardware", "replay", "preview"], default="reference")
    ap.add_argument("--port", default=None, help="Serial device path for hardware mode (or 'auto')")
    ap.add_argument("--sfly", default="build/model_q8v16.sfly")
    ap.add_argument("--manifest", default="data/processed/manifest.json")
    ap.add_argument("--brain-json", default="build/brain_3d.json")
    ap.add_argument("--trace", default=None, help="JSONL trace file for replay mode")
    args = ap.parse_args()

    app = build_app(args)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
