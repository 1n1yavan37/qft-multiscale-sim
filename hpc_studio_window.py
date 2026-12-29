"""
hpc_studio_window.py
====================
Masterpiece HPC First-Principles QFT Simulation Studio & 10M-Atom Metal GPU Cinema Studio.
"""

import os
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import sys
import csv
import math
import time
import subprocess
from datetime import datetime
import numpy as np
from pyqtgraph.Qt import QtCore, QtWidgets, QtGui

from qft_fundamentals import Constants
from emergence_bridge import EmergentBallWallSystem
from hpc_config import (
    VIDEO_SCALES,
    STORAGE_MODES,
    BAKE_PRESETS,
    BakePreset,
    SimulationArchive,
    estimate_atom_count,
    estimate_render_subset_count,
    estimate_archive_gb,
    check_free_disk_gb,
)
from hpc_atom_solver_3d import AtomBounceEngine3D
from hpc_gpu_metal_3d import MetalAtomBounceEngine3D, probe_metal_gpu
from hpc_quantum_solvers import (
    TELEMETRY_HEADERS,
    SplitOperatorTDSE2DHPC,
    Nucleus108PartonEngine,
)
from hpc_cinema_renderers import (
    CinemaSpriteCache,
    RENDERER_DISPATCH,
    compile_scale_video,
)

_ALIGN = getattr(QtCore.Qt, "AlignmentFlag", QtCore.Qt)
_SIZE_POL = getattr(QtWidgets.QSizePolicy, "Policy", QtWidgets.QSizePolicy)


class HPCBakeAndRenderWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, str)
    stageChanged = QtCore.pyqtSignal(str)
    previewReady = QtCore.pyqtSignal(QtGui.QImage)
    videoCompiled = QtCore.pyqtSignal(str, str)
    finishedAll = QtCore.pyqtSignal(dict)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self._cancel = False

    def request_cancel(self):
        self._cancel = True

    def run(self):
        try:
            self._execute()
        except Exception as exc:
            import traceback
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")

    def _execute(self):
        t_start = time.perf_counter()
        cfg = self.cfg
        preset: BakePreset = cfg["preset"]
        selected_scales: list = cfg["selected_scales"]
        storage_mode: str = cfg["storage_mode"]
        use_metal_engine: bool = bool(cfg["use_metal_engine"])
        fps = int(cfg["fps"])
        duration_s = float(cfg["duration_s"])
        v_drop = float(cfg["v_drop_m_s"])
        g_lab = float(cfg["g_lab_down"])
        ball_rgb = cfg["ball_rgb"]
        out_root = cfg["out_root"]

        n_frames = max(15, int(round(fps * duration_s)))
        if storage_mode == "lean":
            sub_snaps = 1
            n_hf_snaps = 0
            save_complex = False
        elif storage_mode == "research":
            sub_snaps = 1
            n_hf_snaps = n_frames
            save_complex = False
        else:
            sub_snaps = int(preset.archive_sub_snapshots)
            n_hf_snaps = n_frames * sub_snaps
            save_complex = bool(preset.archive_full_tdse)

        stamp = datetime.now().strftime(f"hpc_{preset.key}_{storage_mode}_%Y%m%d_%H%M%S")
        run_dir = os.path.join(out_root, stamp)
        os.makedirs(run_dir, exist_ok=True)

        self.stageChanged.emit("Stage 1/3 — Deriving QFT Constants, Building 3D Crystal & Compiling Kernels")
        self.progress.emit(2, "Deriving nucleon/atomic constants from QCD + QED + Electroweak...")

        bridge = EmergentBallWallSystem(ball_radius_m=0.025)
        run_metal_cls = use_metal_engine or (preset.key in ("gpu_200k", "gpu_1m", "gpu_10m"))

        if run_metal_cls:
            max_full = 120000 if storage_mode == "full_dump" else 25000
            atom_eng = MetalAtomBounceEngine3D(
                bridge,
                ball_radius_ang=preset.ball_radius_ang,
                floor_half_xz_ang=preset.floor_half_xz_ang,
                floor_layers_y=preset.floor_layers_y,
                drop_gap_ang=preset.drop_gap_ang,
                prefer_gpu=use_metal_engine,
                max_full_render_atoms=max_full,
            )
            backend_name = atom_eng.backend_name
            render_indices = atom_eng.render_indices
            render_species = atom_eng.render_species
            m_ball_tot = atom_eng.m_ball_tot_kg
        else:
            atom_eng = AtomBounceEngine3D(
                bridge,
                ball_radius_ang=preset.ball_radius_ang,
                floor_half_xz_ang=preset.floor_half_xz_ang,
                floor_layers_y=preset.floor_layers_y,
            )
            backend_name = "Classic Exact Multi-Core CPU (Numba)"
            render_indices = np.arange(atom_eng.n_atoms, dtype=np.int32)
            render_species = atom_eng.species.astype(np.int8)
            m_ball_tot = float(np.sum(atom_eng.mass[:atom_eng.n_ball]))

        tdse_eng = SplitOperatorTDSE2DHPC(grid_n=preset.tdse_grid, half_box_bohr=8.5)
        nuc_eng = Nucleus108PartonEngine()

        self.progress.emit(
            5,
            f"Relaxing {atom_eng.n_atoms:,} 3D atoms ({atom_eng.n_ball:,} ²⁷Al + {atom_eng.n_floor:,} ²⁸Si) "
            f"on {backend_name}..."
        )
        t_launch = 4.0 if preset.key in ("gpu_200k", "gpu_1m", "gpu_10m") else 45.0
        atom_eng.relax_and_launch(v_down_m_s=v_drop, temp_init_K=t_launch, g_lab_down=g_lab)

        if self._cancel:
            self.failed.emit("Bake canceled during crystal initialization.")
            return

        meta = {
            "preset_key": preset.key,
            "preset_label": preset.label,
            "storage_mode": storage_mode,
            "backend_name": backend_name,
            "created_at": datetime.now().isoformat(),
            "ball_radius_ang": preset.ball_radius_ang,
            "floor_half_xz_ang": preset.floor_half_xz_ang,
            "floor_layers_y": preset.floor_layers_y,
            "drop_gap_ang": preset.drop_gap_ang,
            "n_atoms": int(atom_eng.n_atoms),
            "n_ball": int(atom_eng.n_ball),
            "n_floor": int(atom_eng.n_floor),
            "n_render_atoms": int(len(render_indices)),
            "n_partons": int(nuc_eng.n_partons),
            "tdse_grid": int(preset.tdse_grid),
            "fps": fps,
            "duration_s": duration_s,
            "n_frames": n_frames,
            "video_w": int(preset.video_w),
            "video_h": int(preset.video_h),
            "sim_total_ps": float(preset.sim_total_ps),
            "dt_atom_fs": float(preset.dt_atom_fs),
            "n_hf_snaps": n_hf_snaps,
            "archive_sub_snapshots": sub_snaps,
            "archive_full_tdse": save_complex,
            "v_drop_m_s": v_drop,
            "g_lab_down": g_lab,
            "ball_rgb": list(ball_rgb),
        }
        archive = SimulationArchive(run_dir, mode="w")
        archive.create(meta)
        archive.save_static_arrays(
            atom_eng.species.astype(np.int8),
            atom_eng.pinned.astype(np.int8),
            nuc_eng.nuc_id.astype(np.int8),
            nuc_eng.nuc_is_proton.astype(np.int8),
            render_indices=render_indices,
            render_species=render_species,
        )

        self.stageChanged.emit(
            f"Stage 2/3 — Simulating {atom_eng.n_atoms:,} 3D Atoms ({backend_name}) + {preset.tdse_grid}² TDSE + 108 Partons"
        )

        dt_atom_s = preset.dt_atom_fs * 1.0e-15
        total_snaps_loop = n_frames * sub_snaps
        total_atom_steps = max(total_snaps_loop, int(round((preset.sim_total_ps * 1000.0) / preset.dt_atom_fs)))
        steps_per_snap = max(1, int(round(total_atom_steps / total_snaps_loop)))
        q_steps_per_snap = max(1, int(round(preset.quark_substeps_frame / sub_snaps)))
        tdse_steps_per_snap = max(1, int(round(preset.tdse_steps_per_frame / sub_snaps)))

        inv_ev = 1.0 / Constants.EV
        preview_sprites = CinemaSpriteCache(ball_rgb=ball_rgb)
        preview_scale_key = (
            "scale_master_composite"
            if "scale_master_composite" in selected_scales
            else selected_scales[0]
        )
        preview_fn = RENDERER_DISPATCH[preview_scale_key]

        t_bake0 = time.perf_counter()
        sim_time_ps = 0.0
        snap_cursor = 0
        tdse_out = None
        mean_as = u_q_qcd = u_q_qed = u_q_ew = 0.0
        u_qed_J = u_qcd_J = u_grav_J = floor_fy_N = 0.0
        min_gap_m = preset.drop_gap_ang * 1.0e-10

        for f_i in range(n_frames):
            if self._cancel:
                archive.flush()
                self.failed.emit("Simulation bake canceled by user.")
                return

            for s_i in range(sub_snaps):
                u_qed_J, u_qcd_J, u_grav_J, floor_fy_N, min_gap_m = atom_eng.step_batch(
                    dt=dt_atom_s,
                    substeps=steps_per_snap,
                    damp=1.0,
                    use_gravity=True,
                    mutual_grav_stride=max(8, steps_per_snap // 2),
                )
                sim_time_ps += steps_per_snap * preset.dt_atom_fs * 1.0e-3

                if run_metal_cls:
                    av = atom_eng.acc4[atom_eng.bottom_atom_idx, 0:3]
                    a_bot = float(math.sqrt(float(av[0]) ** 2 + float(av[1]) ** 2 + float(av[2]) ** 2)) * 1.0e20
                else:
                    a_bot = float(np.linalg.norm(atom_eng.acc[atom_eng.bottom_atom_idx]))

                mean_as, u_q_qcd, u_q_qed, u_q_ew = nuc_eng.step(
                    substeps=q_steps_per_snap,
                    bottom_atom_accel_m_s2=a_bot,
                )

                min_gap_A = min_gap_m * 1.0e10
                if save_complex:
                    tdse_out = tdse_eng.step(min_gap_A, n_steps=tdse_steps_per_snap, dt_au=0.042)
                elif s_i == sub_snaps - 1:
                    tdse_out = tdse_eng.step(min_gap_A, n_steps=preset.tdse_steps_per_frame, dt_au=0.042)

                if n_hf_snaps > 0:
                    if run_metal_cls:
                        atom_eng.write_hf_snapshot_si(archive.hf_atoms_state[snap_cursor])
                    else:
                        archive.hf_atoms_state[snap_cursor, :, 0:3] = atom_eng.pos
                        archive.hf_atoms_state[snap_cursor, :, 3:6] = atom_eng.vel
                        archive.hf_atoms_state[snap_cursor, :, 6] = atom_eng.stress_N
                    archive.hf_quarks_state[snap_cursor, :, 0:2] = nuc_eng.pos_fm
                    archive.hf_quarks_state[snap_cursor, :, 2:4] = nuc_eng.vel
                    if archive.hf_tdse_complex is not None and tdse_out is not None:
                        archive.hf_tdse_complex[snap_cursor, 0] = tdse_out["psi_x_c64"]
                        archive.hf_tdse_complex[snap_cursor, 1] = tdse_out["psi_p_c64"]
                    snap_cursor += 1

            macro = atom_eng.measure_macro_state()
            com_y_m = atom_eng.get_com_y_m() if run_metal_cls else float(np.mean(atom_eng.pos[:atom_eng.n_ball, 1]))
            u_grav_lab_eV = (m_ball_tot * g_lab * com_y_m) * inv_ev
            u_qed_eV = u_qed_J * inv_ev
            u_qcd_eV = u_qcd_J * inv_ev
            u_grav_mut_eV = u_grav_J * inv_ev
            e_tot_eV = macro["ke_eV"] + u_qed_eV + u_qcd_eV + u_grav_mut_eV + u_grav_lab_eV

            if run_metal_cls:
                r_pos, r_stress = atom_eng.get_render_frame_arrays()
                archive.frame_atoms_pos[f_i] = r_pos
                archive.frame_atoms_stress[f_i] = r_stress
            else:
                archive.frame_atoms_pos[f_i] = (atom_eng.pos * 1.0e10).astype(np.float32)
                archive.frame_atoms_stress[f_i] = (atom_eng.stress_N * 1.0e9).astype(np.float32)

            archive.frame_quarks_pos[f_i] = nuc_eng.pos_fm.astype(np.float32)
            archive.frame_quarks_color[f_i] = nuc_eng.color.astype(np.int8)
            archive.frame_tdse_prob_x[f_i] = tdse_out["prob_x"]
            archive.frame_tdse_prob_p[f_i] = tdse_out["prob_p"]
            archive.frame_tdse_jx[f_i] = tdse_out["jx"]
            archive.frame_tdse_jz[f_i] = tdse_out["jz"]

            archive.telemetry[f_i] = np.array([
                sim_time_ps,
                macro["height_gap_A"],
                macro["com_y_A"],
                macro["com_vy_m_s"],
                max(0.0, floor_fy_N * 1.0e9),
                min_gap_m * 1.0e10,
                macro["ke_eV"],
                u_qed_eV,
                u_qcd_eV,
                u_grav_mut_eV,
                u_grav_lab_eV,
                e_tot_eV,
                macro["phonon_temp_K"],
                tdse_out["heis_hbar"],
                tdse_out["dz_A"],
                tdse_out["dpz_keVc"],
                mean_as,
                u_q_qcd,
                u_q_qed,
                u_q_ew,
            ], dtype=np.float64)

            if (f_i + 1) % 15 == 0:
                archive.flush()

            el = time.perf_counter() - t_bake0
            eta_s = (el / (f_i + 1)) * (n_frames - f_i - 1)
            pct = 8 + int(64 * (f_i + 1) / n_frames)
            self.progress.emit(
                pct,
                f"Physics Frame {f_i+1}/{n_frames} | t={sim_time_ps:5.2f} ps | "
                f"Gap={macro['height_gap_A']:5.1f} Å | v_y={macro['com_vy_m_s']:+5.0f} m/s | "
                f"T={macro['phonon_temp_K']:5.1f} K | Bake ETA: {int(eta_s // 60)}m {int(eta_s % 60):02d}s"
            )
            preview_stride = 6 if atom_eng.n_atoms >= 100000 else 3
            if f_i % preview_stride == 0 or f_i == n_frames - 1:
                pimg = preview_fn(960, 540, archive, f_i, preview_sprites)
                self.previewReady.emit(pimg)

        archive.flush()

        csv_path = os.path.join(run_dir, "telemetry_data.csv")
        with open(csv_path, "w", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["frame"] + TELEMETRY_HEADERS)
            for f_i in range(n_frames):
                w.writerow([f_i] + [f"{v:.6g}" for v in archive.telemetry[f_i]])

        scale_titles = {k: title for k, title, _d in VIDEO_SCALES}
        compiled_videos = []
        n_sel = len(selected_scales)

        for s_idx, sc_key in enumerate(selected_scales):
            if self._cancel:
                self.failed.emit("Video compilation canceled (physics archive was saved cleanly).")
                return
            title = scale_titles[sc_key]
            self.stageChanged.emit(f"Stage 3/3 — Compiling Video {s_idx+1}/{n_sel}: {title}")
            mp4_path = os.path.join(run_dir, f"{sc_key}.mp4")

            def _prog(cur_f, tot_f, si=s_idx, ttl=title):
                frac = (si + cur_f / max(tot_f, 1)) / max(n_sel, 1)
                self.progress.emit(72 + int(27 * frac), f"Encoding {ttl} — frame {cur_f}/{tot_f}")

            out_path, _backend = compile_scale_video(
                archive=archive,
                scale_key=sc_key,
                out_mp4_path=mp4_path,
                ball_rgb=ball_rgb,
                progress_cb=_prog,
                preview_cb=self.previewReady.emit,
                cancel_check=lambda: self._cancel,
            )
            if out_path is not None:
                compiled_videos.append((title, out_path))
                self.videoCompiled.emit(title, out_path)

        total_elapsed = time.perf_counter() - t_start
        disk_gb = archive.total_disk_size_gb()
        self.progress.emit(100, f"Complete in {total_elapsed/60.0:.1f} min! Archive + Videos: {disk_gb:.2f} GB")
        self.finishedAll.emit({
            "run_dir": run_dir,
            "videos": compiled_videos,
            "csv_path": csv_path,
            "disk_gb": disk_gb,
            "elapsed_s": total_elapsed,
            "n_atoms": atom_eng.n_atoms,
        })


class ReRenderArchiveWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, str)
    stageChanged = QtCore.pyqtSignal(str)
    previewReady = QtCore.pyqtSignal(QtGui.QImage)
    videoCompiled = QtCore.pyqtSignal(str, str)
    finishedAll = QtCore.pyqtSignal(dict)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, run_dir: str, selected_scales: list, ball_rgb: tuple):
        super().__init__()
        self.run_dir = run_dir
        self.selected_scales = selected_scales
        self.ball_rgb = ball_rgb
        self._cancel = False

    def request_cancel(self):
        self._cancel = True

    def run(self):
        try:
            t0 = time.perf_counter()
            archive = SimulationArchive(self.run_dir, mode="r")
            scale_titles = {k: title for k, title, _d in VIDEO_SCALES}
            compiled = []
            n_sel = len(self.selected_scales)

            for s_idx, sc_key in enumerate(self.selected_scales):
                if self._cancel:
                    self.failed.emit("Re-render canceled.")
                    return
                title = scale_titles[sc_key]
                self.stageChanged.emit(f"Re-Rendering {s_idx+1}/{n_sel} from Archive: {title}")
                mp4_path = os.path.join(self.run_dir, f"{sc_key}.mp4")

                def _prog(cur_f, tot_f, si=s_idx, ttl=title):
                    frac = (si + cur_f / max(tot_f, 1)) / max(n_sel, 1)
                    self.progress.emit(int(99 * frac), f"Rendering {ttl} — frame {cur_f}/{tot_f}")

                out_path, _backend = compile_scale_video(
                    archive=archive,
                    scale_key=sc_key,
                    out_mp4_path=mp4_path,
                    ball_rgb=self.ball_rgb,
                    progress_cb=_prog,
                    preview_cb=self.previewReady.emit,
                    cancel_check=lambda: self._cancel,
                )
                if out_path is not None:
                    compiled.append((title, out_path))
                    self.videoCompiled.emit(title, out_path)

            el = time.perf_counter() - t0
            self.progress.emit(100, f"Re-rendered {len(compiled)} video(s) from archive in {el:.1f}s!")
            self.finishedAll.emit({
                "run_dir": self.run_dir,
                "videos": compiled,
                "disk_gb": archive.total_disk_size_gb(),
                "elapsed_s": el,
                "n_atoms": int(archive.meta["n_atoms"]),
            })
        except Exception as exc:
            import traceback
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")


class HPCStudioWindow(QtWidgets.QDialog):
    def __init__(self, parent=None, ball_rgb=(56, 152, 255)):
        super().__init__(parent)
        self.setWindowTitle("HPC First-Principles QFT Bounce Baker & 10M-Atom Metal GPU Cinema Studio")
        self.resize(1260, 810)
        self.ball_rgb = ball_rgb
        self.worker = None
        self.last_run_dir = None
        self.gpu_ok, self.gpu_desc = probe_metal_gpu()
        self.out_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hpc_runs")
        os.makedirs(self.out_root, exist_ok=True)

        self._apply_style()
        self._build_ui()
        self._on_preset_changed()

    def _apply_style(self):
        self.setStyleSheet("""
            QDialog { background-color: #0b0f16; color: #e6edf3; }
            QWidget { font-family: -apple-system, 'Helvetica Neue', sans-serif; color: #e6edf3; font-size: 12px; }
            QGroupBox {
                background-color: #141a24; border: 1px solid #2b3545;
                border-radius: 8px; margin-top: 7px; padding: 8px; font-weight: 700;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; color: #58a6ff; }
            QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {
                background-color: #070b11; border: 1px solid #303d52; color: #ffd700;
                padding: 4px 7px; border-radius: 5px; font-weight: 700;
            }
            QLineEdit { color: #79c0ff; font-weight: 600; }
            QListWidget {
                background-color: #070b11; border: 1px solid #303d52; border-radius: 6px; padding: 4px;
            }
            QListWidget::item { padding: 5px; border-radius: 4px; }
            QListWidget::item:selected { background-color: #1f6feb; color: #ffffff; }
            QPushButton {
                background-color: #212836; border: 1px solid #384459; color: #e6edf3;
                padding: 6px 10px; border-radius: 6px; font-weight: 700;
            }
            QPushButton:hover { background-color: #2d3748; border-color: #58a6ff; }
            QPushButton#LaunchBtn { background-color: #238636; border-color: #56d364; color: #ffffff; font-size: 13px; }
            QPushButton#LaunchBtn:hover { background-color: #2ea043; }
            QPushButton#ReRenderBtn { background-color: #1f6feb; border-color: #79c0ff; color: #ffffff; }
            QPushButton#ReRenderBtn:hover { background-color: #388bfd; }
            QProgressBar {
                border: 1px solid #303d52; border-radius: 6px; background: #070b11;
                text-align: center; height: 22px; font-weight: 700; color: #ffffff;
            }
            QProgressBar::chunk { background-color: #238636; border-radius: 5px; }
            QCheckBox { spacing: 6px; padding: 1px 0; font-size: 11px; }
        """)

    def _build_ui(self):
        root_lay = QtWidgets.QHBoxLayout(self)
        root_lay.setSpacing(12)

        left_col = QtWidgets.QVBoxLayout()
        left_col.setSpacing(5)
        left_w = QtWidgets.QWidget()
        left_w.setLayout(left_col)
        left_w.setFixedWidth(520)

        box_cfg = QtWidgets.QGroupBox(f"1. Compute Engine, Storage & Output ({os.cpu_count() or 8} CPU Threads)")
        g = QtWidgets.QGridLayout(box_cfg)
        g.setSpacing(5)

        g.addWidget(QtWidgets.QLabel("Compute Backend:"), 0, 0)
        self.combo_backend = QtWidgets.QComboBox()
        if self.gpu_ok:
            self.combo_backend.addItem(f"⚡ {self.gpu_desc} (Recommended)", "gpu")
        else:
            self.combo_backend.addItem("⚡ Tabulated Fast Engine (Metal Not Installed)", "gpu")
        self.combo_backend.addItem("🖥 Classic Multi-Core CPU (Exact Numba)", "cpu")
        self.combo_backend.currentIndexChanged.connect(self._update_estimates)
        g.addWidget(self.combo_backend, 0, 1, 1, 3)

        g.addWidget(QtWidgets.QLabel("Compute Preset:"), 1, 0)
        self.combo_preset = QtWidgets.QComboBox()
        for k, pr in BAKE_PRESETS.items():
            self.combo_preset.addItem(pr.label, k)
        self.combo_preset.setCurrentIndex(6 if self.gpu_ok else 3)
        self.combo_preset.currentIndexChanged.connect(self._on_preset_changed)
        g.addWidget(self.combo_preset, 1, 1, 1, 3)

        g.addWidget(QtWidgets.QLabel("Storage Profile:"), 2, 0)
        self.combo_storage = QtWidgets.QComboBox()
        for skey, slabel, sdesc in STORAGE_MODES:
            self.combo_storage.addItem(slabel, skey)
            self.combo_storage.setItemData(
                self.combo_storage.count() - 1, sdesc, getattr(QtCore.Qt, "ItemDataRole", QtCore.Qt).ToolTipRole
            )
        self.combo_storage.currentIndexChanged.connect(self._update_estimates)
        g.addWidget(self.combo_storage, 2, 1, 1, 3)

        g.addWidget(QtWidgets.QLabel("Output Folder:"), 3, 0)
        out_row = QtWidgets.QHBoxLayout()
        self.edit_out_dir = QtWidgets.QLineEdit(self.out_root)
        self.edit_out_dir.setReadOnly(True)
        self.btn_browse_out = QtWidgets.QPushButton("📁 Browse...")
        self.btn_browse_out.setToolTip("Choose any folder or external SSD to store the archive & compiled MP4 videos")
        self.btn_browse_out.clicked.connect(self._browse_output_folder)
        out_row.addWidget(self.edit_out_dir, stretch=1)
        out_row.addWidget(self.btn_browse_out)
        g.addLayout(out_row, 3, 1, 1, 3)

        g.addWidget(QtWidgets.QLabel("Video FPS:"), 4, 0)
        self.spin_fps = QtWidgets.QSpinBox()
        self.spin_fps.setRange(15, 60)
        self.spin_fps.valueChanged.connect(self._update_estimates)
        g.addWidget(self.spin_fps, 4, 1)

        g.addWidget(QtWidgets.QLabel("Duration (s):"), 4, 2)
        self.spin_dur = QtWidgets.QDoubleSpinBox()
        self.spin_dur.setRange(5.0, 20.0)
        self.spin_dur.setSingleStep(1.0)
        self.spin_dur.valueChanged.connect(self._update_estimates)
        g.addWidget(self.spin_dur, 4, 3)

        g.addWidget(QtWidgets.QLabel("Initial Drop v (m/s):"), 5, 0)
        self.spin_vdrop = QtWidgets.QDoubleSpinBox()
        self.spin_vdrop.setRange(20.0, 1200.0)
        self.spin_vdrop.setSingleStep(10.0)
        g.addWidget(self.spin_vdrop, 5, 1)

        g.addWidget(QtWidgets.QLabel("Lab Gravity:"), 5, 2)
        self.combo_g = QtWidgets.QComboBox()
        self.combo_g.addItem("10M Ball Elastic (0.135×10¹²)", 1.35e11)
        self.combo_g.addItem("1M Zero-Slip Elastic (0.45×10¹²)", 4.5e11)
        self.combo_g.addItem("200K Zero-Slip Elastic (0.90×10¹²)", 9.0e11)
        self.combo_g.addItem("Gentle Hop (5.0×10¹²)", 5.0e12)
        self.combo_g.addItem("Standard Bounce (3.6×10¹³)", 3.6e13)
        self.combo_g.addItem("Double Bounce (5.2×10¹³)", 5.2e13)
        g.addWidget(self.combo_g, 5, 3)

        self.est_lbl = QtWidgets.QLabel()
        self.est_lbl.setWordWrap(True)
        self.est_lbl.setMinimumHeight(74)
        self.est_lbl.setSizePolicy(_SIZE_POL.Expanding, _SIZE_POL.MinimumExpanding)
        g.addWidget(self.est_lbl, 6, 0, 1, 4)
        left_col.addWidget(box_cfg)

        box_sc = QtWidgets.QGroupBox("2. Select Physical Scales to Compile into HD .MP4 Videos")
        sc_lay = QtWidgets.QVBoxLayout(box_sc)
        sc_lay.setSpacing(2)

        self.scale_checks = {}
        for key, title, desc in VIDEO_SCALES:
            chk = QtWidgets.QCheckBox(title)
            chk.setToolTip(desc)
            chk.setChecked(key in ("scale4_macro_bounce", "scale_master_composite"))
            sc_lay.addWidget(chk)
            self.scale_checks[key] = chk

        sb_row = QtWidgets.QHBoxLayout()
        b_all = QtWidgets.QPushButton("Select All 6")
        b_all.clicked.connect(lambda: self._set_all_scales(True))
        b_none = QtWidgets.QPushButton("Clear")
        b_none.clicked.connect(lambda: self._set_all_scales(False))
        b_m = QtWidgets.QPushButton("Master Only")
        b_m.clicked.connect(self._select_master_only)
        for b in (b_all, b_none, b_m):
            sb_row.addWidget(b)
        sc_lay.addLayout(sb_row)
        left_col.addWidget(box_sc)

        box_act = QtWidgets.QGroupBox("3. Execute Bake or Re-Render Existing Archive")
        act_lay = QtWidgets.QVBoxLayout(box_act)
        act_lay.setSpacing(5)

        self.btn_bake = QtWidgets.QPushButton("🎬 Start Full First-Principles Bake & Compile Videos")
        self.btn_bake.setObjectName("LaunchBtn")
        self.btn_bake.clicked.connect(self.start_full_bake)
        act_lay.addWidget(self.btn_bake)

        row_sub = QtWidgets.QHBoxLayout()
        self.btn_rerender = QtWidgets.QPushButton("📂 Load Archive & Render Scales")
        self.btn_rerender.setObjectName("ReRenderBtn")
        self.btn_rerender.clicked.connect(self.start_rerender_existing)

        self.btn_stop = QtWidgets.QPushButton("⏹ Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.cancel_worker)

        row_sub.addWidget(self.btn_rerender, stretch=2)
        row_sub.addWidget(self.btn_stop, stretch=1)
        act_lay.addLayout(row_sub)
        left_col.addWidget(box_act)

        left_col.addStretch(1)
        root_lay.addWidget(left_w)

        right_col = QtWidgets.QVBoxLayout()

        self.stage_lbl = QtWidgets.QLabel(
            f"Ready — {self.gpu_desc} | Choose Tier, Storage Profile & Output Folder, then click Start."
        )
        self.stage_lbl.setStyleSheet("color: #ffd700; font-size: 13px; font-weight: 700;")
        right_col.addWidget(self.stage_lbl)

        self.preview_lbl = QtWidgets.QLabel(
            "Live 3D Bounce / Quantum Wave / Quark Preview Appears Here While Baking\n\n"
            "• Supports up to 10,000,000+ Explicit 3D Atoms on Apple Metal GPU\n"
            "• Choose Lean Cinema, Research Archive, or Full High-Cadence Dump\n"
            "• Save directly to any folder or external SSD via 📁 Browse..."
        )
        self.preview_lbl.setMinimumSize(640, 380)
        self.preview_lbl.setAlignment(_ALIGN.AlignCenter)
        self.preview_lbl.setStyleSheet(
            "background-color: #05080f; border: 1px solid #2b3545; border-radius: 8px; color: #8b949e;"
        )
        right_col.addWidget(self.preview_lbl, stretch=5)

        self.pbar = QtWidgets.QProgressBar()
        self.pbar.setValue(0)
        right_col.addWidget(self.pbar)

        self.status_lbl = QtWidgets.QLabel("Output folder: " + self.out_root)
        self.status_lbl.setStyleSheet("color: #79c0ff; font-weight: 600;")
        right_col.addWidget(self.status_lbl)

        box_out = QtWidgets.QGroupBox("Compiled Videos (Double-Click Any Video to Play)")
        out_lay = QtWidgets.QVBoxLayout(box_out)
        self.video_list = QtWidgets.QListWidget()
        self.video_list.itemDoubleClicked.connect(self._play_list_item)
        out_lay.addWidget(self.video_list)

        out_btns = QtWidgets.QHBoxLayout()
        self.btn_play_sel = QtWidgets.QPushButton("▶ Play Selected Video")
        self.btn_play_sel.setEnabled(False)
        self.btn_play_sel.clicked.connect(self._play_selected)
        self.btn_open_dir = QtWidgets.QPushButton("📂 Open Run Data Folder")
        self.btn_open_dir.setEnabled(False)
        self.btn_open_dir.clicked.connect(self._open_run_dir)
        out_btns.addWidget(self.btn_play_sel)
        out_btns.addWidget(self.btn_open_dir)
        out_lay.addLayout(out_btns)
        right_col.addWidget(box_out, stretch=2)

        root_lay.addLayout(right_col, stretch=1)

    def _browse_output_folder(self):
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Output Folder (Internal Drive or External SSD)", self.out_root
        )
        if chosen:
            self.out_root = chosen
            self.edit_out_dir.setText(chosen)
            self.status_lbl.setText("Output folder: " + chosen)
            self._update_estimates()

    def _current_preset_copy(self) -> BakePreset:
        base = BAKE_PRESETS[self.combo_preset.currentData()]
        return BakePreset(
            key=base.key,
            label=base.label,
            ball_radius_ang=base.ball_radius_ang,
            floor_half_xz_ang=base.floor_half_xz_ang,
            floor_layers_y=base.floor_layers_y,
            fps=self.spin_fps.value(),
            duration_s=self.spin_dur.value(),
            video_w=base.video_w,
            video_h=base.video_h,
            sim_total_ps=base.sim_total_ps,
            dt_atom_fs=base.dt_atom_fs,
            tdse_grid=base.tdse_grid,
            tdse_steps_per_frame=base.tdse_steps_per_frame,
            quark_substeps_frame=base.quark_substeps_frame,
            archive_sub_snapshots=base.archive_sub_snapshots,
            archive_full_tdse=base.archive_full_tdse,
            est_time_m4=base.est_time_m4,
            drop_gap_ang=base.drop_gap_ang,
            default_v_drop=base.default_v_drop,
            default_g_lab=base.default_g_lab,
            recommend_gpu=base.recommend_gpu,
        )

    def _on_preset_changed(self):
        pr = BAKE_PRESETS[self.combo_preset.currentData()]
        self.spin_fps.blockSignals(True)
        self.spin_dur.blockSignals(True)
        self.spin_fps.setValue(pr.fps)
        self.spin_dur.setValue(pr.duration_s)
        self.spin_vdrop.setValue(pr.default_v_drop)
        self.spin_fps.blockSignals(False)
        self.spin_dur.blockSignals(False)

        for i in range(self.combo_g.count()):
            if abs(float(self.combo_g.itemData(i)) - pr.default_g_lab) <= 0.05 * pr.default_g_lab:
                self.combo_g.setCurrentIndex(i)
                break

        if pr.recommend_gpu and self.combo_backend.currentData() != "gpu":
            self.combo_backend.setCurrentIndex(0)

        self._update_estimates()

    def _update_estimates(self):
        pr = self._current_preset_copy()
        smode = self.combo_storage.currentData()
        n_b, n_f, n_tot = estimate_atom_count(pr)
        n_vis = estimate_render_subset_count(pr, n_b, n_f)
        est_gb = estimate_archive_gb(pr, storage_mode=smode)
        free_gb = check_free_disk_gb(self.out_root)
        n_frames = int(round(pr.fps * pr.duration_s))
        enough = free_gb > est_gb + 2.5
        color = "#50fa7b" if enough else "#ff5555"
        warn = "" if enough else "  ⚠ LOW SPACE"

        self.est_lbl.setText(
            f"Atoms: ~{n_b:,} ²⁷Al + ~{n_f:,} ²⁸Si = ~{n_tot:,} (Visible Shell: ~{n_vis:,})\n"
            f"Video: {pr.video_w}×{pr.video_h} @ {pr.fps} FPS × {pr.duration_s:.0f}s ({n_frames}f) | TDSE: {pr.tdse_grid}²\n"
            f"Est. Storage ({smode}): {est_gb:.2f} GB  |  Free on Target Drive: {free_gb:.1f} GB{warn}"
        )
        self.est_lbl.setStyleSheet(
            f"background-color: #090e16; border: 1.5px solid {color}; border-radius: 6px; "
            f"padding: 6px; color: #c9d1d9; font-size: 11px; font-weight: 600;"
        )

    def _set_all_scales(self, val):
        for chk in self.scale_checks.values():
            chk.setChecked(val)

    def _select_master_only(self):
        for k, chk in self.scale_checks.items():
            chk.setChecked(k == "scale_master_composite")

    def _selected_scales(self):
        return [k for k, chk in self.scale_checks.items() if chk.isChecked()]

    def _set_running_ui(self, running: bool):
        self.btn_bake.setEnabled(not running)
        self.btn_rerender.setEnabled(not running)
        self.btn_browse_out.setEnabled(not running)
        self.btn_stop.setEnabled(running)

    def start_full_bake(self):
        scales = self._selected_scales()
        if not scales:
            QtWidgets.QMessageBox.warning(self, "No Scales Selected", "Check at least one video scale to compile.")
            return

        pr = self._current_preset_copy()
        smode = self.combo_storage.currentData()
        est_gb = estimate_archive_gb(pr, storage_mode=smode)
        free_gb = check_free_disk_gb(self.out_root)

        if free_gb < est_gb + 2.0:
            QtWidgets.QMessageBox.critical(
                self, "Insufficient Disk Space on Target Drive",
                f"Selected preset + storage profile requires ~{est_gb:.2f} GB, "
                f"but '{self.out_root}' only has {free_gb:.2f} GB free.\n\n"
                f"Switch to Lean Cinema mode, choose a smaller tier, or pick an external SSD via 📁 Browse..."
            )
            return

        if est_gb >= 5.0 or pr.key in ("gpu_200k", "gpu_1m", "gpu_10m"):
            resp = QtWidgets.QMessageBox.question(
                self, "Confirm Large HPC Bake",
                f"Preset: {pr.label}\n"
                f"Storage Profile: {self.combo_storage.currentText()}\n"
                f"Output Folder: {self.out_root}\n\n"
                f"• Estimated Archive + Video Size: ~{est_gb:.2f} GB (Free: {free_gb:.1f} GB)\n"
                f"• Videos to Compile: {len(scales)} Full HD .mp4 file(s)\n\n"
                f"Start the bake now?"
            )
            std_yes = getattr(QtWidgets.QMessageBox, "StandardButton", QtWidgets.QMessageBox).Yes
            if resp != std_yes:
                return

        os.makedirs(self.out_root, exist_ok=True)
        self.video_list.clear()
        self.pbar.setValue(0)
        self._set_running_ui(True)

        cfg = {
            "preset": pr,
            "selected_scales": scales,
            "storage_mode": smode,
            "use_metal_engine": (self.combo_backend.currentData() == "gpu"),
            "fps": self.spin_fps.value(),
            "duration_s": self.spin_dur.value(),
            "v_drop_m_s": self.spin_vdrop.value(),
            "g_lab_down": self.combo_g.currentData(),
            "ball_rgb": self.ball_rgb,
            "out_root": self.out_root,
        }
        self.worker = HPCBakeAndRenderWorker(cfg)
        self.worker.progress.connect(self._on_progress)
        self.worker.stageChanged.connect(self.stage_lbl.setText)
        self.worker.previewReady.connect(self._on_preview)
        self.worker.videoCompiled.connect(self._on_video_compiled)
        self.worker.finishedAll.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def start_rerender_existing(self):
        scales = self._selected_scales()
        if not scales:
            QtWidgets.QMessageBox.warning(self, "No Scales Selected", "Check at least one scale to render.")
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Previously Baked HPC Run Folder (containing metadata.json)", self.out_root
        )
        if not folder:
            return
        if not os.path.isfile(os.path.join(folder, "metadata.json")):
            QtWidgets.QMessageBox.warning(
                self, "Invalid Archive Folder",
                "Selected folder does not contain a baked `metadata.json` SimulationArchive."
            )
            return

        self.video_list.clear()
        self.pbar.setValue(0)
        self._set_running_ui(True)

        self.worker = ReRenderArchiveWorker(folder, scales, self.ball_rgb)
        self.worker.progress.connect(self._on_progress)
        self.worker.stageChanged.connect(self.stage_lbl.setText)
        self.worker.previewReady.connect(self._on_preview)
        self.worker.videoCompiled.connect(self._on_video_compiled)
        self.worker.finishedAll.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def cancel_worker(self):
        if self.worker:
            self.worker.request_cancel()

    def _on_progress(self, pct, msg):
        self.pbar.setValue(pct)
        self.status_lbl.setText(msg)

    def _on_preview(self, qimg):
        pm = QtGui.QPixmap.fromImage(qimg)
        keep_ar = getattr(QtCore.Qt, "AspectRatioMode", QtCore.Qt).KeepAspectRatio
        smooth = getattr(QtCore.Qt, "TransformationMode", QtCore.Qt).SmoothTransformation
        self.preview_lbl.setPixmap(pm.scaled(self.preview_lbl.size(), keep_ar, smooth))

    def _on_video_compiled(self, title, path):
        item = QtWidgets.QListWidgetItem(f"🎬  {title}   →   {os.path.basename(path)}")
        item.setData(getattr(QtCore.Qt, "ItemDataRole", QtCore.Qt).UserRole, path)
        self.video_list.addItem(item)
        self.btn_play_sel.setEnabled(True)

    def _on_finished(self, res):
        self.last_run_dir = res["run_dir"]
        self._set_running_ui(False)
        self.btn_open_dir.setEnabled(True)
        self.stage_lbl.setText(
            f"Finished! {res['n_atoms']:,} 3D Atoms | {len(res['videos'])} Video(s) | "
            f"Archive: {res['disk_gb']:.2f} GB | Runtime: {res['elapsed_s']/60.0:.1f} min"
        )

    def _on_failed(self, err):
        self._set_running_ui(False)
        self.stage_lbl.setText("Stopped / Error")
        self.status_lbl.setText(err.splitlines()[0])
        if "canceled" not in err.lower():
            QtWidgets.QMessageBox.critical(self, "HPC Studio Error", err)

    def _open_os_path(self, path):
        if sys.platform == "darwin":
            subprocess.Popen(["open", path])
        elif sys.platform == "win32":
            os.startfile(path)
        else:
            subprocess.Popen(["xdg-open", path])

    def _play_list_item(self, item):
        path = item.data(getattr(QtCore.Qt, "ItemDataRole", QtCore.Qt).UserRole)
        if path and os.path.exists(path):
            self._open_os_path(path)

    def _play_selected(self):
        item = self.video_list.currentItem() or (self.video_list.item(0) if self.video_list.count() else None)
        if item:
            self._play_list_item(item)

    def _open_run_dir(self):
        if self.last_run_dir and os.path.isdir(self.last_run_dir):
            self._open_os_path(self.last_run_dir)

    def closeEvent(self, ev):
        if self.worker and self.worker.isRunning():
            self.worker.request_cancel()
            self.worker.wait(2000)
        super().closeEvent(ev)


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    win = HPCStudioWindow()
    win.show()
    sys.exit(app.exec())