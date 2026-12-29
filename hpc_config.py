"""
hpc_config.py
=============
Configuration presets (Tier A ~1,000 atoms up to Tier G 10,000,000+ atom ball
on Apple Metal GPU), 5 selectable video scale definitions, 3 storage/archive
profiles (Lean Cinema, Research Archive, Full High-Cadence Dump), accurate
disk estimators, and zero-RAM-overflow memory-mapped `SimulationArchive`.
"""

import os
import json
import math
import shutil
from dataclasses import dataclass
import numpy as np


VIDEO_SCALES = [
    (
        "scale4_macro_bounce",
        "Scale 4 — 3D Macro Crystal Ball Hitting Ground & Jumping",
        "Full 3D Phong-shaded crystal sphere dropping from height under gravity, launching a "
        "luminous QED acoustic shockwave upward through the lattice, and bouncing cleanly back up.",
    ),
    (
        "scale3_atomic_interface",
        "Scale 3 — Atomic Ground-Impact Microscope (Ångström Scale)",
        "Zoomed onto the colliding bottom pole: individual ²⁷Al & ²⁸Si atoms, blazing "
        "QED Pauli-exchange repulsion beams, 2-photon Casimir links & symmetric lattice ripples.",
    ),
    (
        "scale2_quantum_tdse",
        "Scale 2 — Quantum Orbital Wave |ψ(x,z,t)|² & Momentum |ψ̃(p)|² (TDSE)",
        "Dual-pane exact Split-Operator FFT Schrödinger wavefunction with quantum "
        "probability current arrows and live Heisenberg Δx·Δp ≥ ħ/2 readout.",
    ),
    (
        "scale1_nucleus",
        "Scale 1 — ²⁷Al Atomic Nucleus (13 Protons + 14 Neutrons, Femtometers)",
        "Impact-zone ²⁷Al nucleus experiencing mechanical recoil: virtual π/ω residual "
        "QCD meson bridges, nuclear QED repulsion, and Fermi motion.",
    ),
    (
        "scale0_quarks_gluons",
        "Scale 0 — Quark–Gluon Interior (81 Valence + 27 Sea Partons, Sub-fm)",
        "Inside the ²⁷Al nucleons: SU(3) R/G/B quarks, 146,000 N Y-junction gluon flux "
        "tubes, running α_s(r), QED photons, and Electroweak W±/Z⁰ flashes.",
    ),
    (
        "scale_master_composite",
        "Master Cut — All 5 Scales Synchronized (Picture-in-Picture Cinema)",
        "Synchronized 1920×1080 multi-panel composite displaying the 3D bouncing ball, "
        "atomic contact, TDSE wave, nucleus, quarks, and live energy conservation together.",
    ),
]


STORAGE_MODES = [
    (
        "lean",
        "Lean Cinema (Surface + Microscope Render Cache + MP4s + CSV)",
        "Smallest footprint (~1.2–2.2 GB even at 10M atoms). Saves visible surface shell & "
        "impact-microscope slice in float32 plus all MP4s & CSV telemetry.",
    ),
    (
        "research",
        "Research Archive (1× float64 All-Atom Snapshot / Frame + MP4s + CSV)",
        "Balanced scientific archive (~20–25 GB at 1M atoms; ~145 GB at 10M atoms). Saves EVERY "
        "atom's full float64 position, velocity & stress once per video frame for post-analysis.",
    ),
    (
        "full_dump",
        "Full High-Cadence Dump (Multi-Substep float64 Trajectories + Complex TDSE)",
        "Massive raw HPC dataset (~170–210 GB at 1M atoms; ~580 GB at 10M atoms). Saves "
        "multi-substep float64 all-atom trajectories (recommended on external SSD).",
    ),
]


@dataclass
class BakePreset:
    key: str
    label: str
    ball_radius_ang: float
    floor_half_xz_ang: float
    floor_layers_y: int
    fps: int
    duration_s: float
    video_w: int
    video_h: int
    sim_total_ps: float
    dt_atom_fs: float
    tdse_grid: int
    tdse_steps_per_frame: int
    quark_substeps_frame: int
    archive_sub_snapshots: int
    archive_full_tdse: bool
    est_time_m4: str
    drop_gap_ang: float = 16.0
    default_v_drop: float = 310.0
    default_g_lab: float = 3.6e13
    recommend_gpu: bool = False


BAKE_PRESETS = {
    "quick": BakePreset(
        key="quick",
        label="Tier A — Quick Test (~20s | ~1,000 3D Atoms)",
        ball_radius_ang=9.6,
        floor_half_xz_ang=14.5,
        floor_layers_y=3,
        fps=20,
        duration_s=10.0,
        video_w=1280,
        video_h=720,
        sim_total_ps=30.0,
        dt_atom_fs=2.0,
        tdse_grid=96,
        tdse_steps_per_frame=10,
        quark_substeps_frame=14,
        archive_sub_snapshots=2,
        archive_full_tdse=False,
        est_time_m4="~15–30 seconds",
        drop_gap_ang=16.0,
        default_v_drop=310.0,
        default_g_lab=3.6e13,
        recommend_gpu=False,
    ),
    "scientific": BakePreset(
        key="scientific",
        label="Tier B — Scientific (~1.5 min | ~2,050 3D Atoms)",
        ball_radius_ang=12.8,
        floor_half_xz_ang=19.0,
        floor_layers_y=4,
        fps=24,
        duration_s=10.0,
        video_w=1920,
        video_h=1080,
        sim_total_ps=31.0,
        dt_atom_fs=1.6,
        tdse_grid=128,
        tdse_steps_per_frame=14,
        quark_substeps_frame=20,
        archive_sub_snapshots=4,
        archive_full_tdse=True,
        est_time_m4="~1–2 minutes",
        drop_gap_ang=16.0,
        default_v_drop=310.0,
        default_g_lab=3.6e13,
        recommend_gpu=False,
    ),
    "heavy": BakePreset(
        key="heavy",
        label="Tier C — Heavy 3D (~3 min | ~3,500 3D Atoms)",
        ball_radius_ang=15.6,
        floor_half_xz_ang=23.0,
        floor_layers_y=4,
        fps=30,
        duration_s=10.0,
        video_w=1920,
        video_h=1080,
        sim_total_ps=32.0,
        dt_atom_fs=1.3,
        tdse_grid=192,
        tdse_steps_per_frame=18,
        quark_substeps_frame=28,
        archive_sub_snapshots=8,
        archive_full_tdse=True,
        est_time_m4="~2.5–4 minutes",
        drop_gap_ang=16.0,
        default_v_drop=310.0,
        default_g_lab=3.6e13,
        recommend_gpu=False,
    ),
    "masterpiece": BakePreset(
        key="masterpiece",
        label="Tier D — Masterpiece (~6 min | ~4,800 3D Atoms)",
        ball_radius_ang=18.0,
        floor_half_xz_ang=26.5,
        floor_layers_y=4,
        fps=30,
        duration_s=10.0,
        video_w=1920,
        video_h=1080,
        sim_total_ps=33.0,
        dt_atom_fs=1.0,
        tdse_grid=256,
        tdse_steps_per_frame=22,
        quark_substeps_frame=36,
        archive_sub_snapshots=14,
        archive_full_tdse=True,
        est_time_m4="~5–7 minutes",
        drop_gap_ang=16.0,
        default_v_drop=310.0,
        default_g_lab=3.6e13,
        recommend_gpu=True,
    ),
    "gpu_200k": BakePreset(
        key="gpu_200k",
        label="Tier E — Metal GPU 200K (~2–4 min GPU | ~205,000 3D Atoms)",
        ball_radius_ang=76.0,
        floor_half_xz_ang=152.0,
        floor_layers_y=5,
        fps=30,
        duration_s=10.0,
        video_w=1920,
        video_h=1080,
        sim_total_ps=195.0,
        dt_atom_fs=1.8,
        tdse_grid=256,
        tdse_steps_per_frame=20,
        quark_substeps_frame=32,
        archive_sub_snapshots=8,
        archive_full_tdse=True,
        est_time_m4="~2–4 min (Metal GPU)",
        drop_gap_ang=52.0,
        default_v_drop=35.0,
        default_g_lab=9.0e11,
        recommend_gpu=True,
    ),
    "gpu_1m": BakePreset(
        key="gpu_1m",
        label="Tier F — Metal GPU 1 MILLION (~6–8 min GPU | ~1,015,000 3D Atoms)",
        ball_radius_ang=138.0,
        floor_half_xz_ang=320.0,
        floor_layers_y=6,
        fps=30,
        duration_s=10.0,
        video_w=1920,
        video_h=1080,
        sim_total_ps=260.0,
        dt_atom_fs=1.8,
        tdse_grid=256,
        tdse_steps_per_frame=20,
        quark_substeps_frame=32,
        archive_sub_snapshots=10,
        archive_full_tdse=True,
        est_time_m4="~6–8 min (Metal GPU)",
        drop_gap_ang=72.0,
        default_v_drop=32.0,
        default_g_lab=4.5e11,
        recommend_gpu=True,
    ),
    "gpu_10m": BakePreset(
        key="gpu_10m",
        label="Tier G — Metal GPU 10M BALL (~44–54 min GPU | ~10.97M 3D Atoms)",
        ball_radius_ang=358.0,
        floor_half_xz_ang=490.0,
        floor_layers_y=6,
        fps=24,
        duration_s=10.0,
        video_w=1920,
        video_h=1080,
        sim_total_ps=270.0,
        dt_atom_fs=2.5,
        tdse_grid=256,
        tdse_steps_per_frame=20,
        quark_substeps_frame=32,
        archive_sub_snapshots=4,
        archive_full_tdse=False,
        est_time_m4="~44–54 min (Metal GPU)",
        drop_gap_ang=55.0,
        default_v_drop=38.0,
        default_g_lab=1.35e11,
        recommend_gpu=True,
    ),
}


def estimate_atom_count(preset: BakePreset):
    if preset.key in ("gpu_200k", "gpu_1m", "gpu_10m"):
        rho_al = 0.05235
        rho_si_area = 0.1565
    else:
        rho_al = 0.09294
        rho_si_area = 0.2207
    vol_ball = (4.0 / 3.0) * math.pi * (preset.ball_radius_ang ** 3)
    n_ball = int(round(vol_ball * rho_al))
    area_floor = (2.0 * preset.floor_half_xz_ang) ** 2
    n_floor = int(round(area_floor * preset.floor_layers_y * rho_si_area))
    return n_ball, n_floor, n_ball + n_floor


def estimate_render_subset_count(preset: BakePreset, n_ball: int, n_floor: int):
    n_tot = n_ball + n_floor
    if n_tot <= 25000:
        return n_tot
    shell_thick = 3.6 if preset.ball_radius_ang > 200.0 else 5.2
    r_in = max(0.0, preset.ball_radius_ang - shell_thick)
    shell_frac = 1.0 - (r_in / max(preset.ball_radius_ang, 1.0)) ** 3
    n_ball_surf = int(round(n_ball * shell_frac))
    n_floor_top = int(round(n_floor / max(preset.floor_layers_y, 1)))
    return min(n_tot, n_ball_surf + n_floor_top + 6000)


def estimate_archive_gb(preset: BakePreset, storage_mode: str = "lean", n_atoms_override=None):
    n_frames = max(1, int(round(preset.fps * preset.duration_s)))
    n_b, n_f, n_est = estimate_atom_count(preset)
    n_atoms = int(n_atoms_override) if n_atoms_override is not None else n_est

    if storage_mode == "lean":
        n_render = estimate_render_subset_count(preset, n_b, n_f) if n_atoms_override is None else min(n_atoms, int(n_atoms * 0.25))
        n_hf_snaps = 0
        save_c = False
    elif storage_mode == "research":
        n_render = estimate_render_subset_count(preset, n_b, n_f) if n_atoms > 25000 else n_atoms
        n_hf_snaps = n_frames
        save_c = False
    else:
        n_render = n_atoms if n_atoms <= 120000 else estimate_render_subset_count(preset, n_b, n_f)
        n_hf_snaps = n_frames * preset.archive_sub_snapshots
        save_c = bool(preset.archive_full_tdse)

    bytes_render = n_frames * n_render * 16
    bytes_tdse_vis = n_frames * (preset.tdse_grid ** 2) * 4 * 4
    bytes_quarks_vis = n_frames * 108 * 9
    bytes_hf_atoms = n_hf_snaps * n_atoms * 7 * 8
    bytes_hf_quarks = n_hf_snaps * 108 * 4 * 8
    bytes_hf_tdse = (n_hf_snaps * (preset.tdse_grid ** 2) * 2 * 8) if save_c else 0
    bytes_mp4 = 120_000_000
    total_bytes = (
        bytes_render + bytes_tdse_vis + bytes_quarks_vis
        + bytes_hf_atoms + bytes_hf_quarks + bytes_hf_tdse + bytes_mp4
    )
    return total_bytes / (1024.0 ** 3)


def check_free_disk_gb(path):
    target = path
    while target and not os.path.exists(target):
        parent = os.path.dirname(target)
        if parent == target:
            break
        target = parent
    if not target or not os.path.exists(target):
        target = os.path.expanduser("~")
    return shutil.disk_usage(target).free / (1024.0 ** 3)


class SimulationArchive:
    def __init__(self, run_dir: str, mode: str = "r"):
        self.run_dir = run_dir
        self.mode = mode
        self.meta_path = os.path.join(run_dir, "metadata.json")
        self.meta = {}

        self.frame_atoms_pos = None
        self.frame_atoms_stress = None
        self.frame_quarks_pos = None
        self.frame_quarks_color = None
        self.frame_tdse_prob_x = None
        self.frame_tdse_prob_p = None
        self.frame_tdse_jx = None
        self.frame_tdse_jz = None
        self.telemetry = None

        self.hf_atoms_state = None
        self.hf_quarks_state = None
        self.hf_tdse_complex = None

        self.atom_species = None
        self.atom_pinned = None
        self.render_indices = None
        self.render_species = None
        self.quark_nuc_id = None
        self.quark_is_proton = None

        if mode == "r":
            self._open_existing()

    def create(self, meta: dict):
        os.makedirs(self.run_dir, exist_ok=True)
        self.meta = dict(meta)
        nf = int(meta["n_frames"])
        na = int(meta["n_atoms"])
        nr = int(meta.get("n_render_atoms", na))
        np_q = int(meta["n_partons"])
        g = int(meta["tdse_grid"])
        n_snaps = int(meta.get("n_hf_snaps", 0))
        save_c = bool(meta.get("archive_full_tdse", False)) and (n_snaps > 0)

        p = lambda name: os.path.join(self.run_dir, name)
        self.frame_atoms_pos = np.memmap(p("frame_atoms_pos.dat"), dtype=np.float32, mode="w+", shape=(nf, nr, 3))
        self.frame_atoms_stress = np.memmap(p("frame_atoms_stress.dat"), dtype=np.float32, mode="w+", shape=(nf, nr))
        self.frame_quarks_pos = np.memmap(p("frame_quarks_pos.dat"), dtype=np.float32, mode="w+", shape=(nf, np_q, 2))
        self.frame_quarks_color = np.memmap(p("frame_quarks_color.dat"), dtype=np.int8, mode="w+", shape=(nf, np_q))
        self.frame_tdse_prob_x = np.memmap(p("frame_tdse_prob_x.dat"), dtype=np.float32, mode="w+", shape=(nf, g, g))
        self.frame_tdse_prob_p = np.memmap(p("frame_tdse_prob_p.dat"), dtype=np.float32, mode="w+", shape=(nf, g, g))
        self.frame_tdse_jx = np.memmap(p("frame_tdse_jx.dat"), dtype=np.float32, mode="w+", shape=(nf, g, g))
        self.frame_tdse_jz = np.memmap(p("frame_tdse_jz.dat"), dtype=np.float32, mode="w+", shape=(nf, g, g))
        self.telemetry = np.memmap(p("telemetry.dat"), dtype=np.float64, mode="w+", shape=(nf, 20))

        if n_snaps > 0:
            self.hf_atoms_state = np.memmap(p("hf_atoms_state_f64.dat"), dtype=np.float64, mode="w+", shape=(n_snaps, na, 7))
            self.hf_quarks_state = np.memmap(p("hf_quarks_state_f64.dat"), dtype=np.float64, mode="w+", shape=(n_snaps, np_q, 4))
            if save_c:
                self.hf_tdse_complex = np.memmap(p("hf_tdse_wave_c64.dat"), dtype=np.complex64, mode="w+", shape=(n_snaps, 2, g, g))

        with open(self.meta_path, "w") as fp:
            json.dump(self.meta, fp, indent=2)

    def save_static_arrays(self, atom_species, atom_pinned, quark_nuc_id, quark_is_proton,
                           render_indices=None, render_species=None):
        if render_indices is None:
            render_indices = np.arange(len(atom_species), dtype=np.int32)
        if render_species is None:
            render_species = atom_species[render_indices]

        np.savez(
            os.path.join(self.run_dir, "static_topology.npz"),
            atom_species=atom_species,
            atom_pinned=atom_pinned,
            render_indices=render_indices.astype(np.int32),
            render_species=render_species.astype(np.int8),
            quark_nuc_id=quark_nuc_id,
            quark_is_proton=quark_is_proton,
        )
        self.atom_species = atom_species
        self.atom_pinned = atom_pinned
        self.render_indices = render_indices
        self.render_species = render_species
        self.quark_nuc_id = quark_nuc_id
        self.quark_is_proton = quark_is_proton

    def _open_existing(self):
        with open(self.meta_path, "r") as fp:
            self.meta = json.load(fp)
        nf = int(self.meta["n_frames"])
        na = int(self.meta["n_atoms"])
        nr = int(self.meta.get("n_render_atoms", na))
        np_q = int(self.meta["n_partons"])
        g = int(self.meta["tdse_grid"])
        p = lambda name: os.path.join(self.run_dir, name)

        self.frame_atoms_pos = np.memmap(p("frame_atoms_pos.dat"), dtype=np.float32, mode="r", shape=(nf, nr, 3))
        self.frame_atoms_stress = np.memmap(p("frame_atoms_stress.dat"), dtype=np.float32, mode="r", shape=(nf, nr))
        self.frame_quarks_pos = np.memmap(p("frame_quarks_pos.dat"), dtype=np.float32, mode="r", shape=(nf, np_q, 2))
        self.frame_quarks_color = np.memmap(p("frame_quarks_color.dat"), dtype=np.int8, mode="r", shape=(nf, np_q))
        self.frame_tdse_prob_x = np.memmap(p("frame_tdse_prob_x.dat"), dtype=np.float32, mode="r", shape=(nf, g, g))
        self.frame_tdse_prob_p = np.memmap(p("frame_tdse_prob_p.dat"), dtype=np.float32, mode="r", shape=(nf, g, g))
        self.frame_tdse_jx = np.memmap(p("frame_tdse_jx.dat"), dtype=np.float32, mode="r", shape=(nf, g, g))
        self.frame_tdse_jz = np.memmap(p("frame_tdse_jz.dat"), dtype=np.float32, mode="r", shape=(nf, g, g))
        self.telemetry = np.memmap(p("telemetry.dat"), dtype=np.float64, mode="r", shape=(nf, 20))

        topo = np.load(p("static_topology.npz"))
        self.atom_species = topo["atom_species"]
        self.atom_pinned = topo["atom_pinned"]
        self.render_indices = topo["render_indices"] if "render_indices" in topo else np.arange(na, dtype=np.int32)
        self.render_species = topo["render_species"] if "render_species" in topo else self.atom_species
        self.quark_nuc_id = topo["quark_nuc_id"]
        self.quark_is_proton = topo["quark_is_proton"]

    def flush(self):
        for arr in [
            self.frame_atoms_pos, self.frame_atoms_stress,
            self.frame_quarks_pos, self.frame_quarks_color,
            self.frame_tdse_prob_x, self.frame_tdse_prob_p,
            self.frame_tdse_jx, self.frame_tdse_jz,
            self.telemetry, self.hf_atoms_state, self.hf_quarks_state, self.hf_tdse_complex,
        ]:
            if arr is not None:
                arr.flush()

    def total_disk_size_gb(self):
        total = 0
        for root_d, _dirs, files in os.walk(self.run_dir):
            for f in files:
                fp = os.path.join(root_d, f)
                if os.path.isfile(fp):
                    total += os.path.getsize(fp)
        return total / (1024.0 ** 3)