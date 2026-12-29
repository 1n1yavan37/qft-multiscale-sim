# QFT Multiscale Bounce Simulation Engine

A five-scale, GPU-accelerated computational physics engine that simulates the three-dimensional impact, acoustic wave propagation, plastic deformation, and elastic rebound of a crystalline <sup>27</sup>Al nanosphere (up to **10,062,061 explicit ball atoms**; **10,966,264 total atoms**) on a <sup>28</sup>Si substrate—with **zero classical rigid-body collision equations or prescribed restitution coefficients**.

Built for Apple Silicon Unified Memory (**Apple Metal GPU**) with an automatic multi-core **Numba CPU** fallback, paired with a synchronized offline cinema renderer producing 1080p visualizations across all five length scales from sub-femtometer quarks to macroscopic continuum waves.

---

## Five Synchronized Physical Scales

| Scale | Domain | Length Scale | Governing Physics |
| :--- | :--- | :--- | :--- |
| **Scale 4** | 3D Macro Crystal Ball | 10<sup>−8</sup>–10<sup>−7</sup> m | All-atom 3D symplectic Velocity Verlet dynamics, Hertzian contact flattening, upward QED acoustic wavefronts, and quadrupole breathing modes |
| **Scale 3** | Atomic Impact Interface | 10<sup>−10</sup> m | Angstrom-scale microscope of the contact pole resolving blazing QED Pauli-exchange beams, 2-photon Casimir–Polder links, and FCC lattice plane symmetry |
| **Scale 2** | Electronic Wavefunction | 10<sup>−10</sup> m | 2D Split-Operator FFT Time-Dependent Schrödinger Equation (256 × 256 grid), probability current **J**, zoomed momentum space &#124;ψ̃(**p**, t)&#124;<sup>2</sup>, and live Δz · Δp<sub>z</sub> ≥ ħ/2 tracking |
| **Scale 1** | <sup>27</sup>Al Atomic Nucleus | 10<sup>−15</sup> m | 13 protons + 14 neutrons bound by residual QCD (π/ω) meson exchange and nuclear Coulomb forces, coupled to live bottom-pole impact acceleration |
| **Scale 0** | Quark–Gluon Interior | < 10<sup>−15</sup> m | 108 partons (81 valence quarks + 27 sea partons) with SU(3) color, Cornell Y-junction gluon flux tubes (σ ≈ 146,000 N), running α<sub>s</sub>(r), and electroweak W<sup>±</sup>/Z<sup>0</sup> flashes |

---

## First-Principles Physics & Emergent Regimes

### Interatomic Potential & Born Stability
All atomic trajectories in Scales 4 and 3 evolve under a strictly conservative **exact shifted-force potential** evaluated into a 4,096-bin lookup table for <i>r</i> < <i>r</i><sub>c</sub> = 4.45 Å:

<p align="center">
  <b><i>V</i><sub>sf</sub>(<i>r</i>) = <i>V</i><sub>raw</sub>(<i>r</i>) − <i>V</i><sub>raw</sub>(<i>r</i><sub>c</sub>) − (<i>r</i> − <i>r</i><sub>c</sub>) · <i>V</i>′<sub>raw</sub>(<i>r</i><sub>c</sub>)</b><br>
  <b><i>F</i><sub>sf</sub>(<i>r</i>) = −d<i>V</i><sub>sf</sub>/d<i>r</i> = <i>F</i><sub>raw</sub>(<i>r</i>) − <i>F</i><sub>raw</sub>(<i>r</i><sub>c</sub>)</b>
</p>

The raw interaction combines:
* **QED Pauli-Exchange Repulsion & Thomas–Fermi Screened Valence Overlap**
* **Retarded Two-Photon Casimir–Polder Dispersion** (Tang–Toennies damped)
* **Nuclear Coulomb + One-Loop QED Uehling Vacuum Polarization**
* **Residual QCD Yukawa Interaction**

Zero-pressure virial lattice relaxation yields equilibrium FCC (001) spacings of <i>r</i><sub>nn</sub>(Al) = 3.0006 Å and <i>r</i><sub>nn</sub>(Si) = 2.5269 Å, satisfying all three Born–Huang cubic mechanical stability criteria (<i>C</i><sub>11</sub> = 141.4 GPa, <i>C</i><sub>12</sub> = <i>C</i><sub>44</sub> = 85.9 GPa, <i>C</i>′ = 27.7 GPa > 0, <i>E</i> = 156.6 GPa).

### Emergent Macroscopic Regimes
Rather than hardcoding a single bounce outcome, the effective coefficient of restitution emerges strictly from the post-impact energy partition:

<p align="center">
  <b><i>e</i> = −<i>v</i><sub>rebound</sub> / <i>v</i><sub>impact</sub> = √(1 − Δ<i>E</i><sub>diss</sub> / <i>K</i><sub>0</sub>)</b>
</p>

Depending on impact velocity <i>v</i><sub>0</sub>, sphere radius <i>R</i>, gravity <i>g</i><sub>lab</sub>, and temperature <i>T</i><sub>0</sub>, four physical regimes emerge naturally:
* **Quasi-Static Elastic Rebound (<i>e</i> → 0.99):** Sub-yield impacts (<i>v</i><sub>0</sub> ≈ 53.4 m/s) produce reversible Hertzian flattening, zero dislocation slip, and flat phonon temperature (Δ<i>T</i> ≈ 0.0 K).
* **Acoustic Wave & Breathing-Mode Regime (0.95 ≲ <i>e</i> < 0.99):** Coherent compression fronts propagate from the South Pole to the North Pole and excite the sphere's quadrupole ringing mode alongside radial shock rings across the <sup>28</sup>Si slab.
* **Plastic Dislocation Yield & Floor Squashing (<i>e</i> ≈ 0.51 and lower):** Above the critical resolved shear stress (e.g., <i>v</i><sub>0</sub> ≈ 81 m/s on a 10M-atom sphere), Shockley partial dislocations nucleate, converting thousands of eV of translational kinetic energy into irreversible crystal slip and phonon heating—retained as a selectable, physically realistic regime.
* **Nanoscale Adhesion / JKR Capture (<i>e</i> → 0):** At low kinetic energy or unscreened <i>C</i><sub>6</sub> dispersion, Casimir–Polder attraction captures the cluster on the substrate.

---

## Apple Silicon Metal GPU Optimizations & Benchmarks

To simulate > 10<sup>7</sup> explicit atoms over > 10<sup>5</sup> symplectic steps (~1.18 × 10<sup>12</sup> atom-steps) in under an hour on a fanless **Apple M4 MacBook Air**:
* **3D Morton Z-Order Spatial Sorting** at build time for L1/L2 GPU cache locality.
* **Coalesced SoA GPU Verlet Neighbor List** (64 slots/atom, <i>r</i><sub>cut</sub> = 4.45 Å, <i>r</i><sub>list</sub> = 4.80 Å, rebuilt every 16 steps) with a **zero-contention atomic overflow counter** to guarantee exact Newton's 3rd law symmetry.
* **Fused Two-Kernel Velocity Verlet** on non-measurement steps using 12-byte `packed_float3` buffers and a 48 KB L1-cached scalar force table.
* **On-GPU 256-Threadgroup Shared-Memory Reduction** for global observables (<i>U</i><sub>QED</sub>, <i>U</i><sub>QCD</sub>, <i>F</i><sub>floor</sub>, <i>d</i><sub>min</sub>).

### Verified Benchmarks (Apple M4 GPU, `dt = 2.5 fs`)

| Configuration | Total Atoms (<sup>27</sup>Al + <sup>28</sup>Si) | Impact <i>v</i><sub>0</sub> | Max Nbr / Overflow | Throughput | Active GPU Mem | Emergent Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Tier F (1M Elastic)** | 1.01 × 10<sup>6</sup> | 83.8 m/s | Exact / `0` | ~100 M/s | < 0.5 GB | <i>e</i> ≈ 0.98, <i>N</i><sub>slip</sub> = 0, <i>T</i>: 2.0 → 2.3 K |
| **Tier G Validation (1.13M)** | 1.13 × 10<sup>6</sup> | 53.4 m/s | `42/64` / `0` | ~435 M/s | ~0.35 GB | <i>e</i> ≈ 0.994, <i>N</i><sub>slip</sub> = 0, LR_Asym = 0.002 Å |
| **Tier G High-Energy (10.66M)** | 10.66 × 10<sup>6</sup> | 80.9 m/s | 48-slot test | 462.6 M/s | 2.43 GB | Plastic dislocation yield: <i>e</i> ≈ 0.51, <i>T</i> = 4.7 K |
| **Tier G Sub-Yield (10.97M)** | 10.97 × 10<sup>6</sup> | 53.4 m/s | `42/64` / `0` | 435.0 M/s | 3.15 GB | 25.21 ms/step (~45–55 min full 270 ps bake) |

---

## Compute Tiers & Storage Profiles

The GUI Studio (`hpc_studio_window.py`) ships with 7 presets and 3 memory-mapped archive profiles:
* **Tiers A–D (CPU / GPU):** ~1,000 to 4,800 atoms (15 seconds to 6 minutes).
* **Tier E (Metal GPU 200K):** ~205,000 atoms (2–4 minutes).
* **Tier F (Metal GPU 1M):** ~1,015,000 atoms (6–8 minutes).
* **Tier G (Metal GPU 10M Ball):** 10,062,061 <sup>27</sup>Al ball atoms + 904,203 <sup>28</sup>Si floor atoms (~45–55 minutes).
* **Storage Modes:** `Lean Cinema` (~1.2–2.2 GB, surface shell + microscope slice + MP4s + CSV), `Research Archive` (full `float64` all-atom frame snapshots), and `Full High-Cadence Dump` (multi-substep `float64` trajectories + complex TDSE fields, recommended on external SSD).

---

## Installation & Quick Start

### 1. Clone and Install Dependencies
```bash
git clone [https://github.com/1n1yavan37/qft-multiscale-sim.git](https://github.com/1n1yavan37/qft-multiscale-sim.git)
cd qft-multiscale-sim
pip install -r requirements.txt
```
*(Apple Metal acceleration requires macOS on Apple Silicon with `pyobjc-framework-Metal`. Other platforms automatically fall back to the multi-core Numba CPU engine.)*

### 2. Run the 10.97M-Atom GPU Benchmark & Elastic Impact Self-Test
```bash
python3 hpc_gpu_metal_3d.py
```
Verifies Metal GPU initialization, FCC Born stability, neighbor-list headroom (`0` overflow at peak contact), 10.97M-atom throughput, and a full 53.4 m/s elastic rebound test.

### 3. Launch the Interactive App & Offline Cinema Studio
```bash
python3 main_app.py
```
Open **Bake Video** to select a compute tier, storage profile, physical parameters (<i>v</i><sub>drop</sub>, <i>g</i><sub>lab</sub>, FPS), and any combination of the 6 HD `.mp4` outputs (Scales 4–0 + Master Cut). Previously baked runs can be re-rendered in seconds via **Load Archive & Render Scales** without re-running the physics.

---

## Repository Structure

* `qft_fundamentals.py` — Fundamental constants and raw QED/QCD potential evaluators (Pauli, Casimir–Polder, Uehling, Yukawa)
* `emergence_bridge.py` — Material parameter bridge deriving atomic pair tables from microscopic constants
* `hpc_gpu_metal_3d.py` — Apple Metal GPU 10M+ atom engine (Morton sorting, 64-slot SoA neighbor list, fused Verlet kernels, self-test suite)
* `hpc_atom_solver_3d.py` — Exact multi-core Numba CPU solver for smaller tiers
* `hpc_quantum_solvers.py` — 2D Split-Operator FFT TDSE solver (Scale 2) and 108-parton <sup>27</sup>Al nuclear/QCD engine (Scales 1 & 0)
* `hpc_cinema_renderers.py` — Numba 3D Z-buffer Phong rasterizer, local continuum acoustic wave filter, and H.264 `.mp4` compiler for all 6 video cuts
* `hpc_config.py` — Presets (Tiers A–G), storage estimators, and memory-mapped `SimulationArchive`
* `hpc_studio_window.py` — PyQt offline bake & re-render studio GUI
* `main_app.py` — Main application entry point

---

## Modeling Scope & Physical Caveats

To make a 10-million-atom five-scale bounce tractable on a single consumer GPU while keeping the underlying contact physics faithful, two intentional approximations are documented transparently:
1. **Froude-Scaled Gravity:** Laboratory gravity <i>g</i><sub>lab</sub> is scaled upward (10<sup>11</sup>–10<sup>13</sup> m/s<sup>2</sup>) solely to compress the free-fall parabolic arc into ~260–270 ps. Because peak QED Pauli-exchange deceleration during contact (~10<sup>14</sup> m/s<sup>2</sup>) remains orders of magnitude larger, the collision mechanics are preserved.
2. **Representative Subnuclear Coupling & Idealized Crystal:** Scales 4 and 3 integrate every atom explicitly in 3D, whereas Scales 2, 1, and 0 evolve a representative colliding pair / bottom-pole nucleus driven by live macroscopic gap and acceleration telemetry. The simulated crystal is a defect-free cryogenic (2–4 K) single crystal with passivated interface bonding; real room-temperature oxidized metal surfaces exhibit additional roughness and defect damping.

---

## Author

**V Iniyavan**  
Department of Physics, Sardar Vallabhbhai National Institute of Technology (SVNIT), Surat, India  
Repository: [https://github.com/1n1yavan37/qft-multiscale-sim](https://github.com/1n1yavan37/qft-multiscale-sim)
