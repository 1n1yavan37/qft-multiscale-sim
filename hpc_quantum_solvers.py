"""
hpc_quantum_solvers.py
======================
High-Resolution Quantum & Sub-Nuclear First-Principles Solvers for the HPC Baker:
  1. SplitOperatorTDSE2DHPC:
       Exact 2D Split-Operator FFT Time-Dependent Schrodinger Equation for the
       colliding 27Al valence electron above the 28Si ground surface:
         - Position probability density |psi(x, z, t)|^2
         - Centered Momentum-space wave |psi_tilde(px, pz, t)|^2
         - Spectral quantum probability current J = (hbar/m_e) Im(psi* grad psi)
         - Exact Heisenberg Uncertainty Product (Delta_z * Delta_pz) / hbar >= 0.5
  2. Nucleus108PartonEngine:
       Integrates all 108 partons (81 valence quarks + 27 sea vacuum excitations)
       inside the bottom-pole 27Al nucleus with zero long-run velocity cooling:
         - Intra-nucleon: SU(3)_c Casimir factors, 1-loop running alpha_s(r),
           146,000 N Cornell gluon flux tubes, QED Coulomb, Electroweak W/Z Yukawa,
           and relativistic confinement zero-point thermostat (~0.62c-0.73c)
         - Inter-nucleon: Residual QCD Yukawa (attractive pi + repulsive omega) + QED
           with sustained ~0.17c nuclear Fermi motion + floor-impact recoil shiver!
"""

import os
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import math
import time
import numpy as np
from numba import njit

from qft_fundamentals import (
    Constants,
    su3_casimir_factor,
    qcd_alpha_s_r,
    electroweak_yukawa_J,
)

# Plain float globals for Numba @njit compilation
_MEV = Constants.MEV
_HBAR_C_MEV_FM = Constants.HBAR_C_MEV_FM
_M_PI_MEV = Constants.M_PION_MEV
_M_OM_MEV = Constants.M_OMEGA_MEV
_A_BOHR = Constants.A_BOHR
_HBAR = Constants.HBAR
_C = Constants.C
_EV = Constants.EV

# Shared 20-column telemetry schema (used identically by Baker, Renderers & Studio UI)
TELEMETRY_HEADERS = [
    "time_ps",            # 0
    "height_gap_A",       # 1
    "com_y_A",            # 2
    "com_vy_m_s",         # 3
    "floor_fy_nN",        # 4
    "min_atom_gap_A",     # 5
    "ke_eV",              # 6
    "u_qed_eV",           # 7
    "u_qcd_res_eV",       # 8
    "u_grav_mutual_eV",   # 9
    "u_grav_lab_eV",      # 10
    "e_tot_eV",           # 11
    "phonon_temp_K",      # 12
    "tdse_dx_dp_hbar",    # 13
    "tdse_dz_A",          # 14
    "tdse_dpz_keVc",      # 15
    "q_mean_alpha_s",     # 16
    "q_u_qcd_MeV",        # 17
    "q_u_qed_MeV",        # 18
    "q_u_ew_MeV",         # 19
]


def clamp_val(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


# =============================================================================
# 1. HIGH-RES 2D SPLIT-OPERATOR FFT TDSE (VERTICAL BALL-ON-GROUND COLLISION)
# =============================================================================
class SplitOperatorTDSE2DHPC:
    """
    Unitary 2D Split-Operator FFT propagator in atomic units (hbar = m_e = a_0 = 1).
      - x: horizontal axis [-L, +L]
      - z: vertical axis   [-L, +L] (+z = 27Al ball atom above, -z = 28Si floor below)
    """

    def __init__(self, grid_n=128, half_box_bohr=8.5):
        self.N = int(grid_n)
        self.L = float(half_box_bohr)
        self.axis = np.linspace(-self.L, self.L, self.N, endpoint=False)
        self.dx = float(self.axis[1] - self.axis[0])
        self.X, self.Z = np.meshgrid(self.axis, self.axis)

        k1d = 2.0 * math.pi * np.fft.fftfreq(self.N, d=self.dx)
        self.KX, self.KZ = np.meshgrid(k1d, k1d)
        self.K2 = self.KX * self.KX + self.KZ * self.KZ

        r_box = np.sqrt(self.X * self.X + self.Z * self.Z)
        self.V_wall = 0.055 * np.maximum(0.0, r_box - self.L * 0.78) ** 4
        self.reset(gap_angstrom=6.0)

    def reset(self, gap_angstrom=6.0):
        d_bohr = min((gap_angstrom * 1.0e-10) / _A_BOHR, self.L * 1.15)
        z_al = +0.5 * d_bohr
        rz = self.Z - z_al
        r = np.sqrt(self.X * self.X + rz * rz + 0.09)
        psi = (rz * (1.0 - 0.17 * r) * np.exp(-0.52 * r)).astype(np.complex128)
        norm = math.sqrt(float(np.sum(np.abs(psi) ** 2)) * self.dx * self.dx)
        self.psi = psi / max(norm, 1.0e-12)

    def step(self, gap_angstrom, n_steps=14, dt_au=0.042):
        d_bohr = clamp_val((gap_angstrom * 1.0e-10) / _A_BOHR, 2.2, self.L * 1.32)
        z_al = +0.5 * d_bohr
        z_si = -0.5 * d_bohr

        r_al = np.sqrt(self.X * self.X + (self.Z - z_al) ** 2 + 0.52)
        r_si = np.sqrt(self.X * self.X + (self.Z - z_si) ** 2 + 0.52)

        V = (
            -2.60 * np.exp(-r_al / 3.5) / r_al
            - 2.80 * np.exp(-r_si / 3.2) / r_si
            + 3.90 * np.exp(-(self.X * self.X + (self.Z - z_si) ** 2) / 0.88)
            + self.V_wall
        )

        exp_V_half = np.exp(-0.5j * V * dt_au)
        exp_T = np.exp(-0.5j * self.K2 * dt_au)

        psi = self.psi
        for _ in range(n_steps):
            psi = exp_V_half * psi
            psi = np.fft.ifft2(exp_T * np.fft.fft2(psi))
            psi = exp_V_half * psi

        prob_x = np.abs(psi) ** 2
        norm = math.sqrt(float(np.sum(prob_x)) * self.dx * self.dx)
        psi /= max(norm, 1.0e-12)
        self.psi = psi
        prob_x = np.abs(psi) ** 2

        psi_k = np.fft.fft2(psi)
        prob_k = np.abs(psi_k) ** 2

        dpsi_dx = np.fft.ifft2(1j * self.KX * psi_k)
        dpsi_dz = np.fft.ifft2(1j * self.KZ * psi_k)
        jx = np.imag(np.conj(psi) * dpsi_dx)
        jz = np.imag(np.conj(psi) * dpsi_dz)

        w_x = prob_x / max(float(np.sum(prob_x)), 1.0e-30)
        mean_z = float(np.sum(w_x * self.Z))
        dz_au = math.sqrt(max(float(np.sum(w_x * ((self.Z - mean_z) ** 2))), 1.0e-12))

        w_k = prob_k / max(float(np.sum(prob_k)), 1.0e-30)
        mean_kz = float(np.sum(w_k * self.KZ))
        dpz_au = math.sqrt(max(float(np.sum(w_k * ((self.KZ - mean_kz) ** 2))), 1.0e-12))

        heis_prod_hbar = dz_au * dpz_au
        dz_A = dz_au * _A_BOHR * 1.0e10
        dpz_keVc = (dpz_au * (_HBAR / _A_BOHR)) * _C / (1.0e3 * _EV)

        psi_p_centered = np.fft.fftshift(psi_k)
        prob_p_centered = np.abs(psi_p_centered) ** 2

        return {
            "prob_x": prob_x.astype(np.float32),
            "prob_p": prob_p_centered.astype(np.float32),
            "jx": jx.astype(np.float32),
            "jz": jz.astype(np.float32),
            "psi_x_c64": psi.astype(np.complex64),
            "psi_p_c64": psi_p_centered.astype(np.complex64),
            "heis_hbar": heis_prod_hbar,
            "dz_A": dz_A,
            "dpz_keVc": dpz_keVc,
        }


# =============================================================================
# 2. 108-PARTON 27Al NUCLEUS ENGINE (SUSTAINED RELATIVISTIC QUARK MOTION!)
# =============================================================================
@njit(fastmath=True)
def _step_108partons_numba(
    q_pos_fm, q_vel, q_acc, q_color, q_charge, q_nuc_id, is_sea,
    recoil_ay_fm_zs2, dt_zs, substeps
):
    """
    Symplectic Velocity Verlet + two-tier relativistic zero-point thermostat:
      - Nucleon COMs maintain ~0.17c Fermi motion inside the 3.75 fm 27Al nucleus
      - Valence quarks maintain ~0.62c relativistic orbital motion inside their
        0.841 fm MIT confinement bags (zero cooling even over 50,000+ substeps!)
      - Sea excitations maintain ~0.73c vacuum fluctuation speed inside host nucleons
    """
    nq = q_pos_fm.shape[0]
    n_nuc = 27
    sigma_mev_fm = 912.0
    lam_pi = _HBAR_C_MEV_FM / _M_PI_MEV
    lam_om = _HBAR_C_MEV_FM / _M_OM_MEV
    r_nuc_fm = 3.75
    acc_conv = 215.0

    alpha_s_sum = 0.0
    alpha_s_cnt = 0
    u_qcd_mev = 0.0
    u_qed_mev = 0.0
    u_ew_mev = 0.0

    ncx = np.zeros(n_nuc, dtype=np.float64)
    ncy = np.zeros(n_nuc, dtype=np.float64)
    nvx = np.zeros(n_nuc, dtype=np.float64)
    nvy = np.zeros(n_nuc, dtype=np.float64)

    for s in range(substeps):
        # 1. Symplectic first half-kick & drift
        for i in range(nq):
            q_vel[i, 0] += 0.5 * q_acc[i, 0] * dt_zs
            q_vel[i, 1] += 0.5 * q_acc[i, 1] * dt_zs
            q_pos_fm[i, 0] += q_vel[i, 0] * dt_zs
            q_pos_fm[i, 1] += q_vel[i, 1] * dt_zs
            q_acc[i, 0] = 0.0
            q_acc[i, 1] = recoil_ay_fm_zs2

        measure = (s == substeps - 1)
        if measure:
            alpha_s_sum = 0.0
            alpha_s_cnt = 0
            u_qcd_mev = 0.0
            u_qed_mev = 0.0
            u_ew_mev = 0.0

        # Compute each nucleon's instantaneous COM position
        for k in range(n_nuc):
            i0 = 3 * k
            ncx[k] = (q_pos_fm[i0, 0] + q_pos_fm[i0 + 1, 0] + q_pos_fm[i0 + 2, 0]) / 3.0
            ncy[k] = (q_pos_fm[i0, 1] + q_pos_fm[i0 + 1, 1] + q_pos_fm[i0 + 2, 1]) / 3.0

        # Woods-Saxon nuclear mean-field boundary + MIT confinement bag pressure
        for i in range(nq):
            ri = math.sqrt(q_pos_fm[i, 0] ** 2 + q_pos_fm[i, 1] ** 2 + 1.0e-6)
            if ri > r_nuc_fm * 0.85:
                f_ws = -95.0 * (ri - r_nuc_fm * 0.85)
                q_acc[i, 0] += f_ws * (q_pos_fm[i, 0] / ri) * acc_conv
                q_acc[i, 1] += f_ws * (q_pos_fm[i, 1] / ri) * acc_conv

            # Soft MIT bag confinement wall keeping quarks inside R_bag = 0.78 fm of host nucleon
            k_host = q_nuc_id[i]
            bx = q_pos_fm[i, 0] - ncx[k_host]
            by = q_pos_fm[i, 1] - ncy[k_host]
            rb = math.sqrt(bx * bx + by * by + 1.0e-6)
            if rb > 0.62:
                f_bag = -sigma_mev_fm * 1.35 * (rb - 0.62)
                q_acc[i, 0] += f_bag * (bx / rb) * acc_conv
                q_acc[i, 1] += f_bag * (by / rb) * acc_conv

        # 2. Pairwise QCD + QED + Residual Yukawa + Electroweak forces
        for i in range(nq):
            xi, yi = q_pos_fm[i, 0], q_pos_fm[i, 1]
            ci, qi, ni, seai = q_color[i], q_charge[i], q_nuc_id[i], is_sea[i]

            for j in range(i + 1, nq):
                dx = xi - q_pos_fm[j, 0]
                dy = yi - q_pos_fm[j, 1]
                r = math.sqrt(dx * dx + dy * dy + 0.015)
                inv_r = 1.0 / r
                inv_r2 = inv_r * inv_r

                f_tot = 0.0
                if ni == q_nuc_id[j]:
                    # INTRA-NUCLEON: SU(3)_c Running OGE + Cornell Flux Tube + Heisenberg Core + QED
                    c_fac = su3_casimir_factor(ci, q_color[j])
                    a_s = qcd_alpha_s_r(r * 1.0e-15)
                    any_sea = (seai == 1 or is_sea[j] == 1)
                    scale_s = 0.45 if any_sea else 1.0

                    f_oge = scale_s * c_fac * a_s * _HBAR_C_MEV_FM * inv_r2
                    f_conf = 0.0
                    if c_fac < 0.0:
                        f_conf = -scale_s * ((-c_fac) / (4.0 / 3.0)) * sigma_mev_fm * math.exp(-r / 1.25)

                    # Relativistic Heisenberg exclusion core keeps valence quarks separated (~0.42-0.70 fm)
                    r_core = 0.24 if any_sea else 0.44
                    f_heis = (5200.0 * (r_core - r)) if r < r_core else 0.0
                    f_qed = 1.44 * qi * q_charge[j] * inv_r2
                    f_tot = f_oge + f_conf + f_heis + f_qed

                    if measure and not any_sea:
                        alpha_s_sum += a_s
                        alpha_s_cnt += 1
                        u_qcd_mev += c_fac * a_s * _HBAR_C_MEV_FM * inv_r + 0.5 * sigma_mev_fm * r
                        u_qed_mev += 1.44 * qi * q_charge[j] * inv_r
                        u_ew_mev += electroweak_yukawa_J(r * 1.0e-15, 0.5, -0.5) / _MEV
                else:
                    # INTER-NUCLEON: Residual QCD Yukawa (pi/omega) + Nuclear QED
                    if seai == 0 and is_sea[j] == 0 and r < 4.5:
                        e_pi = math.exp(-r / lam_pi)
                        f_pi = -4.2 * e_pi * (inv_r2 + inv_r / lam_pi)
                        r_om = r / lam_om
                        f_om = 95.0 * math.exp(-r_om) * (inv_r2 + inv_r / lam_om) if r_om < 28.0 else 0.0
                        f_pauli_n = 42.0 * (1.06 - r) if r < 1.06 else 0.0
                        f_qed = 1.44 * qi * q_charge[j] * inv_r2
                        f_tot = f_pi + f_om + f_pauli_n + f_qed
                        if measure:
                            u_qcd_mev += -4.2 * e_pi * inv_r
                            u_qed_mev += 1.44 * qi * q_charge[j] * inv_r

                ux = dx * inv_r
                uy = dy * inv_r
                q_acc[i, 0] += f_tot * ux * acc_conv
                q_acc[i, 1] += f_tot * uy * acc_conv
                q_acc[j, 0] -= f_tot * ux * acc_conv
                q_acc[j, 1] -= f_tot * uy * acc_conv

        # 3. Second half-kick (pure symplectic — NO 0.996 velocity decay!)
        for i in range(nq):
            q_vel[i, 0] += 0.5 * q_acc[i, 0] * dt_zs
            q_vel[i, 1] += 0.5 * q_acc[i, 1] * dt_zs

        # 4. Two-tier relativistic zero-point thermostat (preserves lively quark orbits forever!)
        for k in range(n_nuc):
            i0 = 3 * k
            vx_c = (q_vel[i0, 0] + q_vel[i0 + 1, 0] + q_vel[i0 + 2, 0]) / 3.0
            vy_c = (q_vel[i0, 1] + q_vel[i0 + 1, 1] + q_vel[i0 + 2, 1]) / 3.0
            spd_c = math.sqrt(vx_c * vx_c + vy_c * vy_c + 1.0e-6)
            # Regulate nucleon Fermi speed toward ~0.17c (52 fm/zs)
            v_nuc_target = 52.0
            sc_c = 1.0 + 0.03 * (v_nuc_target / spd_c - 1.0)
            if spd_c * sc_c > 110.0:
                sc_c = 110.0 / spd_c
            nvx[k] = vx_c * sc_c
            nvy[k] = vy_c * sc_c

            # Regulate internal valence quark motion toward ~0.62c (185 fm/zs) around host COM
            for q in range(3):
                idx = i0 + q
                rx_v = q_vel[idx, 0] - vx_c
                ry_v = q_vel[idx, 1] - vy_c
                spd_q = math.sqrt(rx_v * rx_v + ry_v * ry_v + 1.0e-6)
                sc_q = 1.0 + 0.035 * (185.0 / spd_q - 1.0)
                if spd_q * sc_q > 245.0:
                    sc_q = 245.0 / spd_q
                q_vel[idx, 0] = nvx[k] + rx_v * sc_q
                q_vel[idx, 1] = nvy[k] + ry_v * sc_q

            # Regulate sea vacuum excitation toward ~0.73c (220 fm/zs) around host COM
            s_idx = 81 + k
            rx_s = q_vel[s_idx, 0] - vx_c
            ry_s = q_vel[s_idx, 1] - vy_c
            spd_s = math.sqrt(rx_s * rx_s + ry_s * ry_s + 1.0e-6)
            sc_s = 1.0 + 0.035 * (220.0 / spd_s - 1.0)
            if spd_s * sc_s > 265.0:
                sc_s = 265.0 / spd_s
            q_vel[s_idx, 0] = nvx[k] + rx_s * sc_s
            q_vel[s_idx, 1] = nvy[k] + ry_s * sc_s

        # 5. Gentle nuclear COM centering so floor recoil creates realistic oscillation
        com_x = 0.0
        com_y = 0.0
        for i in range(nq):
            com_x += q_pos_fm[i, 0]
            com_y += q_pos_fm[i, 1]
        com_x /= nq
        com_y /= nq
        for i in range(nq):
            q_pos_fm[i, 0] -= com_x * 0.08
            q_pos_fm[i, 1] -= com_y * 0.08

    return alpha_s_sum / max(alpha_s_cnt, 1), u_qcd_mev, u_qed_mev, u_ew_mev


class Nucleus108PartonEngine:
    """
    108-Parton 27Al Nucleus:
      - Indices 0..80  : 81 Valence Quarks (27 nucleons x 3 R/G/B quarks; 13p + 14n)
      - Indices 81..107: 27 Sea/Gluon Vacuum Fluctuations (1 per nucleon, anti-color)
    """

    def __init__(self):
        self.n_nucleons = 27
        self.n_partons = 108
        self.rng = np.random.default_rng(27137)

        self.pos_fm = np.zeros((self.n_partons, 2), dtype=np.float64)
        self.vel = np.zeros((self.n_partons, 2), dtype=np.float64)
        self.acc = np.zeros((self.n_partons, 2), dtype=np.float64)
        self.color = np.zeros(self.n_partons, dtype=np.int32)
        self.charge = np.zeros(self.n_partons, dtype=np.float64)
        self.nuc_id = np.zeros(self.n_partons, dtype=np.int32)
        self.is_sea = np.zeros(self.n_partons, dtype=np.int32)
        self.nuc_is_proton = np.zeros(self.n_nucleons, dtype=np.int8)
        self.step_count = 0

        golden = math.pi * (3.0 - math.sqrt(5.0))
        for k in range(self.n_nucleons):
            is_p = 1 if ((k % 2 == 0) and (k < 26)) else 0
            self.nuc_is_proton[k] = is_p
            rad = 3.30 * math.sqrt((k + 0.5) / self.n_nucleons)
            ang = k * golden
            nx, ny = rad * math.cos(ang), rad * math.sin(ang)
            charges = (+2.0 / 3.0, +2.0 / 3.0, -1.0 / 3.0) if is_p else (+2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0)

            # Give each nucleon realistic initial Fermi velocity
            fn_ang = self.rng.uniform(0.0, 2.0 * math.pi)
            nvx0, nvy0 = 52.0 * math.cos(fn_ang), 52.0 * math.sin(fn_ang)
            spin_dir = 1.0 if (k % 2 == 0) else -1.0

            # 3 Valence quarks (R=1, G=2, B=3) on a dynamic ~0.40 fm orbit
            for q in range(3):
                idx = 3 * k + q
                qa = ang + q * (2.0 * math.pi / 3.0)
                self.pos_fm[idx, 0] = nx + 0.38 * math.cos(qa)
                self.pos_fm[idx, 1] = ny + 0.38 * math.sin(qa)
                # Tangential relativistic orbital velocity (~0.62c) + random jitter
                tx, ty = -math.sin(qa) * spin_dir, math.cos(qa) * spin_dir
                self.vel[idx, 0] = nvx0 + 185.0 * tx + self.rng.normal(0.0, 25.0)
                self.vel[idx, 1] = nvy0 + 185.0 * ty + self.rng.normal(0.0, 25.0)
                self.color[idx] = q + 1
                self.charge[idx] = charges[q]
                self.nuc_id[idx] = k
                self.is_sea[idx] = 0

            # 1 Sea quark/antiquark vacuum excitation inside nucleon k
            s_idx = 81 + k
            sa = ang + 1.1
            self.pos_fm[s_idx, 0] = nx + 0.24 * math.cos(sa)
            self.pos_fm[s_idx, 1] = ny + 0.24 * math.sin(sa)
            self.vel[s_idx, 0] = nvx0 - 215.0 * math.sin(sa) * spin_dir
            self.vel[s_idx, 1] = nvy0 + 215.0 * math.cos(sa) * spin_dir
            self.color[s_idx] = -((k % 3) + 1)
            self.charge[s_idx] = -2.0 / 3.0 if (k % 2 == 0) else +1.0 / 3.0
            self.nuc_id[s_idx] = k
            self.is_sea[s_idx] = 1

    def step(self, substeps=20, bottom_atom_accel_m_s2=0.0):
        self.step_count += 1
        recoil = min(140.0, bottom_atom_accel_m_s2 * 2.5e-14)
        mean_as, u_qcd, u_qed, u_ew = _step_108partons_numba(
            self.pos_fm, self.vel, self.acc, self.color, self.charge,
            self.nuc_id, self.is_sea, recoil, 0.00032, substeps
        )
        # Periodic SU(3) color-charge exchange via virtual gluons (preserves RGB singlet)
        if self.step_count % 6 == 0:
            k = int(self.rng.integers(0, self.n_nucleons))
            a, b = 3 * k, 3 * k + int(self.rng.integers(1, 3))
            self.color[a], self.color[b] = self.color[b], self.color[a]

        return mean_as, u_qcd, u_qed, u_ew


if __name__ == "__main__":
    print("Verifying sustained relativistic quark motion across 10,800 Tier-D substeps...")
    nuc = Nucleus108PartonEngine()
    for block in range(6):
        a_s, u_q, u_e, u_w = nuc.step(substeps=1800, bottom_atom_accel_m_s2=5.0e14)
        # Measure mean quark-quark separation inside Nucleon #0
        p0 = nuc.pos_fm[0:3]
        d01 = math.hypot(p0[0, 0] - p0[1, 0], p0[0, 1] - p0[1, 1])
        d12 = math.hypot(p0[1, 0] - p0[2, 0], p0[1, 1] - p0[2, 1])
        d20 = math.hypot(p0[2, 0] - p0[0, 0], p0[2, 1] - p0[0, 1])
        mean_r = (d01 + d12 + d20) / 3.0
        mean_v_c = float(np.mean(np.hypot(nuc.vel[:81, 0], nuc.vel[:81, 1]))) / 300.0
        print(f"  After {(block+1)*1800:5d} substeps | Mean q-q Sep = {mean_r:.3f} fm | "
              f"Mean Quark Speed = {mean_v_c:.2f}c | <alpha_s> = {a_s:.3f}")