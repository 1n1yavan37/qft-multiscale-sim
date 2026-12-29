"""
main_app.py
===========
60 FPS Universe-Sandbox-2-Style Fullscreen 17-Decade Multiscale QFT Simulator
with Integrated Offline First-Principles MP4 Video Baker Launcher.

Run:
    python main_app.py
"""

import os
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import sys
import math
import time
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets, QtGui

from qft_fundamentals import (
    Constants,
    qcd_alpha_s_r,
    qed_alpha_em_r,
    evaluate_four_forces_vs_radius,
    AtomicOrbitalQED,
)
from emergence_bridge import (
    EmergentBallWallSystem,
    pair_potential_total_J,
)
from multiscale_engines import (
    MacroBallWallEngine,
    AtomicInterfaceEngine,
    OrbitalQuantumEngine,
    NuclearEngine,
    QuarkGluonEngine,
)
from hpc_studio_window import HPCStudioWindow

# =============================================================================
# CROSS-VERSION QT5 / QT6 / PYSIDE6 COMPATIBILITY
# =============================================================================
_PEN_STYLE = getattr(QtCore.Qt, "PenStyle", QtCore.Qt)
_ORIENT = getattr(QtCore.Qt, "Orientation", QtCore.Qt)
_MOUSE_BTN = getattr(QtCore.Qt, "MouseButton", QtCore.Qt)
_KEY = getattr(QtCore.Qt, "Key", QtCore.Qt)
_RH = getattr(QtGui.QPainter, "RenderHint", QtGui.QPainter)
_COMP = getattr(QtGui.QPainter, "CompositionMode", QtGui.QPainter)
_IMG_FMT_RGBA = getattr(QtGui.QImage, "Format", QtGui.QImage).Format_RGBA8888
_NO_PEN = _PEN_STYLE.NoPen
_SOLID_LINE = _PEN_STYLE.SolidLine
_DASH_LINE = _PEN_STYLE.DashLine
_DOT_LINE = _PEN_STYLE.DotLine
_COMP_PLUS = _COMP.CompositionMode_Plus


def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def smoothstep(e0, e1, x):
    if abs(e1 - e0) < 1e-12:
        return 1.0 if x >= e1 else 0.0
    t = clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def band_opacity(ls, hi_out, hi_in, lo_in, lo_out):
    w_hi = 1.0 - smoothstep(hi_in, hi_out, ls) if hi_out > hi_in else 1.0
    w_lo = smoothstep(lo_out, lo_in, ls) if lo_in > lo_out else 1.0
    return w_hi * w_lo


def format_si_length(val_m):
    if val_m >= 1.0:
        return f"{val_m:.2f} m"
    elif val_m >= 1e-2:
        return f"{val_m * 1e2:.2f} cm"
    elif val_m >= 1e-3:
        return f"{val_m * 1e3:.2f} mm"
    elif val_m >= 1e-6:
        return f"{val_m * 1e6:.2f} µm"
    elif val_m >= 1e-9:
        return f"{val_m * 1e9:.2f} nm ({val_m * 1e10:.1f} Å)"
    elif val_m >= 1e-11:
        return f"{val_m * 1e10:.3f} Å"
    elif val_m >= 1e-13:
        return f"{val_m * 1e12:.2f} pm"
    elif val_m >= 1e-16:
        return f"{val_m * 1e15:.3f} fm"
    else:
        return f"{val_m * 1e18:.2f} am"


def format_power10_label(exp_k):
    labels = {
        -1: "10 cm", -2: "1 cm", -3: "1 mm", -4: "100 µm", -5: "10 µm",
        -6: "1 µm", -7: "100 nm", -8: "10 nm", -9: "1 nm (10 Å)", -10: "1 Å",
        -11: "10 pm", -12: "1 pm", -13: "100 fm", -14: "10 fm", -15: "1 fm", -16: "0.1 fm",
    }
    return labels.get(exp_k, f"10^{exp_k} m")


# =============================================================================
# PRE-BAKED SPRITE & VOLUMETRIC QUANTUM CLOUD GENERATOR
# =============================================================================
class SpriteBank:
    def __init__(self):
        self.orbital_cache = {}
        self.sp_si_atom = self.make_sphere_sprite(QtGui.QColor(255, 162, 92), size=96)
        self.sp_proton = self.make_sphere_sprite(QtGui.QColor(235, 68, 78), size=96)
        self.sp_neutron = self.make_sphere_sprite(QtGui.QColor(148, 162, 182), size=96)
        self.sp_nuc_dot = self.make_glow_sprite(QtGui.QColor(255, 85, 100), size=64, core_white=True)
        self.sp_impact_glow = self.make_glow_sprite(QtGui.QColor(255, 130, 55), size=160, core_white=True)

        quark_colors = {
            1: QtGui.QColor(255, 72, 72),
            2: QtGui.QColor(68, 245, 120),
            3: QtGui.QColor(72, 162, 255),
            -1: QtGui.QColor(0, 229, 255),
            -2: QtGui.QColor(255, 115, 200),
            -3: QtGui.QColor(245, 245, 120),
        }
        self.sp_quarks = {c: self.make_sphere_sprite(col, size=64, glow=True) for c, col in quark_colors.items()}
        self.sp_quark_glows = {c: self.make_glow_sprite(col, size=96, core_white=False) for c, col in quark_colors.items()}
        self.set_ball_color(QtGui.QColor(56, 152, 255))

    def set_ball_color(self, color: QtGui.QColor):
        self.ball_color = QtGui.QColor(color)
        self.sp_ball_hi = self.make_sphere_sprite(self.ball_color, size=320, rim_boost=True)
        c_al = QtGui.QColor(
            min(255, self.ball_color.red() + 40),
            min(255, self.ball_color.green() + 40),
            min(255, self.ball_color.blue() + 40),
        )
        self.sp_al_atom = self.make_sphere_sprite(c_al, size=96)

    @staticmethod
    def make_sphere_sprite(base_c: QtGui.QColor, size=128, glow=False, rim_boost=False):
        pm = QtGui.QPixmap(size, size)
        pm.fill(QtGui.QColor(0, 0, 0, 0))
        p = QtGui.QPainter(pm)
        p.setRenderHint(_RH.Antialiasing, True)

        pad = size * (0.14 if glow else 0.04)
        rad = size * 0.5 - pad
        cx = cy = size * 0.5

        if glow:
            g_out = QtGui.QRadialGradient(cx, cy, size * 0.5)
            g_out.setColorAt(0.0, QtGui.QColor(base_c.red(), base_c.green(), base_c.blue(), 165))
            g_out.setColorAt(0.55, QtGui.QColor(base_c.red(), base_c.green(), base_c.blue(), 65))
            g_out.setColorAt(1.0, QtGui.QColor(base_c.red(), base_c.green(), base_c.blue(), 0))
            p.setPen(_NO_PEN)
            p.setBrush(g_out)
            p.drawEllipse(QtCore.QPointF(cx, cy), size * 0.5, size * 0.5)

        grad = QtGui.QRadialGradient(
            QtCore.QPointF(cx, cy), rad, QtCore.QPointF(cx - rad * 0.34, cy - rad * 0.34)
        )
        grad.setColorAt(0.00, QtGui.QColor(min(255, base_c.red() + 150), min(255, base_c.green() + 150), min(255, base_c.blue() + 150), 255))
        grad.setColorAt(0.28, QtGui.QColor(base_c.red(), base_c.green(), base_c.blue(), 250))
        grad.setColorAt(0.84, QtGui.QColor(int(base_c.red() * 0.22), int(base_c.green() * 0.22), int(base_c.blue() * 0.27), 250))
        grad.setColorAt(1.00, QtGui.QColor(
            min(255, int(base_c.red() * 0.65 + (65 if rim_boost else 35))),
            min(255, int(base_c.green() * 0.65 + (75 if rim_boost else 40))),
            min(255, int(base_c.blue() * 0.72 + (85 if rim_boost else 45))), 245
        ))

        p.setPen(QtGui.QPen(QtGui.QColor(230, 244, 255, 130), max(1.0, size * 0.012)))
        p.setBrush(grad)
        p.drawEllipse(QtCore.QPointF(cx, cy), rad, rad)
        p.end()
        return pm

    @staticmethod
    def make_glow_sprite(base_c: QtGui.QColor, size=128, core_white=True):
        pm = QtGui.QPixmap(size, size)
        pm.fill(QtGui.QColor(0, 0, 0, 0))
        p = QtGui.QPainter(pm)
        p.setRenderHint(_RH.Antialiasing, True)
        cx = cy = size * 0.5
        grad = QtGui.QRadialGradient(cx, cy, size * 0.5)
        if core_white:
            grad.setColorAt(0.0, QtGui.QColor(255, 252, 240, 230))
            grad.setColorAt(0.25, QtGui.QColor(base_c.red(), base_c.green(), base_c.blue(), 175))
        else:
            grad.setColorAt(0.0, QtGui.QColor(base_c.red(), base_c.green(), base_c.blue(), 155))
        grad.setColorAt(0.62, QtGui.QColor(base_c.red(), base_c.green(), base_c.blue(), 55))
        grad.setColorAt(1.0, QtGui.QColor(base_c.red(), base_c.green(), base_c.blue(), 0))
        p.setPen(_NO_PEN)
        p.setBrush(grad)
        p.drawEllipse(QtCore.QPointF(cx, cy), size * 0.5, size * 0.5)
        p.end()
        return pm

    def get_orbital_cloud_sprite(self, n, l, m, z_eff, mode, tint="al"):
        key = (n, l, m, round(z_eff, 2), mode, tint)
        if key in self.orbital_cache:
            return self.orbital_cache[key]

        orb = AtomicOrbitalQED(n=n, l=l, m=m, z_eff=z_eff)
        ev = orb.expectation_values()
        res = 200
        half_ext_m = ev["mean_r_m"] * 2.55

        if mode == "momentum":
            p_max = ev["rms_p_si"] * 3.1
            grid = np.linspace(-p_max, p_max, res)
            PX, PZ = np.meshgrid(grid, -grid)
            P = np.sqrt(PX * PX + PZ * PZ + 1e-60)
            TH = np.arccos(np.clip(PZ / P, -1.0, 1.0))
            PH = np.where(PX >= 0.0, 0.0, math.pi)
            dens = (orb.radial_momentum_density(P) / np.maximum(P * P, 1e-60)) * (orb.angular_real(TH, PH) ** 2)
        else:
            grid = np.linspace(-half_ext_m, half_ext_m, res)
            X, Z = np.meshgrid(grid, -grid)
            dens = orb.position_density_3d(X, np.zeros_like(X), Z)

        norm = np.clip(dens / max(float(np.max(dens)), 1e-60), 0.0, 1.0)
        glow = np.power(norm, 0.44)
        u = np.linspace(-1.0, 1.0, res)
        UX, UY = np.meshgrid(u, u)
        edge_mask = np.clip((1.0 - np.sqrt(UX * UX + UY * UY)) / 0.18, 0.0, 1.0)
        glow *= edge_mask * edge_mask * (3.0 - 2.0 * edge_mask)

        rgba = np.zeros((res, res, 4), dtype=np.uint8)
        if mode == "momentum":
            r_ch = np.clip(255.0 * np.power(glow, 0.65), 0, 255)
            g_ch = np.clip(165.0 * np.power(glow, 1.05) + 80.0 * norm, 0, 255)
            b_ch = np.clip(110.0 * np.power(glow, 0.85) + 145.0 * np.power(1.0 - norm, 2.0) * glow, 0, 255)
        elif tint == "si":
            r_ch = np.clip(255.0 * np.power(glow, 0.65), 0, 255)
            g_ch = np.clip(178.0 * np.power(glow, 0.85) + 75.0 * norm, 0, 255)
            b_ch = np.clip(85.0 * glow + 150.0 * (norm ** 1.6), 0, 255)
        else:
            r_ch = np.clip(65.0 * glow + 185.0 * (norm ** 1.5), 0, 255)
            g_ch = np.clip(195.0 * np.power(glow, 0.78) + 60.0 * norm, 0, 255)
            b_ch = np.clip(255.0 * np.power(glow, 0.60), 0, 255)

        rgba[..., 0] = r_ch.astype(np.uint8)
        rgba[..., 1] = g_ch.astype(np.uint8)
        rgba[..., 2] = b_ch.astype(np.uint8)
        rgba[..., 3] = np.clip(225.0 * glow, 0, 255).astype(np.uint8)

        qimg = QtGui.QImage(np.ascontiguousarray(rgba).tobytes(), res, res, res * 4, _IMG_FMT_RGBA)
        pm = QtGui.QPixmap.fromImage(qimg)
        self.orbital_cache[key] = (pm, half_ext_m)
        return pm, half_ext_m


# =============================================================================
# ULTRA-FAST NATIVE FULLSCREEN MULTISCALE RENDERER WIDGET (60 FPS)
# =============================================================================
class MultiscaleCanvas(QtWidgets.QWidget):
    zoomDelta = QtCore.pyqtSignal(float)
    clickedPx = QtCore.pyqtSignal(float, float)
    resized = QtCore.pyqtSignal()

    def __init__(self, app_ref):
        super().__init__()
        self.app = app_ref
        self.setAutoFillBackground(False)
        self.ring_font = QtGui.QFont("Segoe UI", 9)

    def wheelEvent(self, ev):
        if hasattr(ev, "pixelDelta") and not ev.pixelDelta().isNull():
            step = -ev.pixelDelta().y() * 0.0044
        else:
            dy = ev.angleDelta().y() if hasattr(ev, "angleDelta") else ev.delta()
            step = -dy * 0.0017
        if abs(step) > 1e-6:
            self.zoomDelta.emit(clamp(step, -0.45, 0.45))
            ev.accept()
            return
        super().wheelEvent(ev)

    def mousePressEvent(self, ev):
        if ev.button() == _MOUSE_BTN.LeftButton:
            pos = ev.position() if hasattr(ev, "position") else ev.localPos()
            self.clickedPx.emit(float(pos.x()), float(pos.y()))
            ev.accept()
            return
        super().mousePressEvent(ev)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.resized.emit()

    def paintEvent(self, _ev):
        app = self.app
        W = max(self.width(), 1)
        H = max(self.height(), 1)
        cx_px, cy_px = W * 0.5, H * 0.5

        ls = app.log_scale
        H_m = 10.0 ** ls
        px_per_m = (H * 0.5) / H_m

        p = QtGui.QPainter(self)
        p.setRenderHint(_RH.SmoothPixmapTransform, True)
        p.setRenderHint(_RH.Antialiasing, True)
        p.fillRect(0, 0, W, H, QtGui.QColor(4, 7, 12))

        a_macro = band_opacity(ls,   0.0,   -0.5,  -7.55, -8.45)
        a_atom  = band_opacity(ls,  -7.75,  -8.45, -9.25, -9.95)
        a_orb   = band_opacity(ls,  -8.95,  -9.45, -10.85, -12.65)
        a_nuc   = band_opacity(ls, -12.75, -13.60, -14.55, -15.20)
        a_quark = band_opacity(ls, -14.35, -14.85, -17.00, -17.50)

        # 1. Powers-of-10 Expanding Metric Rings
        if app.show_scale_rings:
            k_min = int(math.floor(ls - 1.35))
            k_max = int(math.ceil(ls + 0.55))
            p.setFont(self.ring_font)
            p.setBrush(QtGui.QBrush(QtGui.QColor(0, 0, 0, 0)))
            for k in range(k_min, k_max + 1):
                r_px = (10.0 ** k) * px_per_m
                if 24.0 < r_px < max(W, H) * 0.92:
                    a_in = smoothstep(24.0, 95.0, r_px)
                    a_out = 1.0 - smoothstep(max(W, H) * 0.55, max(W, H) * 0.90, r_px)
                    alpha = int(52 * a_in * a_out)
                    if alpha > 2:
                        p.setPen(QtGui.QPen(QtGui.QColor(95, 168, 255, alpha), 1.0, _SOLID_LINE))
                        p.drawEllipse(QtCore.QPointF(cx_px, cy_px), r_px, r_px)
                        if r_px < H * 0.48:
                            p.setPen(QtGui.QColor(135, 200, 255, min(200, alpha * 3)))
                            p.drawText(int(cx_px - 36), int(cy_px - r_px - 4), 72, 16, 0x0004, format_power10_label(k))

        if a_macro > 0.005:
            self._paint_tier4_macro(p, W, H, cx_px, cy_px, px_per_m, ls, a_macro)
        if a_atom > 0.008 or a_orb > 0.008:
            self._paint_tiers_3_and_2(p, W, H, cx_px, cy_px, px_per_m, a_atom, a_orb)
        if a_nuc > 0.008 or a_quark > 0.008:
            self._paint_tiers_1_and_0(p, W, H, cx_px, cy_px, px_per_m, a_nuc, a_quark)

        p.end()

    def _paint_tier4_macro(self, p, W, H, cx_px, cy_px, px_per_m, ls, a_macro):
        app = self.app
        mac = app.macro
        cam_x, cam_y = app.macro_camera_center()

        bx = cx_px + (mac.x - cam_x) * px_per_m
        by = cy_px - (mac.y - cam_y) * px_per_m
        br = mac.R * px_per_m
        wx = cx_px + (mac.wall_x - cam_x) * px_per_m
        fy = cy_px - (mac.floor_y - cam_y) * px_per_m

        p.save()
        p.setOpacity(a_macro)

        if fy < H + 40 and br < H * 3.0:
            p.fillRect(QtCore.QRectF(0, fy, W, H - fy + 10), QtGui.QColor(20, 26, 36))
            p.setPen(QtGui.QPen(QtGui.QColor(82, 108, 142, 160), 1.5))
            p.drawLine(QtCore.QPointF(0, fy), QtCore.QPointF(min(wx, W), fy))

        if wx < W + 20:
            wl = max(wx, -10.0)
            w_grad = QtGui.QLinearGradient(wl, 0, wl + 180.0, 0)
            w_grad.setColorAt(0.0, QtGui.QColor(255, 168, 96, 235))
            w_grad.setColorAt(0.18, QtGui.QColor(175, 92, 46, 225))
            w_grad.setColorAt(1.0, QtGui.QColor(38, 24, 20, 230))
            p.fillRect(QtCore.QRectF(wl, 0, W - wl + 20, H), w_grad)
            p.setPen(QtGui.QPen(QtGui.QColor(255, 206, 140), 2.0))
            p.drawLine(QtCore.QPointF(wx, 0), QtCore.QPointF(wx, H))

        a_trail = 1.0 - smoothstep(-1.5, -2.8, ls)
        if a_trail > 0.02 and len(mac.trail_x) > 1:
            p.save()
            p.setOpacity(a_macro * a_trail)
            p.setPen(QtGui.QPen(QtGui.QColor(115, 195, 255, 130), 1.6))
            pts = [
                QtCore.QPointF(cx_px + (tx - cam_x) * px_per_m, cy_px - (ty - cam_y) * px_per_m)
                for tx, ty in zip(mac.trail_x, mac.trail_y)
            ]
            p.drawPolyline(QtGui.QPolygonF(pts))
            p.restore()

        p.save()
        p.setClipRect(QtCore.QRectF(0, 0, max(0.0, min(wx, float(W))), float(H)))
        if br < H * 2.2:
            dst = QtCore.QRectF(bx - br * 1.04, by - br * 1.04, br * 2.08, br * 2.08)
            p.drawPixmap(dst, app.sprites.sp_ball_hi, QtCore.QRectF(app.sprites.sp_ball_hi.rect()))
        else:
            bc = app.sprites.ball_color
            surf_x = min(bx + br, wx)
            if surf_x > 0:
                s_grad = QtGui.QLinearGradient(surf_x, 0, surf_x - W * 0.6, 0)
                s_grad.setColorAt(0.0, QtGui.QColor(min(255, bc.red() + 45), min(255, bc.green() + 45), min(255, bc.blue() + 45), 220))
                s_grad.setColorAt(0.45, QtGui.QColor(bc.red(), bc.green(), bc.blue(), 170))
                s_grad.setColorAt(1.0, QtGui.QColor(int(bc.red() * 0.25), int(bc.green() * 0.25), int(bc.blue() * 0.30), 155))
                p.fillRect(QtCore.QRectF(0, 0, min(surf_x, float(W)), float(H)), s_grad)
                if surf_x < W:
                    p.setPen(QtGui.QPen(QtGui.QColor(225, 240, 255, 210), 2.0))
                    p.drawLine(QtCore.QPointF(surf_x, 0), QtCore.QPointF(surf_x, H))
        p.restore()

        if mac.coupling["in_contact"]:
            stress = min(1.0, mac.wall_force_N / 850.0)
            gr = 55.0 + 130.0 * stress
            p.save()
            p.setCompositionMode(_COMP_PLUS)
            p.setOpacity(a_macro * stress)
            p.drawPixmap(QtCore.QRectF(wx - gr, by - gr, 2.0 * gr, 2.0 * gr),
                         app.sprites.sp_impact_glow, QtCore.QRectF(app.sprites.sp_impact_glow.rect()))
            p.restore()
            if a_trail > 0.05:
                flen = min(220.0, 35.0 + mac.wall_force_N * 0.14)
                p.setPen(QtGui.QPen(QtGui.QColor(255, 85, 85, int(235 * a_trail)), 3.2))
                p.drawLine(QtCore.QPointF(wx, by), QtCore.QPointF(wx - flen, by))

        a_grain = band_opacity(ls, -5.8, -6.9, -7.8, -8.4)
        if a_grain > 0.02:
            p.setPen(QtGui.QPen(QtGui.QColor(165, 215, 255, int(38 * a_grain)), 1.0))
            for gx in range(0, W, 24):
                p.drawLine(gx, 0, gx, H)
            for gy in range(0, H, 24):
                p.drawLine(0, gy, W, gy)

        if br < H * 0.65:
            p.setPen(QtGui.QPen(QtGui.QColor(255, 215, 0, 200), 1.8))
            p.setBrush(QtGui.QBrush(QtGui.QColor(0, 0, 0, 0)))
            p.drawEllipse(QtCore.QPointF(bx, by), max(14.0, br + 6.0), max(14.0, br + 6.0))
        p.restore()

    def _paint_tiers_3_and_2(self, p, W, H, cx_px, cy_px, px_per_m, a_atom, a_orb):
        app = self.app
        lat = app.lattice
        cam_x, cam_y = app.cam_atom_m[0], app.cam_atom_m[1]
        at_wall = app.is_ball_near_wall()

        tile_w_al = 6.0 * lat.r0_al * 0.866
        tile_h_al = 6.0 * lat.r0_al
        tile_w_si = 6.0 * lat.r0_si * 0.866
        tile_h_si = 6.0 * lat.r0_si * 1.12

        half_w_m = (W * 0.5) / px_per_m
        half_h_m = (H * 0.5) / px_per_m

        ty_al_min = max(-4, int(math.floor((cam_y - half_h_m) / tile_h_al)) - 1)
        ty_al_max = min(4, int(math.ceil((cam_y + half_h_m) / tile_h_al)) + 1)
        tx_al_min = max(-4, int(math.floor((cam_x - half_w_m) / tile_w_al)) - 1)
        tx_al_max = 0 if at_wall else min(4, int(math.ceil((cam_x + half_w_m) / tile_w_al)) + 1)

        if a_atom > 0.04:
            p.save()
            p.setOpacity(a_atom)
            if lat.n_bond > 0:
                p.setPen(QtGui.QPen(QtGui.QColor(135, 190, 240, 80), 1.3))
                pts = lat.bond_links[:lat.n_bond * 2]
                lines = []
                for ty in range(max(-1, ty_al_min), min(1, ty_al_max) + 1):
                    oy = ty * tile_h_al
                    for k in range(0, len(pts), 2):
                        if not at_wall and pts[k, 0] > 0.0:
                            continue
                        x0 = cx_px + (pts[k, 0] - cam_x) * px_per_m
                        y0 = cy_px - (pts[k, 1] + oy - cam_y) * px_per_m
                        x1 = cx_px + (pts[k + 1, 0] - cam_x) * px_per_m
                        y1 = cy_px - (pts[k + 1, 1] + oy - cam_y) * px_per_m
                        if -50 < x0 < W + 50 and -50 < y0 < H + 50:
                            lines.append(QtCore.QLineF(x0, y0, x1, y1))
                if lines:
                    p.drawLines(lines)

            if at_wall and lat.n_cp > 0:
                p.setPen(QtGui.QPen(QtGui.QColor(88, 185, 255, 120), 1.4))
                pts = lat.cp_links[:lat.n_cp * 2]
                lines = [
                    QtCore.QLineF(
                        cx_px + (pts[k, 0] - cam_x) * px_per_m,
                        cy_px - (pts[k, 1] + ty * tile_h_al - cam_y) * px_per_m,
                        cx_px + (pts[k + 1, 0] - cam_x) * px_per_m,
                        cy_px - (pts[k + 1, 1] + ty * tile_h_al - cam_y) * px_per_m,
                    )
                    for ty in range(max(-1, ty_al_min), min(1, ty_al_max) + 1)
                    for k in range(0, len(pts), 2)
                ]
                if lines:
                    p.drawLines(lines)

            if at_wall and lat.n_pauli > 0:
                p.setPen(QtGui.QPen(QtGui.QColor(255, 120, 62, 220), 2.5))
                pts = lat.pauli_links[:lat.n_pauli * 2]
                lines = [
                    QtCore.QLineF(
                        cx_px + (pts[k, 0] - cam_x) * px_per_m,
                        cy_px - (pts[k, 1] + ty * tile_h_al - cam_y) * px_per_m,
                        cx_px + (pts[k + 1, 0] - cam_x) * px_per_m,
                        cy_px - (pts[k + 1, 1] + ty * tile_h_al - cam_y) * px_per_m,
                    )
                    for ty in range(max(-1, ty_al_min), min(1, ty_al_max) + 1)
                    for k in range(0, len(pts), 2)
                ]
                if lines:
                    p.drawLines(lines)
            p.restore()

        visible_atoms = []
        margin = max(90.0, 2.5e-10 * px_per_m)

        pos_al = lat.pos[:36]
        for tx in range(tx_al_min, tx_al_max + 1):
            ox = tx * tile_w_al
            for ty in range(ty_al_min, ty_al_max + 1):
                oy = ty * tile_h_al
                is_home = (tx == 0 and ty == 0)
                for i in range(36):
                    sx = cx_px + (pos_al[i, 0] + ox - cam_x) * px_per_m
                    if sx < -margin or sx > W + margin:
                        continue
                    sy = cy_px - (pos_al[i, 1] + oy - cam_y) * px_per_m
                    if sy < -margin or sy > H + margin:
                        continue
                    visible_atoms.append((sx, sy, 0, is_home and (i == app.locked_atom_idx)))

        if at_wall:
            tx_si_max = min(4, int(math.ceil((cam_x + half_w_m) / tile_w_si)) + 1)
            ty_si_min = max(-4, int(math.floor((cam_y - half_h_m) / tile_h_si)) - 1)
            ty_si_max = min(4, int(math.ceil((cam_y + half_h_m) / tile_h_si)) + 1)
            pos_si = lat.pos[36:72]
            for tx in range(0, tx_si_max + 1):
                ox = tx * tile_w_si
                for ty in range(ty_si_min, ty_si_max + 1):
                    oy = ty * tile_h_si
                    is_home = (tx == 0 and ty == 0)
                    for i in range(36):
                        sx = cx_px + (pos_si[i, 0] + ox - cam_x) * px_per_m
                        if sx < -margin or sx > W + margin:
                            continue
                        sy = cy_px - (pos_si[i, 1] + oy - cam_y) * px_per_m
                        if sy < -margin or sy > H + margin:
                            continue
                        visible_atoms.append((sx, sy, 1, is_home and ((i + 36) == app.locked_atom_idx)))

        if a_orb > 0.01:
            orb = app.orbital
            mode = app.quantum_view_mode
            sh_n, sh_l, sh_m = orb.orbital.n, orb.orbital.l, orb.orbital.m
            z_al = orb.orbital.z_eff if orb.atom.Z == 13 else orb.orbital.z_eff - 0.22
            z_si = z_al + 0.22

            pm_al, ext_al = app.sprites.get_orbital_cloud_sprite(sh_n, sh_l, sh_m, z_al, mode, tint="al")
            pm_si, ext_si = app.sprites.get_orbital_cloud_sprite(sh_n, sh_l, sh_m, z_si, mode, tint="si")

            strain = app.macro.coupling["orbital_overlap_strain"]
            squeeze_x = 1.0 - 0.55 * min(strain, 0.35) if mode != "momentum" else 1.0
            heis_scale = (
                clamp(orb.wavepacket.delta_p_min / max(orb.exp_vals["delta_p_x_si"], 1e-30), 0.35, 2.8)
                if mode == "momentum" else 1.0
            )
            breathe = 1.0 + 0.025 * math.sin(orb.phase)
            r_al_px = ext_al * px_per_m * heis_scale * breathe
            r_si_px = ext_si * px_per_m * heis_scale * breathe

            p.save()
            p.setCompositionMode(_COMP_PLUS)
            src_al = QtCore.QRectF(pm_al.rect())
            src_si = QtCore.QRectF(pm_si.rect())
            for sx, sy, sp_id, is_locked in visible_atoms:
                r_px = r_al_px if sp_id == 0 else r_si_px
                if sx + r_px < 0 or sx - r_px > W or sy + r_px < 0 or sy - r_px > H:
                    continue
                p.setOpacity(a_orb * (1.0 if is_locked else 0.72))
                rx = r_px * squeeze_x
                p.drawPixmap(QtCore.QRectF(sx - rx, sy - r_px, 2.0 * rx, 2.0 * r_px),
                             pm_al if sp_id == 0 else pm_si, src_al if sp_id == 0 else src_si)
            p.restore()

            locked_sx = cx_px + (lat.pos[app.locked_atom_idx, 0] - cam_x) * px_per_m
            locked_sy = cy_px - (lat.pos[app.locked_atom_idx, 1] - cam_y) * px_per_m

            p.save()
            p.setOpacity(a_orb)
            nuc_src = QtCore.QRectF(app.sprites.sp_nuc_dot.rect())
            for sx, sy, _sp, is_locked in visible_atoms:
                if -20 < sx < W + 20 and -20 < sy < H + 20:
                    nr = 10.0 if is_locked else 6.0
                    p.drawPixmap(QtCore.QRectF(sx - nr, sy - nr, 2.0 * nr, 2.0 * nr), app.sprites.sp_nuc_dot, nuc_src)

            if mode != "momentum":
                p.setPen(QtGui.QPen(QtGui.QColor(120, 210, 255, 130), 1.3))
                plines = [
                    QtCore.QLineF(
                        locked_sx, locked_sy,
                        locked_sx + px_m * squeeze_x * px_per_m,
                        locked_sy - py_m * px_per_m,
                    )
                    for px_m, py_m in app.orb_photon_ends
                ]
                if plines:
                    p.drawLines(plines)

            if mode == "dual" or (app.paused and mode == "momentum"):
                p.setPen(QtGui.QPen(QtGui.QColor(255, 215, 0, 195), 1.6))
                v_scale = (orb.exp_vals["mean_r_m"] * 0.36) / max(orb.exp_vals["rms_p_si"], 1e-30)
                heis_b = clamp(orb.wavepacket.delta_p_min / max(orb.exp_vals["delta_p_x_si"], 1e-30), 0.3, 3.2)
                vlines = []
                for k in range(0, min(len(orb.cx), 960), 22):
                    x0 = locked_sx + orb.cx[k] * squeeze_x * px_per_m
                    y0 = locked_sy - orb.cz[k] * px_per_m
                    vlines.append(QtCore.QLineF(
                        x0, y0,
                        x0 + orb.px[k] * v_scale * heis_b * px_per_m,
                        y0 - orb.pz[k] * v_scale * heis_b * px_per_m,
                    ))
                if vlines:
                    p.drawLines(vlines)

            h_r_px = orb.wavepacket.delta_x_m * px_per_m
            if 6.0 < h_r_px < max(W, H) * 0.9:
                p.setPen(QtGui.QPen(QtGui.QColor(80, 250, 123, 215), 2.0, _DOT_LINE))
                p.setBrush(QtGui.QBrush(QtGui.QColor(80, 250, 123, 18)))
                p.drawEllipse(QtCore.QPointF(locked_sx, locked_sy), h_r_px, h_r_px)
            p.restore()

        if a_atom > 0.01:
            atom_r_px = clamp(0.88e-10 * px_per_m, 4.5, 42.0)
            src_al = QtCore.QRectF(app.sprites.sp_al_atom.rect())
            src_si = QtCore.QRectF(app.sprites.sp_si_atom.rect())
            p.save()
            for sx, sy, sp_id, is_locked in visible_atoms:
                if sx + atom_r_px < 0 or sx - atom_r_px > W or sy + atom_r_px < 0 or sy - atom_r_px > H:
                    continue
                op = a_atom * (1.0 - 0.85 * a_orb) if is_locked else a_atom * (1.0 - 0.55 * a_orb)
                if op < 0.02:
                    continue
                p.setOpacity(op)
                p.drawPixmap(QtCore.QRectF(sx - atom_r_px, sy - atom_r_px, 2.0 * atom_r_px, 2.0 * atom_r_px),
                             app.sprites.sp_al_atom if sp_id == 0 else app.sprites.sp_si_atom,
                             src_al if sp_id == 0 else src_si)
                if is_locked and a_atom > 0.2:
                    p.setOpacity(a_atom)
                    p.setPen(QtGui.QPen(QtGui.QColor(255, 215, 0, 220), 2.0))
                    p.setBrush(QtGui.QBrush(QtGui.QColor(0, 0, 0, 0)))
                    p.drawEllipse(QtCore.QPointF(sx, sy), atom_r_px + 5.0, atom_r_px + 5.0)
            p.restore()

    def _paint_tiers_1_and_0(self, p, W, H, cx_px, cy_px, px_per_m, a_nuc, a_quark):
        app = self.app
        nuc = app.nucleus
        qeng = app.quarks
        px_per_fm = px_per_m * 1e-15

        cam_fm_x = app.cam_nuc_fm[0] + app.cam_quark_fm[0]
        cam_fm_y = app.cam_nuc_fm[1] + app.cam_quark_fm[1]

        if a_nuc > 0.02:
            ncx = cx_px - cam_fm_x * px_per_fm
            ncy = cy_px + cam_fm_y * px_per_fm
            nr_px = nuc.r_nuc_fm * px_per_fm
            if 6.0 < nr_px < max(W, H) * 2.5:
                p.save()
                p.setOpacity(a_nuc)
                p.setPen(QtGui.QPen(QtGui.QColor(189, 147, 249, 155), 1.8))
                p.setBrush(QtGui.QBrush(QtGui.QColor(189, 147, 249, 18)))
                p.drawEllipse(QtCore.QPointF(ncx, ncy), nr_px, nr_px)
                p.restore()

        a_pion = max(a_nuc, a_quark * 0.55)
        if a_pion > 0.02 and nuc.n_pion > 0:
            p.save()
            p.setOpacity(a_pion)
            p.setPen(QtGui.QPen(QtGui.QColor(255, 100, 125, 145), 1.8))
            pts = nuc.pion_links[:nuc.n_pion * 2]
            lines = []
            for k in range(0, len(pts), 2):
                x0 = cx_px + (pts[k, 0] - cam_fm_x) * px_per_fm
                y0 = cy_px - (pts[k, 1] - cam_fm_y) * px_per_fm
                x1 = cx_px + (pts[k + 1, 0] - cam_fm_x) * px_per_fm
                y1 = cy_px - (pts[k + 1, 1] - cam_fm_y) * px_per_fm
                if max(x0, x1) >= -40 and min(x0, x1) <= W + 40 and max(y0, y1) >= -40 and min(y0, y1) <= H + 40:
                    lines.append(QtCore.QLineF(x0, y0, x1, y1))
            if lines:
                p.drawLines(lines)
            p.restore()

        if a_nuc > 0.04 and nuc.n_qed > 0:
            p.save()
            p.setOpacity(a_nuc)
            p.setPen(QtGui.QPen(QtGui.QColor(88, 180, 255, 95), 1.2))
            pts = nuc.qed_links[:nuc.n_qed * 2]
            p.drawLines([
                QtCore.QLineF(
                    cx_px + (pts[k, 0] - cam_fm_x) * px_per_fm,
                    cy_px - (pts[k, 1] - cam_fm_y) * px_per_fm,
                    cx_px + (pts[k + 1, 0] - cam_fm_x) * px_per_fm,
                    cy_px - (pts[k + 1, 1] - cam_fm_y) * px_per_fm,
                )
                for k in range(0, len(pts), 2)
            ])
            p.restore()

        if a_quark > 0.01:
            bag_r_px = 0.841 * px_per_fm
            q_val_r = clamp(0.115 * px_per_fm, 7.0, 28.0)
            q_sea_r = clamp(0.068 * px_per_fm, 4.5, 16.0)
            q_pos_base = qeng.pos_fm

            p.save()
            for n_idx in range(len(nuc.pos_fm)):
                nx_px = cx_px + (nuc.pos_fm[n_idx, 0] - cam_fm_x) * px_per_fm
                ny_px = cy_px - (nuc.pos_fm[n_idx, 1] - cam_fm_y) * px_per_fm
                if nx_px + bag_r_px < -40 or nx_px - bag_r_px > W + 40 or ny_px + bag_r_px < -40 or ny_px - bag_r_px > H + 40:
                    continue

                is_locked_nuc = (n_idx == app.locked_nucleon_idx)
                is_p = bool(nuc.is_proton[n_idx])
                op = a_quark * (1.0 if is_locked_nuc else 0.78)
                p.setOpacity(op)

                ring_c = QtGui.QColor(255, 125, 115, 145) if is_p else QtGui.QColor(170, 195, 225, 145)
                fill_c = QtGui.QColor(255, 85, 85, 22) if is_p else QtGui.QColor(145, 168, 200, 22)
                p.setPen(QtGui.QPen(ring_c, 1.6))
                p.setBrush(QtGui.QBrush(fill_c))
                p.drawEllipse(QtCore.QPointF(nx_px, ny_px), bag_r_px, bag_r_px)

                cs, sn = (1.0, 0.0) if is_locked_nuc else (math.cos(n_idx * 2.3999632), math.sin(n_idx * 2.3999632))
                n_partons = 7 if is_locked_nuc else 5
                q_screen = [
                    (
                        nx_px + (q_pos_base[qi, 0] * cs - q_pos_base[qi, 1] * sn) * px_per_fm,
                        ny_px - (q_pos_base[qi, 0] * sn + q_pos_base[qi, 1] * cs) * px_per_fm,
                    )
                    for qi in range(n_partons)
                ]

                ym_x = (q_screen[0][0] + q_screen[1][0] + q_screen[2][0]) / 3.0
                ym_y = (q_screen[0][1] + q_screen[1][1] + q_screen[2][1]) / 3.0

                g_lines = [
                    QtCore.QLineF(q_screen[0][0], q_screen[0][1], ym_x, ym_y),
                    QtCore.QLineF(q_screen[1][0], q_screen[1][1], ym_x, ym_y),
                    QtCore.QLineF(q_screen[2][0], q_screen[2][1], ym_x, ym_y),
                    QtCore.QLineF(q_screen[3][0], q_screen[3][1], q_screen[4][0], q_screen[4][1]),
                ]
                if n_partons == 7:
                    g_lines.append(QtCore.QLineF(q_screen[5][0], q_screen[5][1], q_screen[6][0], q_screen[6][1]))
                p.setPen(QtGui.QPen(QtGui.QColor(255, 85, 60, 110), 6.5))
                p.drawLines(g_lines)
                p.setPen(QtGui.QPen(QtGui.QColor(255, 165, 115, 230), 2.2))
                p.drawLines(g_lines)

                if is_locked_nuc:
                    p.setPen(QtGui.QPen(QtGui.QColor(95, 190, 255, 125), 1.3))
                    p.drawLines([
                        QtCore.QLineF(q_screen[0][0], q_screen[0][1], q_screen[1][0], q_screen[1][1]),
                        QtCore.QLineF(q_screen[1][0], q_screen[1][1], q_screen[2][0], q_screen[2][1]),
                        QtCore.QLineF(q_screen[2][0], q_screen[2][1], q_screen[0][0], q_screen[0][1]),
                    ])
                    if qeng.weak_flash_active:
                        ia, ib = qeng.weak_flash_pair
                        p.setPen(QtGui.QPen(QtGui.QColor(255, 225, 70, 245), 3.0))
                        p.drawLine(QtCore.QPointF(q_screen[ia][0], q_screen[ia][1]),
                                   QtCore.QPointF(q_screen[ib][0], q_screen[ib][1]))

                for qi in range(n_partons):
                    qx_p, qy_p = q_screen[qi]
                    c_code = int(qeng.colors[qi])
                    qr = q_val_r if qi < 3 else q_sea_r
                    if app.paused and qi < 3:
                        p.save()
                        p.setCompositionMode(_COMP_PLUS)
                        p.setOpacity(op * 0.75)
                        gr = qr * 2.6
                        gm = app.sprites.sp_quark_glows[c_code]
                        p.drawPixmap(QtCore.QRectF(qx_p - gr, qy_p - gr, 2.0 * gr, 2.0 * gr), gm, QtCore.QRectF(gm.rect()))
                        p.restore()
                    sp_q = app.sprites.sp_quarks[c_code]
                    p.drawPixmap(QtCore.QRectF(qx_p - qr, qy_p - qr, 2.0 * qr, 2.0 * qr), sp_q, QtCore.QRectF(sp_q.rect()))

                    if is_locked_nuc and qi == app.locked_quark_idx:
                        hx_r = qeng.heisenberg_dx_m * px_per_m
                        if 8.0 < hx_r < max(W, H) * 0.85:
                            p.setPen(QtGui.QPen(QtGui.QColor(80, 250, 123, 215), 2.0, _DOT_LINE))
                            p.setBrush(QtGui.QBrush(QtGui.QColor(80, 250, 123, 18)))
                            p.drawEllipse(QtCore.QPointF(qx_p, qy_p), hx_r, hx_r)
                        p.setPen(QtGui.QPen(QtGui.QColor(255, 215, 0, 235), 2.0))
                        p.setBrush(QtGui.QBrush(QtGui.QColor(0, 0, 0, 0)))
                        p.drawEllipse(QtCore.QPointF(qx_p, qy_p), qr + 5.0, qr + 5.0)
            p.restore()

        if a_nuc > 0.01:
            n_r_px = clamp(0.80 * px_per_fm, 5.0, 95.0)
            src_p = QtCore.QRectF(app.sprites.sp_proton.rect())
            src_n = QtCore.QRectF(app.sprites.sp_neutron.rect())
            p.save()
            for idx in range(len(nuc.pos_fm)):
                sx = cx_px + (nuc.pos_fm[idx, 0] - cam_fm_x) * px_per_fm
                sy = cy_px - (nuc.pos_fm[idx, 1] - cam_fm_y) * px_per_fm
                if sx + n_r_px < 0 or sx - n_r_px > W or sy + n_r_px < 0 or sy - n_r_px > H:
                    continue
                is_locked = (idx == app.locked_nucleon_idx)
                op = a_nuc * (1.0 - 0.88 * a_quark)
                if op > 0.02:
                    p.setOpacity(op)
                    sp = app.sprites.sp_proton if nuc.is_proton[idx] == 1 else app.sprites.sp_neutron
                    p.drawPixmap(QtCore.QRectF(sx - n_r_px, sy - n_r_px, 2.0 * n_r_px, 2.0 * n_r_px),
                                 sp, src_p if nuc.is_proton[idx] == 1 else src_n)
                if is_locked and a_nuc > 0.25 and a_quark < 0.5:
                    p.setOpacity(a_nuc)
                    p.setPen(QtGui.QPen(QtGui.QColor(255, 215, 0, 225), 2.2))
                    p.setBrush(QtGui.QBrush(QtGui.QColor(0, 0, 0, 0)))
                    p.drawEllipse(QtCore.QPointF(sx, sy), n_r_px + 5.0, n_r_px + 5.0)
            p.restore()


# =============================================================================
# MAIN APPLICATION WINDOW
# =============================================================================
class MultiscaleQFTSimulator(QtWidgets.QMainWindow):
    LOG_MIN = -16.15
    LOG_MAX = -0.68

    GRAPH_META = [
        ("four_forces", "4-Force Hierarchy |V(r)| (17 Decades)"),
        ("running",     "Running Couplings: α_s(r) vs α_em(r)"),
        ("bond",        "QED ²⁷Al–²⁸Si Bond V(r) & Live Impact"),
        ("impact",      "Macro Energy & Wall Reaction Force"),
        ("heis_x",      "Heisenberg Position Wave |ψ(x)|²"),
        ("heis_p",      "Heisenberg Momentum Wave |ψ̃(p)|²"),
    ]

    BALL_COLORS = [
        ("Cobalt Blue",   QtGui.QColor(56, 152, 255)),
        ("Crimson Red",   QtGui.QColor(245, 76, 86)),
        ("Solar Gold",    QtGui.QColor(255, 198, 52)),
        ("Emerald",       QtGui.QColor(52, 218, 132)),
        ("Plasma Violet", QtGui.QColor(178, 118, 255)),
        ("Brushed Al",    QtGui.QColor(186, 206, 232)),
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("QFT Multiscale Universe Simulator — Ball → Atoms → Orbitals → Nucleus → Quarks")
        self.resize(1540, 920)
        self._apply_theme()

        self.bridge = EmergentBallWallSystem(ball_radius_m=0.025)
        self.macro = MacroBallWallEngine(self.bridge)
        self.lattice = AtomicInterfaceEngine(self.bridge)
        self.orbital = OrbitalQuantumEngine(self.bridge)
        self.nucleus = NuclearEngine(self.bridge.atom_ball)
        self.quarks = QuarkGluonEngine(is_proton=True)
        self.sprites = SpriteBank()

        self.log_scale = -0.78
        self.target_log_scale = -0.78
        self.locked_atom_idx = self.lattice.default_ball_atom_idx
        self.locked_nucleon_idx = 0
        self.locked_quark_idx = 0

        self.cam_atom_m = self.lattice.pos[self.locked_atom_idx].copy()
        self.cam_nuc_fm = np.array([0.0, 0.0], dtype=np.float64)
        self.cam_quark_fm = np.array([0.0, 0.0], dtype=np.float64)

        self.paused = False
        self.lock_on_camera = True
        self.show_scale_rings = True
        self.hud_hidden = False
        self.dock_collapsed = False
        self.menu_open = False
        self.quantum_view_mode = "position"

        self.rng = np.random.default_rng(137)
        self.orb_photon_count = 9
        self.orb_photon_ends = [(0.0, 0.0)] * self.orb_photon_count
        self.frame_counter = 0
        self.last_fps_t = time.perf_counter()
        self.fps_frames = 0
        self.baker_dialog = None

        self.t_hist, self.f_macro_hist = [], []
        self.ke_hist, self.uqed_hist, self.etot_hist = [], [], []
        self.graph_enabled = {k: False for k, _ in self.GRAPH_META}

        self._setup_canvas()
        self._setup_floating_hud()
        self._populate_static_theory_graphs()
        self._update_heisenberg_graphs()
        self._refresh_orbital_photons()
        self._update_breadcrumb()
        self._sync_zoom_ui()

        self.showMaximized()

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(16)

    def _apply_theme(self):
        self.setStyleSheet("""
            QMainWindow { background-color: #030508; color: #e6edf3; }
            QWidget { font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif; color: #e6edf3; font-size: 12px; }
            QFrame#HudPanel {
                background-color: rgba(13, 17, 23, 212);
                border: 1px solid rgba(88, 166, 255, 85); border-radius: 10px;
            }
            QFrame#HudPill {
                background-color: rgba(13, 17, 23, 200);
                border: 1px solid rgba(88, 166, 255, 75); border-radius: 14px;
            }
            QPushButton {
                background-color: rgba(33, 38, 45, 225);
                border: 1px solid rgba(90, 105, 125, 130);
                color: #e6edf3; padding: 5px 10px; border-radius: 6px; font-weight: 600;
            }
            QPushButton:hover { background-color: rgba(48, 56, 68, 240); border-color: #58a6ff; }
            QPushButton:checked { background-color: rgba(31, 111, 235, 235); border-color: #79c0ff; color: #ffffff; }
            QPushButton#MenuBtn {
                background-color: rgba(16, 22, 32, 225);
                border: 1px solid rgba(88, 166, 255, 130);
                color: #79c0ff; font-size: 13px; font-weight: 700; padding: 7px 12px; border-radius: 8px;
            }
            QPushButton#MenuBtn:hover { background-color: rgba(31, 111, 235, 200); color: #ffffff; }
            QPushButton#BakeBtn {
                background-color: rgba(35, 134, 54, 225);
                border: 1px solid rgba(86, 211, 100, 175);
                color: #ffffff; font-size: 13px; font-weight: 700; padding: 7px 12px; border-radius: 8px;
            }
            QPushButton#BakeBtn:hover { background-color: rgba(46, 160, 67, 245); }
            QSlider::groove:horizontal {
                border: 1px solid rgba(88, 166, 255, 70); height: 6px; background: rgba(1, 4, 9, 220); border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #58a6ff; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px;
            }
            QComboBox {
                background-color: rgba(1, 4, 9, 225);
                border: 1px solid rgba(88, 166, 255, 95);
                color: #ffd700; padding: 4px 8px; border-radius: 6px; font-weight: 600;
            }
            QCheckBox { spacing: 7px; padding: 2px 0; }
            QCheckBox::indicator {
                width: 15px; height: 15px; border-radius: 4px;
                border: 1px solid rgba(121, 192, 255, 160); background-color: rgba(1, 4, 9, 210);
            }
            QCheckBox::indicator:checked { background-color: #1f6feb; border-color: #79c0ff; }
        """)

    def _setup_canvas(self):
        self.root = QtWidgets.QWidget()
        self.setCentralWidget(self.root)
        lay = QtWidgets.QVBoxLayout(self.root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.canvas = MultiscaleCanvas(self)
        self.canvas.zoomDelta.connect(self.on_wheel_zoom)
        self.canvas.clickedPx.connect(self.on_canvas_clicked)
        self.canvas.resized.connect(self._layout_floating_hud)
        lay.addWidget(self.canvas)

    def _setup_floating_hud(self):
        parent = self.root

        # Top-Left Bar: Menu + Bake Video + Fullscreen + Eye + FPS
        self.top_left_bar = QtWidgets.QWidget(parent)
        self.top_left_bar.setAttribute(getattr(QtCore.Qt, "WidgetAttribute", QtCore.Qt).WA_TranslucentBackground)
        tl_lay = QtWidgets.QHBoxLayout(self.top_left_bar)
        tl_lay.setContentsMargins(0, 0, 0, 0)
        tl_lay.setSpacing(6)

        self.btn_menu = QtWidgets.QPushButton("☰ Graphs & Visuals")
        self.btn_menu.setObjectName("MenuBtn")
        self.btn_menu.setCheckable(True)
        self.btn_menu.clicked.connect(self.toggle_left_menu)

        self.btn_bake = QtWidgets.QPushButton("🎬 Bake Video")
        self.btn_bake.setObjectName("BakeBtn")
        self.btn_bake.setToolTip("Open Offline First-Principles All-Particle QFT Video Baker")
        self.btn_bake.clicked.connect(self.open_offline_baker)

        self.btn_fs = QtWidgets.QPushButton("⛶")
        self.btn_fs.setObjectName("MenuBtn")
        self.btn_fs.setToolTip("Toggle Fullscreen (F)")
        self.btn_fs.setFixedWidth(36)
        self.btn_fs.clicked.connect(self.toggle_fullscreen)

        self.btn_hide_hud = QtWidgets.QPushButton("👁")
        self.btn_hide_hud.setObjectName("MenuBtn")
        self.btn_hide_hud.setToolTip("Hide / Show Floating HUD (H)")
        self.btn_hide_hud.setFixedWidth(36)
        self.btn_hide_hud.clicked.connect(self.toggle_hud_visibility)

        self.fps_lbl = QtWidgets.QLabel("60 FPS")
        self.fps_lbl.setStyleSheet(
            "background-color: rgba(13, 17, 23, 195); border: 1px solid rgba(80, 250, 123, 100); "
            "color: #50fa7b; font-weight: 700; padding: 6px 8px; border-radius: 8px;"
        )

        for w in [self.btn_menu, self.btn_bake, self.btn_fs, self.btn_hide_hud, self.fps_lbl]:
            tl_lay.addWidget(w)
        self.top_left_bar.adjustSize()

        # Top-Right / Center Breadcrumb Pill
        self.top_pill = QtWidgets.QFrame(parent)
        self.top_pill.setObjectName("HudPill")
        tp_lay = QtWidgets.QHBoxLayout(self.top_pill)
        tp_lay.setContentsMargins(14, 6, 14, 6)
        self.breadcrumb_lbl = QtWidgets.QLabel()
        self.breadcrumb_lbl.setStyleSheet("color: #ffd700; font-weight: 600;")
        tp_lay.addWidget(self.breadcrumb_lbl)

        # Left Floating Drawer
        self.left_drawer = QtWidgets.QFrame(parent)
        self.left_drawer.setObjectName("HudPanel")
        self.left_drawer.setFixedWidth(295)
        ld_lay = QtWidgets.QVBoxLayout(self.left_drawer)
        ld_lay.setContentsMargins(12, 10, 12, 12)
        ld_lay.setSpacing(7)

        hdr = QtWidgets.QLabel("POP-UP TELEMETRY GRAPHS")
        hdr.setStyleSheet("color: #58a6ff; font-weight: 700; font-size: 11px; letter-spacing: 0.6px;")
        ld_lay.addWidget(hdr)

        self.graph_checks = {}
        for key, label in self.GRAPH_META:
            chk = QtWidgets.QCheckBox(label)
            chk.setChecked(False)
            chk.toggled.connect(lambda checked, k=key: self.on_graph_toggled(k, checked))
            ld_lay.addWidget(chk)
            self.graph_checks[key] = chk

        g_btn_row = QtWidgets.QHBoxLayout()
        b_all = QtWidgets.QPushButton("Show All")
        b_all.clicked.connect(lambda: self.set_all_graphs(True))
        b_none = QtWidgets.QPushButton("Hide All")
        b_none.clicked.connect(lambda: self.set_all_graphs(False))
        b_rel = QtWidgets.QPushButton("Relevant")
        b_rel.clicked.connect(self.show_relevant_graphs)
        for b in [b_all, b_none, b_rel]:
            g_btn_row.addWidget(b)
        ld_lay.addLayout(g_btn_row)

        div = QtWidgets.QFrame()
        div.setFrameShape(getattr(QtWidgets.QFrame, "Shape", QtWidgets.QFrame).HLine)
        div.setStyleSheet("background-color: rgba(88, 166, 255, 55); max-height: 1px;")
        ld_lay.addWidget(div)

        hdr2 = QtWidgets.QLabel("BALL COLOR & OFFLINE VIDEO")
        hdr2.setStyleSheet("color: #58a6ff; font-weight: 700; font-size: 11px; letter-spacing: 0.6px;")
        ld_lay.addWidget(hdr2)

        sw_grid = QtWidgets.QGridLayout()
        sw_grid.setSpacing(5)
        for idx, (cname, qcol) in enumerate(self.BALL_COLORS):
            btn = QtWidgets.QPushButton(cname)
            btn.setStyleSheet(
                f"QPushButton {{ background-color: rgba({qcol.red()},{qcol.green()},{qcol.blue()}, 205); "
                f"color: #05070a; font-weight: 700; padding: 4px 6px; border-radius: 5px; }}"
                f"QPushButton:hover {{ border: 1px solid #ffffff; }}"
            )
            btn.clicked.connect(lambda _, c=qcol: self.set_ball_color(c))
            sw_grid.addWidget(btn, idx // 2, idx % 2)
        ld_lay.addLayout(sw_grid)

        btn_pick = QtWidgets.QPushButton("🎨 Custom Ball Color...")
        btn_pick.clicked.connect(self.open_color_picker)
        ld_lay.addWidget(btn_pick)

        btn_bake_menu = QtWidgets.QPushButton("🎬 Open Offline QFT Video Baker...")
        btn_bake_menu.setObjectName("BakeBtn")
        btn_bake_menu.clicked.connect(self.open_offline_baker)
        ld_lay.addWidget(btn_bake_menu)

        chk_rings = QtWidgets.QCheckBox("Powers-of-10 Metric Scale Rings")
        chk_rings.setChecked(True)
        chk_rings.toggled.connect(lambda v: setattr(self, "show_scale_rings", v))
        ld_lay.addWidget(chk_rings)

        self.left_drawer.adjustSize()
        self.left_drawer.hide()

        # Right Floating Graph Overlay Panel
        self.right_graph_panel = QtWidgets.QFrame(parent)
        self.right_graph_panel.setObjectName("HudPanel")
        self.right_graph_grid = QtWidgets.QGridLayout(self.right_graph_panel)
        self.right_graph_grid.setContentsMargins(8, 8, 8, 8)
        self.right_graph_grid.setSpacing(6)
        self._create_graph_widgets()
        self.right_graph_panel.hide()

        # Bottom Floating Collapsible Control Dock
        self.btn_dock_toggle = QtWidgets.QPushButton("▾ Controls", parent)
        self.btn_dock_toggle.setObjectName("MenuBtn")
        self.btn_dock_toggle.setFixedHeight(26)
        self.btn_dock_toggle.clicked.connect(self.toggle_bottom_dock)

        self.bottom_dock = QtWidgets.QFrame(parent)
        self.bottom_dock.setObjectName("HudPanel")
        bd_lay = QtWidgets.QVBoxLayout(self.bottom_dock)
        bd_lay.setContentsMargins(12, 8, 12, 8)
        bd_lay.setSpacing(6)

        r1 = QtWidgets.QHBoxLayout()
        r1.setSpacing(5)
        for lbl, lv in [
            ("4. Ball (cm)", -0.78),
            ("3. Atoms (Å)", -8.72),
            ("2. Orbitals (Å)", -9.45),
            ("1. Nucleus (fm)", -14.15),
            ("0. Quarks (fm)", -14.85),
        ]:
            b = QtWidgets.QPushButton(lbl)
            b.clicked.connect(lambda _, v=lv: self.glide_to_scale(v))
            r1.addWidget(b)

        self.zoom_slider = QtWidgets.QSlider(_ORIENT.Horizontal)
        self.zoom_slider.setRange(int(self.LOG_MIN * 100), int(self.LOG_MAX * 100))
        self.zoom_slider.setValue(int(self.log_scale * 100))
        self.zoom_slider.valueChanged.connect(self.on_zoom_slider_changed)
        r1.addWidget(self.zoom_slider, stretch=1)

        self.zoom_val_lbl = QtWidgets.QLabel()
        self.zoom_val_lbl.setFixedWidth(185)
        self.zoom_val_lbl.setStyleSheet("color: #79c0ff; font-weight: 700;")
        r1.addWidget(self.zoom_val_lbl)
        bd_lay.addLayout(r1)

        r2 = QtWidgets.QHBoxLayout()
        r2.setSpacing(6)
        self.btn_pause = QtWidgets.QPushButton("⏸ Pause (Heisenberg)")
        self.btn_pause.setCheckable(True)
        self.btn_pause.clicked.connect(self.toggle_pause)

        btn_impact = QtWidgets.QPushButton("▶ Auto-Pause at Impact")
        btn_impact.clicked.connect(self.launch_and_pause_at_impact)

        btn_relaunch = QtWidgets.QPushButton("↺ Relaunch")
        btn_relaunch.clicked.connect(self.relaunch_ball)

        self.chk_grav = QtWidgets.QCheckBox("Gravity g")
        self.chk_grav.setChecked(True)
        self.chk_grav.toggled.connect(lambda v: setattr(self.macro, "use_gravity", v))

        self.chk_lock = QtWidgets.QCheckBox("Lock Target")
        self.chk_lock.setChecked(True)
        self.chk_lock.toggled.connect(lambda v: setattr(self, "lock_on_camera", v))

        self.combo_shell = QtWidgets.QComboBox()
        for idx, (sname, *_rest) in enumerate(OrbitalQuantumEngine.ORBITAL_SHELLS):
            self.combo_shell.addItem(f"e⁻ {sname}", idx)
        self.combo_shell.setCurrentIndex(self.orbital.selected_shell_idx)
        self.combo_shell.currentIndexChanged.connect(self.on_shell_changed)

        self.combo_qmode = QtWidgets.QComboBox()
        self.combo_qmode.addItem("Cloud |ψ(r)|²", "position")
        self.combo_qmode.addItem("Momentum Wave |ψ̃(p)|²", "momentum")
        self.combo_qmode.addItem("Dual Cloud + p Vectors", "dual")
        self.combo_qmode.currentIndexChanged.connect(
            lambda _: setattr(self, "quantum_view_mode", self.combo_qmode.currentData())
        )

        for w in [
            self.btn_pause, btn_impact, btn_relaunch,
            self.chk_grav, self.chk_lock, self.combo_shell, self.combo_qmode
        ]:
            r2.addWidget(w)
        bd_lay.addLayout(r2)

        r3 = QtWidgets.QHBoxLayout()
        r3.setSpacing(8)
        r3.addWidget(QtWidgets.QLabel("Heisenberg Δx:"))
        self.heis_slider = QtWidgets.QSlider(_ORIENT.Horizontal)
        self.heis_slider.setRange(10, 220)
        self.heis_slider.setValue(45)
        self.heis_slider.setFixedWidth(180)
        self.heis_slider.valueChanged.connect(self.on_heisenberg_slider_changed)
        r3.addWidget(self.heis_slider)

        self.heis_lbl = QtWidgets.QLabel()
        self.heis_lbl.setStyleSheet("color: #50fa7b; font-weight: 700;")
        self.heis_lbl.setFixedWidth(250)
        r3.addWidget(self.heis_lbl)

        self.inspector_lbl = QtWidgets.QLabel()
        self.inspector_lbl.setStyleSheet("color: #b1bac4;")
        r3.addWidget(self.inspector_lbl, stretch=1)
        bd_lay.addLayout(r3)

        self._layout_floating_hud()

    def _make_hud_plot(self, title):
        pw = pg.PlotWidget()
        pw.setBackground((12, 16, 24, 195))
        pw.setTitle(title, color="#c9d1d9", size="9pt")
        pw.showGrid(x=True, y=True, alpha=0.22)
        pw.getPlotItem().hideButtons()
        return pw

    def _create_graph_widgets(self):
        self.graph_widgets = {}

        pw = self._make_hud_plot("4 Fundamental Forces |V(r)| [eV]")
        pw.setLogMode(x=True, y=True)
        pw.setLabel("bottom", "r (m)")
        pw.addLegend(offset=(4, 4), labelTextSize="8pt")
        self.c_4f_qcd = pw.plot(pen=pg.mkPen("#ff5555", width=2), name="QCD")
        self.c_4f_weak = pw.plot(pen=pg.mkPen("#f1fa8c", width=1.6), name="Weak")
        self.c_4f_qed_n = pw.plot(pen=pg.mkPen("#bd93f9", width=1.6), name="Nuc QED")
        self.c_4f_qed_cp = pw.plot(pen=pg.mkPen("#58a6ff", width=2), name="Casimir")
        self.c_4f_grav = pw.plot(pen=pg.mkPen("#50fa7b", width=1.6), name="Gravity")
        self.zoom_line_4f = pg.InfiniteLine(pos=self.log_scale, angle=90, pen=pg.mkPen("#ffd700", width=1.8, style=_DASH_LINE))
        pw.addItem(self.zoom_line_4f)
        self.graph_widgets["four_forces"] = pw

        pw = self._make_hud_plot("Running Couplings: α_s(r) vs α_em(r)")
        pw.setLogMode(x=True, y=True)
        pw.setLabel("bottom", "r (m)")
        pw.addLegend(offset=(4, 4), labelTextSize="8pt")
        self.c_run_qcd = pw.plot(pen=pg.mkPen("#ff5555", width=2.2), name="QCD α_s")
        self.c_run_qed = pw.plot(pen=pg.mkPen("#58a6ff", width=2.2), name="QED α_em")
        self.zoom_line_run = pg.InfiniteLine(pos=self.log_scale, angle=90, pen=pg.mkPen("#ffd700", width=1.8, style=_DASH_LINE))
        pw.addItem(self.zoom_line_run)
        self.graph_widgets["running"] = pw

        pw = self._make_hud_plot("QED ²⁷Al–²⁸Si Bond V(r) [eV]")
        pw.setLabel("bottom", "Gap r (Å)")
        self.c_bond_v = pw.plot(pen=pg.mkPen("#58a6ff", width=2.2))
        pw.addLine(y=0, pen=pg.mkPen("#30363d", width=1))
        self.bond_dot = pg.ScatterPlotItem(size=11, brush=pg.mkBrush("#ff5555"), pen=pg.mkPen("#ffffff", width=1.5))
        pw.addItem(self.bond_dot)
        self.graph_widgets["bond"] = pw

        pw = self._make_hud_plot("Macro Energy [mJ] & Wall Force [N/100]")
        pw.setLabel("bottom", "Time (ms)")
        pw.addLegend(offset=(4, 4), labelTextSize="8pt")
        self.c_imp_ke = pw.plot(pen=pg.mkPen("#f1fa8c", width=1.8), name="K (mJ)")
        self.c_imp_uq = pw.plot(pen=pg.mkPen("#58a6ff", width=1.8), name="QED U")
        self.c_imp_et = pw.plot(pen=pg.mkPen("#ffffff", width=1.9), name="Total E")
        self.c_imp_f = pw.plot(pen=pg.mkPen("#ff5555", width=2.0), name="F/100 N")
        self.graph_widgets["impact"] = pw

        pw = self._make_hud_plot("Heisenberg Position Wave |ψ(x)|²")
        self.c_psi_prob = pw.plot(pen=pg.mkPen("#50fa7b", width=2), fillLevel=0, brush=(80, 250, 123, 55))
        self.c_psi_real = pw.plot(pen=pg.mkPen("#8be9fd", width=1.2))
        self.graph_widgets["heis_x"] = pw

        pw = self._make_hud_plot("Momentum-Only Wave |ψ̃(p)|² (Δx·Δp ≥ ħ/2)")
        self.c_mom_probe = pw.plot(pen=pg.mkPen("#ffb86c", width=2.2), fillLevel=0, brush=(255, 184, 108, 60))
        self.c_mom_orb = pw.plot(pen=pg.mkPen("#bd93f9", width=1.8, style=_DASH_LINE))
        self.graph_widgets["heis_p"] = pw

        for pw in self.graph_widgets.values():
            pw.hide()

    def _layout_floating_hud(self):
        w = max(self.root.width(), 640)
        h = max(self.root.height(), 480)
        m = 14

        self.top_left_bar.adjustSize()
        self.top_left_bar.move(m, m)
        self.top_left_bar.raise_()

        # Place breadcrumb pill cleanly to the right of top_left_bar with zero overlap
        left_end = m + self.top_left_bar.width() + 12
        avail_pill = max(240, w - left_end - m)
        self.top_pill.adjustSize()
        pw = min(self.top_pill.sizeHint().width() + 14, avail_pill)
        self.top_pill.setFixedWidth(pw)
        self.top_pill.move(w - pw - m, m)
        self.top_pill.raise_()

        self.left_drawer.move(m, m + self.top_left_bar.height() + 8)
        self.left_drawer.raise_()

        dock_w = min(w - 2 * m, 1180)
        dock_h = 114
        if self.dock_collapsed or self.hud_hidden:
            self.bottom_dock.hide()
            self.btn_dock_toggle.setText("▴ Controls")
            self.btn_dock_toggle.move((w - 110) // 2, h - 34)
        else:
            self.bottom_dock.show()
            self.bottom_dock.setGeometry((w - dock_w) // 2, h - dock_h - m, dock_w, dock_h)
            self.bottom_dock.raise_()
            self.btn_dock_toggle.setText("▾ Controls")
            self.btn_dock_toggle.move((w - 110) // 2, h - dock_h - m - 28)

        self.btn_dock_toggle.setVisible(not self.hud_hidden)
        self.btn_dock_toggle.raise_()

        active_keys = [k for k, _ in self.GRAPH_META if self.graph_enabled[k]]
        if active_keys and not self.hud_hidden:
            n_g = len(active_keys)
            cols = 1 if n_g <= 3 else 2
            rows = math.ceil(n_g / cols)
            panel_w = min(int(w * (0.31 if cols == 1 else 0.44)), 390 if cols == 1 else 660)
            top_y = m + 46
            bot_reserve = (dock_h + m + 36) if not self.dock_collapsed else 46
            avail_h = max(200, h - top_y - bot_reserve)
            panel_h = min(avail_h, rows * 230 + 18)
            self.right_graph_panel.setGeometry(w - panel_w - m, top_y, panel_w, panel_h)
            self.right_graph_panel.show()
            self.right_graph_panel.raise_()
        else:
            self.right_graph_panel.hide()

        self.top_pill.setVisible(not self.hud_hidden)
        self.left_drawer.setVisible(self.menu_open and not self.hud_hidden)
        self.btn_menu.setVisible(not self.hud_hidden)
        self.btn_bake.setVisible(not self.hud_hidden)
        self.btn_fs.setVisible(not self.hud_hidden)
        self.fps_lbl.setVisible(not self.hud_hidden)

    def open_offline_baker(self):
        """Pauses live canvas to free all M4 cores and opens the Offline QFT Video Baker."""
        if not self.paused:
            self.toggle_pause()
        bc = self.sprites.ball_color
        self.baker_dialog = HPCStudioWindow(self, ball_rgb=(bc.red(), bc.green(), bc.blue()))
        self.baker_dialog.exec()

    def _rebuild_right_graphs(self):
        while self.right_graph_grid.count():
            item = self.right_graph_grid.takeAt(0)
            if item.widget():
                item.widget().hide()
        active_keys = [k for k, _ in self.GRAPH_META if self.graph_enabled[k]]
        cols = 1 if len(active_keys) <= 3 else 2
        for idx, k in enumerate(active_keys):
            pw = self.graph_widgets[k]
            self.right_graph_grid.addWidget(pw, idx // cols, idx % cols)
            pw.show()
        self._layout_floating_hud()

    def on_graph_toggled(self, key, checked):
        self.graph_enabled[key] = checked
        self._rebuild_right_graphs()

    def set_all_graphs(self, state):
        for k, chk in self.graph_checks.items():
            chk.blockSignals(True)
            chk.setChecked(state)
            chk.blockSignals(False)
            self.graph_enabled[k] = state
        self._rebuild_right_graphs()

    def show_relevant_graphs(self):
        tier = self.dominant_tier()
        want = {
            4: {"four_forces", "bond", "impact"},
            3: {"four_forces", "bond"},
            2: {"four_forces", "heis_x", "heis_p"},
            1: {"four_forces", "running"},
            0: {"four_forces", "running", "heis_x", "heis_p"},
        }[tier]
        for k, chk in self.graph_checks.items():
            st = k in want
            chk.blockSignals(True)
            chk.setChecked(st)
            chk.blockSignals(False)
            self.graph_enabled[k] = st
        self._rebuild_right_graphs()

    def toggle_left_menu(self):
        self.menu_open = not self.menu_open
        self.btn_menu.setChecked(self.menu_open)
        self._layout_floating_hud()

    def toggle_bottom_dock(self):
        self.dock_collapsed = not self.dock_collapsed
        self._layout_floating_hud()

    def toggle_hud_visibility(self):
        self.hud_hidden = not self.hud_hidden
        self._layout_floating_hud()

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def set_ball_color(self, qcolor):
        self.sprites.set_ball_color(qcolor)

    def open_color_picker(self):
        col = QtWidgets.QColorDialog.getColor(self.sprites.ball_color, self, "Choose Ball Color")
        if col.isValid():
            self.sprites.set_ball_color(col)

    def keyPressEvent(self, ev):
        k = ev.key()
        if k == _KEY.Key_Space:
            self.toggle_pause()
        elif k in (_KEY.Key_F, _KEY.Key_F11):
            self.toggle_fullscreen()
        elif k in (_KEY.Key_G, _KEY.Key_Tab):
            self.toggle_left_menu()
        elif k == _KEY.Key_H:
            self.toggle_hud_visibility()
        elif k == _KEY.Key_4:
            self.glide_to_scale(-0.78)
        elif k == _KEY.Key_3:
            self.glide_to_scale(-8.72)
        elif k == _KEY.Key_2:
            self.glide_to_scale(-9.45)
        elif k == _KEY.Key_1:
            self.glide_to_scale(-14.15)
        elif k == _KEY.Key_0:
            self.glide_to_scale(-14.85)
        else:
            super().keyPressEvent(ev)

    def is_ball_near_wall(self):
        gap = self.macro.wall_x - (self.macro.x + self.macro.R)
        return self.macro.coupling["in_contact"] or (gap < 0.006)

    def macro_camera_center(self):
        if not self.lock_on_camera:
            return 0.21, 0.15
        w_ball = smoothstep(-0.79, -1.28, self.log_scale)
        if self.is_ball_near_wall():
            w_edge = smoothstep(-1.35, -2.35, self.log_scale)
            tx = self.macro.x + self.macro.R * w_edge
        else:
            tx = self.macro.x
        ty = self.macro.y
        return 0.21 * (1.0 - w_ball) + tx * w_ball, 0.15 * (1.0 - w_ball) + ty * w_ball

    def dominant_tier(self):
        ls = self.log_scale
        if ls > -8.0:
            return 4
        elif ls > -9.25:
            return 3
        elif ls > -13.1:
            return 2
        elif ls > -14.62:
            return 1
        else:
            return 0

    def glide_to_scale(self, target_log):
        self.target_log_scale = clamp(float(target_log), self.LOG_MIN, self.LOG_MAX)

    def on_wheel_zoom(self, step):
        self.target_log_scale = clamp(self.target_log_scale + step, self.LOG_MIN, self.LOG_MAX)

    def on_zoom_slider_changed(self, val):
        self.target_log_scale = clamp(val / 100.0, self.LOG_MIN, self.LOG_MAX)

    def _sync_zoom_ui(self):
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(int(round(self.log_scale * 100)))
        self.zoom_slider.blockSignals(False)
        H_m = 10.0 ** self.log_scale
        mag = 0.166 / H_m
        mag_str = f"×10^{math.log10(max(mag, 1.0)):.1f}" if mag >= 100.0 else f"×{mag:.1f}"
        self.zoom_val_lbl.setText(f"{format_si_length(H_m)}  ({mag_str})")
        if self.graph_enabled["four_forces"]:
            self.zoom_line_4f.setPos(clamp(self.log_scale, -18.0, -7.0))
        if self.graph_enabled["running"]:
            self.zoom_line_run.setPos(clamp(self.log_scale, -18.0, -10.0))

    def _populate_static_theory_graphs(self):
        r_grid = np.logspace(-18.0, -7.0, 220)
        p = self.bridge.interface_pair
        res = evaluate_four_forces_vs_radius(
            r_grid, Z1=p.Z1, A1=p.A1, Z2=p.Z2, A2=p.A2,
            C6_J_m6=p.C6_J_m6, b_damp=2.0 * p.alpha_orb_inv_m, r_ret=p.r_ret_m
        )
        floor = 1e-42
        self.c_4f_qcd.setData(r_grid, np.maximum(res["QCD_eV"], floor))
        self.c_4f_weak.setData(r_grid, np.maximum(res["Weak_eV"], floor))
        self.c_4f_qed_n.setData(r_grid, np.maximum(res["QED_Nuclear_eV"], floor))
        self.c_4f_qed_cp.setData(r_grid, np.maximum(res["QED_CasimirPolder_eV"], floor))
        self.c_4f_grav.setData(r_grid, np.maximum(res["Gravity_eV"], floor))
        self.graph_widgets["four_forces"].setYRange(-40, 12)

        r_run = np.logspace(-18.0, -10.0, 180)
        self.c_run_qcd.setData(r_run, np.array([qcd_alpha_s_r(rv) for rv in r_run]))
        self.c_run_qed.setData(r_run, np.array([qed_alpha_em_r(rv) for rv in r_run]))

        r_ang = np.linspace(1.65, 5.8, 180)
        v_ev = np.array([
            pair_potential_total_J(
                ra * 1e-10, p.A_ex_J, p.B_cov_J, p.alpha_orb_inv_m, p.C6_J_m6, p.r_ret_m,
                p.Z1, p.Z2, p.A1, p.A2, p.m1_kg, p.m2_kg
            ) / Constants.EV
            for ra in r_ang
        ])
        self.c_bond_v.setData(r_ang, np.clip(v_ev, -1.5, 5.0))
        self.graph_widgets["bond"].setYRange(-1.1, 3.8)

    def _update_heisenberg_graphs(self):
        tier = self.dominant_tier()
        if tier == 0:
            wp = self.quarks.wavepacket
            x_fm = np.linspace(-1.4, 1.4, 200)
            p_mev = np.linspace(-700.0, 1100.0, 200)
            px, rx, pp = wp.evaluate_position_and_momentum(
                x_fm * 1e-15, p_mev * (Constants.MEV / Constants.C), x0=0.0
            )
            self.graph_widgets["heis_x"].setLabel("bottom", "Quark x (fm)")
            self.graph_widgets["heis_p"].setLabel("bottom", "Quark p (MeV/c)")
            self.c_psi_prob.setData(x_fm, px / max(np.max(px), 1e-30))
            self.c_psi_real.setData(x_fm, 0.72 * rx / max(np.max(np.abs(rx)), 1e-30))
            self.c_mom_probe.setData(p_mev, pp / max(np.max(pp), 1e-30))
            self.c_mom_orb.setData([], [])
            dp_mev = wp.delta_p_min * Constants.C / Constants.MEV
            self.heis_lbl.setText(f"Δx={wp.delta_x_m*1e15:.2f} fm | Δp={dp_mev:.0f} MeV/c | {wp.uncertainty_product_hbar:.2f}ħ")
        else:
            wp = self.orbital.wavepacket
            x_ang = np.linspace(-3.2, 3.2, 200)
            p_kev = np.linspace(0.0, 14.0, 200)
            p_si = p_kev * (1e3 * Constants.EV / Constants.C)
            px, rx, pp = wp.evaluate_position_and_momentum(x_ang * 1e-10, p_si, x0=0.0)
            orb_p = self.orbital.orbital.radial_momentum_density(p_si)
            self.graph_widgets["heis_x"].setLabel("bottom", "Electron x (Å)")
            self.graph_widgets["heis_p"].setLabel("bottom", "Electron p (keV/c)")
            self.c_psi_prob.setData(x_ang, px / max(np.max(px), 1e-30))
            self.c_psi_real.setData(x_ang, 0.72 * rx / max(np.max(np.abs(rx)), 1e-30))
            self.c_mom_probe.setData(p_kev, pp / max(np.max(pp), 1e-30))
            self.c_mom_orb.setData(p_kev, orb_p / max(np.max(orb_p), 1e-30))
            dp_kev = wp.delta_p_min * Constants.C / (1e3 * Constants.EV)
            self.heis_lbl.setText(f"Δx={wp.delta_x_m*1e10:.2f} Å | Δp={dp_kev:.2f} keV/c | {wp.uncertainty_product_hbar:.2f}ħ")

    def _refresh_orbital_photons(self):
        picks = self.rng.integers(0, len(self.orbital.cx), size=self.orb_photon_count)
        self.orb_photon_ends = [(float(self.orbital.cx[i]), float(self.orbital.cz[i])) for i in picks]

    def toggle_pause(self):
        self.paused = not self.paused
        self.btn_pause.setChecked(self.paused)
        self.btn_pause.setText("▶ Resume" if self.paused else "⏸ Pause (Heisenberg)")
        if self.paused and self.dominant_tier() == 2 and self.quantum_view_mode == "position":
            self.combo_qmode.setCurrentIndex(2)
        self._update_breadcrumb()

    def launch_and_pause_at_impact(self):
        self.macro.auto_pause_at_impact = True
        self.macro.reset(v_launch=2.8)
        self._clear_impact_hist()
        self.paused = False
        self.btn_pause.setChecked(False)
        self.btn_pause.setText("⏸ Pause (Heisenberg)")
        self.glide_to_scale(-0.78)
        self._update_breadcrumb()

    def relaunch_ball(self):
        self.macro.auto_pause_at_impact = False
        self.macro.reset(v_launch=2.4)
        self._clear_impact_hist()
        self.paused = False
        self.btn_pause.setChecked(False)
        self.btn_pause.setText("⏸ Pause (Heisenberg)")
        self._update_breadcrumb()

    def _clear_impact_hist(self):
        self.t_hist.clear()
        self.f_macro_hist.clear()
        self.ke_hist.clear()
        self.uqed_hist.clear()
        self.etot_hist.clear()

    def on_shell_changed(self, idx):
        self.orbital.set_atom_and_shell(self.orbital.atom, idx)
        self._refresh_orbital_photons()
        self._update_heisenberg_graphs()
        self._update_breadcrumb()

    def on_heisenberg_slider_changed(self, val):
        if self.dominant_tier() == 0:
            self.quarks.heisenberg_dx_m = (val / 100.0) * 0.65e-15
            self.quarks.wavepacket.delta_x_m = self.quarks.heisenberg_dx_m
        else:
            self.orbital.set_heisenberg_dx((val / 100.0) * 1.0e-10)
        self._update_heisenberg_graphs()

    def _update_breadcrumb(self):
        ai = self.lattice.get_atom_info(self.locked_atom_idx)
        ni = self.nucleus.get_nucleon_info(self.locked_nucleon_idx)
        qi = self.quarks.get_quark_info(self.locked_quark_idx)
        st = "PAUSED · HEISENBERG" if self.paused else "LIVE QFT"
        self.breadcrumb_lbl.setText(
            f"[{st}]  ²⁷Al Ball › Atom #{ai['idx']} ({ai['atom'].symbol}) › "
            f"e⁻ {self.orbital.shell_name} › {ni['label']} › {qi['flavor']} ({qi['color_name']})"
        )
        self._layout_floating_hud()

    def on_canvas_clicked(self, px, py):
        W = max(self.canvas.width(), 1)
        H = max(self.canvas.height(), 1)
        cx_px, cy_px = W * 0.5, H * 0.5
        H_m = 10.0 ** self.log_scale
        px_per_m = (H * 0.5) / H_m
        tier = self.dominant_tier()

        if tier == 4:
            cam_x, cam_y = self.macro_camera_center()
            bx = cx_px + (self.macro.x - cam_x) * px_per_m
            by = cy_px - (self.macro.y - cam_y) * px_per_m
            if math.hypot(px - bx, py - by) <= max(self.macro.R * px_per_m * 1.2, 24.0):
                self.toggle_pause()
        elif tier == 3:
            wx = self.cam_atom_m[0] + (px - cx_px) / px_per_m
            wy = self.cam_atom_m[1] - (py - cy_px) / px_per_m
            dists = np.hypot(self.lattice.pos[:, 0] - wx, self.lattice.pos[:, 1] - wy)
            best = int(np.argmin(dists))
            if dists[best] < 2.2e-10:
                self.locked_atom_idx = best
                atom = self.lattice.get_atom_info(best)["atom"]
                self.orbital.set_atom_and_shell(atom, self.orbital.selected_shell_idx)
                self.nucleus.load_nucleus(atom)
                self.locked_nucleon_idx = 0
                self.quarks.load_nucleon(bool(self.nucleus.is_proton[0]))
                self._refresh_orbital_photons()
                self._update_heisenberg_graphs()
                self._update_breadcrumb()
        elif tier == 2:
            r_m = math.hypot((px - cx_px) / px_per_m, -(py - cy_px) / px_per_m)
            if r_m < 0.25e-10:
                self.glide_to_scale(-14.15)
            else:
                target_r = np.array([0.09e-10, 0.35e-10, 0.42e-10, 1.05e-10, 1.45e-10, 1.65e-10])
                self.combo_shell.setCurrentIndex(int(np.argmin(np.abs(target_r - r_m))))
        elif tier == 1:
            px_per_fm = px_per_m * 1e-15
            cam_fm = self.cam_nuc_fm + self.cam_quark_fm
            fx = cam_fm[0] + (px - cx_px) / px_per_fm
            fy = cam_fm[1] - (py - cy_px) / px_per_fm
            dists = np.hypot(self.nucleus.pos_fm[:, 0] - fx, self.nucleus.pos_fm[:, 1] - fy)
            best = int(np.argmin(dists))
            if dists[best] < 1.25:
                self.locked_nucleon_idx = best
                self.nucleus.selected_nucleon_idx = best
                self.quarks.load_nucleon(bool(self.nucleus.is_proton[best]))
                self.locked_quark_idx = 0
                self._update_breadcrumb()
        elif tier == 0:
            px_per_fm = px_per_m * 1e-15
            cam_fm = self.cam_nuc_fm + self.cam_quark_fm
            nuc_pos = self.nucleus.pos_fm[self.locked_nucleon_idx]
            fx = cam_fm[0] + (px - cx_px) / px_per_fm - nuc_pos[0]
            fy = cam_fm[1] - (py - cy_px) / px_per_fm - nuc_pos[1]
            dists = np.hypot(self.quarks.pos_fm[:, 0] - fx, self.quarks.pos_fm[:, 1] - fy)
            best = int(np.argmin(dists))
            if dists[best] < 0.28:
                self.locked_quark_idx = best
                self.quarks.selected_quark_idx = best
                self._update_breadcrumb()

    def update_frame(self):
        self.frame_counter += 1
        ls = self.log_scale

        prev_tier = self.dominant_tier()
        diff = self.target_log_scale - self.log_scale
        if abs(diff) > 1e-4:
            self.log_scale += diff * (0.14 if abs(diff) < 1.8 else 0.11)
            self._sync_zoom_ui()
            if self.dominant_tier() != prev_tier:
                self._update_heisenberg_graphs()
        elif diff != 0.0:
            self.log_scale = self.target_log_scale
            self._sync_zoom_ui()

        atom_target = self.lattice.pos[self.locked_atom_idx] if self.lock_on_camera else np.zeros(2)
        self.cam_atom_m += (atom_target - self.cam_atom_m) * 0.22

        nuc_focus_w = smoothstep(-14.20, -14.70, self.log_scale) if self.lock_on_camera else 0.0
        self.cam_nuc_fm += (self.nucleus.pos_fm[self.locked_nucleon_idx] * nuc_focus_w - self.cam_nuc_fm) * 0.24

        q_focus_w = smoothstep(-15.30, -15.75, self.log_scale) if self.lock_on_camera else 0.0
        self.cam_quark_fm += (self.quarks.pos_fm[self.locked_quark_idx] * q_focus_w - self.cam_quark_fm) * 0.24

        if not self.paused:
            self.macro.step(dt_frame=0.0022, substeps=64)
            if self.macro.impact_triggered_pause:
                self.macro.impact_triggered_pause = False
                self.paused = True
                self.btn_pause.setChecked(True)
                self.btn_pause.setText("▶ Resume (PEAK IMPACT)")
                self._update_breadcrumb()

            if (-12.8 < ls < -7.4) or (self.frame_counter % 4 == 0):
                self.lattice.step(self.macro.coupling)
            if ls < -12.5:
                self.nucleus.step()
            if ls < -14.1:
                self.quarks.step()

            ke, _ug, uq, etot = self.macro.energy_budget_J()
            self.t_hist.append(self.macro.sim_time * 1e3)
            self.ke_hist.append(ke * 1e3)
            self.uqed_hist.append(uq * 1e3)
            self.etot_hist.append(etot * 1e3)
            self.f_macro_hist.append(self.macro.wall_force_N / 100.0)
            if len(self.t_hist) > 220:
                for arr in [self.t_hist, self.ke_hist, self.uqed_hist, self.etot_hist, self.f_macro_hist]:
                    arr.pop(0)

            if self.graph_enabled["impact"] and (self.frame_counter % 2 == 0):
                self.c_imp_ke.setData(self.t_hist, self.ke_hist)
                self.c_imp_uq.setData(self.t_hist, self.uqed_hist)
                self.c_imp_et.setData(self.t_hist, self.etot_hist)
                self.c_imp_f.setData(self.t_hist, self.f_macro_hist)

        self.orbital.phase += 0.08 if not self.paused else 0.03
        if (-12.7 < ls < -8.8) and (self.frame_counter % 4 == 0):
            self._refresh_orbital_photons()

        if self.graph_enabled["bond"] and (self.frame_counter % 2 == 0):
            r_if_m = self.macro.coupling["interface_gap_m"]
            p = self.bridge.interface_pair
            v_if_ev = pair_potential_total_J(
                r_if_m, p.A_ex_J, p.B_cov_J, p.alpha_orb_inv_m, p.C6_J_m6, p.r_ret_m,
                p.Z1, p.Z2, p.A1, p.A2, p.m1_kg, p.m2_kg
            ) / Constants.EV
            self.bond_dot.setData([r_if_m * 1e10], [clamp(v_if_ev, -1.0, 3.6)])

        if self.frame_counter % 5 == 0:
            self._update_inspector_text()

        self.fps_frames += 1
        now = time.perf_counter()
        if now - self.last_fps_t >= 0.5:
            self.fps_lbl.setText(f"{self.fps_frames / (now - self.last_fps_t):.0f} FPS")
            self.fps_frames = 0
            self.last_fps_t = now

        self.canvas.update()

    def _update_inspector_text(self):
        tier = self.dominant_tier()
        if tier == 4:
            c = self.macro.coupling
            self.inspector_lbl.setText(
                f"²⁷Al Ball (M={self.bridge.ball_mass_kg*1e3:.1f}g, E={self.bridge.mat_ball.youngs_modulus_Pa/1e9:.1f} GPa) | "
                f"v=({self.macro.vx:+.2f},{self.macro.vy:+.2f}) m/s | Dent={self.macro.indentation_m*1e6:.1f} µm | "
                f"F_wall={self.macro.wall_force_N:.1f} N | Pauli/atom={c['single_atom_pauli_N']*1e9:.2f} nN"
            )
        elif tier == 3:
            info = self.lattice.get_atom_info(self.locked_atom_idx)
            self.inspector_lbl.setText(
                f"Atom #{info['idx']} ({info['atom'].symbol}, M={info['atom'].mass_u:.3f}u [99% QCD]) | "
                f"v={info['speed_m_s']:.0f} m/s | QED F={info['force_N']*1e9:.2f} nN | "
                f"Gap={self.macro.coupling['interface_gap_m']*1e10:.3f} Å"
            )
        elif tier == 2:
            ev = self.orbital.exp_vals
            self.inspector_lbl.setText(
                f"e⁻ {self.orbital.shell_name} ({self.orbital.atom.symbol}) | ⟨r⟩={ev['mean_r_m']*1e10:.2f} Å | "
                f"E={ev['binding_energy_ev']:.1f} eV | λ_dB={ev['de_broglie_wavelength_m']*1e10:.2f} Å | "
                f"Mode={self.quantum_view_mode.upper()}"
            )
        elif tier == 1:
            ni = self.nucleus.get_nucleon_info(self.locked_nucleon_idx)
            self.inspector_lbl.setText(
                f"{ni['label']} | Fermi v={ni['speed_c']:.2f}c | "
                f"R_nuc={self.nucleus.r_nuc_fm:.2f} fm | B={self.nucleus.atom.binding_energy_mev:.1f} MeV | "
                f"π/ω links={self.nucleus.n_pion}"
            )
        else:
            qi = self.quarks.get_quark_info(self.locked_quark_idx)
            r_pair = max(0.05, math.hypot(
                self.quarks.pos_fm[0, 0] - self.quarks.pos_fm[1, 0],
                self.quarks.pos_fm[0, 1] - self.quarks.pos_fm[1, 1],
            ))
            self.inspector_lbl.setText(
                f"Quark {qi['flavor']} ({qi['color_name']}, q={qi['charge_e']:+.2f}e, Higgs={qi['bare_higgs_mev']:.2f} MeV) | "
                f"α_s={qcd_alpha_s_r(r_pair*1e-15):.3f} | Flux Tension=146,000 N | v={qi['speed_c']:.2f}c"
            )


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    pg.setConfigOptions(antialias=True)
    win = MultiscaleQFTSimulator()
    win.show()
    sys.exit(app.exec())