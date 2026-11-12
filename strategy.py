"""NewtonWars aiming strategies for known and hidden planet layouts, with multi-planet slingshot constraints and C-accelerated batch trajectory integration."""

from __future__ import annotations

import ctypes
import glob
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from gravity import GravityField, Point

SHOT_SPEEDS: Final = (5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0)
ENERGY_RESERVE: Final = 0.0
PLAYER_RADIUS: Final = 4.0
PLAYER_RADIUS_SQ: Final = 16.0
EARLY_HIT_RADIUS_SQ: Final = 23.04  # 4.8 ** 2 safety margin against premature enemy hits
LEARNED_MIN_PATHS: Final = 12
LEARNED_MIN_CONFIDENCE: Final = 0.65

SLINGSHOT_FLYBY_MARGIN: Final = 65.0
SLINGSHOT_MIN_SWEEP: Final = 0.85  # ~48.7 degrees around planet center
SLINGSHOT_MIN_BEND: Final = 0.22   # ~12.6 degrees gravitational velocity deflection
SLINGSHOT_DEEP_SWEEP: Final = 1.50 # ~86.0 degrees deep orbital sweep
SLINGSHOT_DEEP_BEND: Final = 0.35  # ~20.0 degrees deep orbital bend


@dataclass(frozen=True, slots=True)
class Planet:
    x: float
    y: float
    radius: float
    mass: float


@dataclass(frozen=True, slots=True)
class AimContext:
    origin: Point
    enemies: tuple[Point, ...]
    shot_number: int
    min_slingshots: int = 0


@dataclass(frozen=True, slots=True)
class ShotTrajectory:
    context: AimContext
    speed: float
    timestep: float = 1.0


@dataclass(frozen=True, slots=True)
class ShotPlan:
    angle: float
    speed: float
    learned_field: bool
    target: Point
    slingshots: int = 0
    flight_frames: float = 0.0


# ── Optional C Batch Trajectory Accelerator (via standard library ctypes) ────

_C_SOURCE: Final = r"""
#include <math.h>
#include <string.h>

typedef struct {
    double miss;
    double signed_miss;
    double confidence;
    double flight_frames;
    int target_index;
    int slingshots;
    int max_slingshots;
} EvalResult;

#define INF_GW 290
#define INF_GH 208
#define INF_XMIN -500.0
#define INF_YMIN -500.0
#define INF_INV 0.1

static float g_inf_ax[INF_GW * INF_GH];
static float g_inf_ay[INF_GW * INF_GH];
static unsigned long long g_inf_close_mask[INF_GW * INF_GH];
static unsigned long long g_inf_flyby_mask[INF_GW * INF_GH];
static int g_inf_valid = 0;
static double g_inf_sig = 0.0;

static void ensure_informed_grid(int n_planets, const double* px, const double* py, const double* pr, const double* pm) {
    double sig = n_planets * 1337.0;
    for (int i = 0; i < n_planets; ++i) {
        sig += px[i] * (i + 1) + py[i] * (i + 2) * 0.7 + pr[i] * 3.1;
    }
    if (g_inf_valid && fabs(sig - g_inf_sig) < 1e-6) return;
    g_inf_sig = sig;
    g_inf_valid = 1;

    __attribute__((aligned(32))) double l_px[64] = {0};
    __attribute__((aligned(32))) double l_py[64] = {0};
    __attribute__((aligned(32))) double l_pm[64] = {0};
    __attribute__((aligned(32))) double l_close_sq[64] = {0};
    __attribute__((aligned(32))) double l_flyby_sq[64] = {0};
    int n_pad = (n_planets + 3) & ~3;
    for (int i = 0; i < n_planets; ++i) {
        l_px[i] = px[i]; l_py[i] = py[i]; l_pm[i] = pm[i];
        double cr = pr[i] + 90.0;
        l_close_sq[i] = cr * cr;
        double fr = pr[i] + 90.0;
        l_flyby_sq[i] = fr * fr;
    }
    for (int gy = 0; gy < INF_GH; ++gy) {
        double y = INF_YMIN + gy * 10.0;
        int row = gy * INF_GW;
        for (int gx = 0; gx < INF_GW; ++gx) {
            double x = INF_XMIN + gx * 10.0;
            double ax = 0.0, ay = 0.0;
            unsigned long long cmask = 0ULL;
            unsigned long long fmask = 0ULL;
            #pragma GCC ivdep
            for (int i = 0; i < n_pad; ++i) {
                double dx = l_px[i] - x, dy = l_py[i] - y;
                double d2 = dx*dx + dy*dy;
                if (d2 < 100.0) d2 = 100.0;
                double inv_d = 1.0 / sqrt(d2);
                double f = l_pm[i] * inv_d * inv_d * inv_d;
                ax += dx * f; ay += dy * f;
            }
            for (int i = 0; i < n_planets; ++i) {
                double dx = l_px[i] - x, dy = l_py[i] - y;
                double d2 = dx*dx + dy*dy;
                if (d2 <= l_flyby_sq[i]) {
                    fmask |= (1ULL << i);
                    if (d2 <= l_close_sq[i]) cmask |= (1ULL << i);
                }
            }
            g_inf_ax[row + gx] = (float)ax;
            g_inf_ay[row + gx] = (float)ay;
            g_inf_close_mask[row + gx] = cmask;
            g_inf_flyby_mask[row + gx] = fmask;
        }
    }
}

void eval_informed_batch(
    double ox, double oy,
    int n_planets, const double* px, const double* py, const double* pr, const double* pr_sq, const double* pm,
    int n_enemies, const double* ex, const double* ey, int focus_target,
    int n_angles, const double* angles,
    double speed, double base_dt, double max_frames, int min_slingshots, int use_grid,
    EvalResult* results
) {
    if (n_planets > 64) n_planets = 64;
    if (use_grid) {
        ensure_informed_grid(n_planets, px, py, pr, pm);
    }
    __attribute__((aligned(32))) double l_px[64] = {0};
    __attribute__((aligned(32))) double l_py[64] = {0};
    __attribute__((aligned(32))) double l_pr[64] = {0};
    __attribute__((aligned(32))) double l_pr_sq[64] = {0};
    __attribute__((aligned(32))) double l_pm[64] = {0};
    __attribute__((aligned(32))) double l_fly_sq[64] = {0};
    __attribute__((aligned(32))) double l_close_sq[64] = {0};
    int n_pad = (n_planets + 3) & ~3;
    for (int i = 0; i < n_planets; ++i) {
        l_px[i] = px[i];
        l_py[i] = py[i];
        l_pr[i] = pr[i];
        l_pr_sq[i] = pr_sq[i];
        l_pm[i] = pm[i];
        double fr = pr[i] + 90.0;
        l_fly_sq[i] = fr * fr;
        double cr = pr[i] + 90.0;
        l_close_sq[i] = cr * cr;
    }

    for (int a = 0; a < n_angles; ++a) {
        double rad = angles[a] * (3.14159265358979323846 / 180.0);
        double vx = speed * cos(rad);
        double vy = -speed * sin(rad);
        double x = ox, y = oy;
        double ax = 0.0, ay = 0.0;
        int near_planet = 0;
        #pragma GCC ivdep
        for (int i = 0; i < n_pad; ++i) {
            double dx = l_px[i] - x, dy = l_py[i] - y;
            double d2 = dx*dx + dy*dy;
            double inv_d = 1.0 / sqrt(d2);
            double f = l_pm[i] * inv_d * inv_d * inv_d;
            ax += dx * f; ay += dy * f;
        }
        for (int i = 0; i < n_planets; ++i) {
            double dx = l_px[i] - x, dy = l_py[i] - y;
            double d2 = dx*dx + dy*dy;
            if (d2 <= l_close_sq[i]) near_planet = 1;
        }

        double swept[64] = {0};
        double bent[64] = {0};
        int approached[64] = {0};
        unsigned long long completed_mask = 0ULL;
        int slingshots = 0;
        int left_source = 0;

        double best_sq = 1e30;
        double best_signed = 1e30;
        int best_target = 0;
        double best_frame = 1.0;
        int best_slingshots = 0;
        double t_frame = 0.0;

        while (t_frame < max_frames) {
            double dt = (base_dt > 0.25 && near_planet) ? 0.25 : base_dt;
            double dt_half = 0.5 * dt;
            double dt_sq_half = 0.5 * dt * dt;

            double nx = x + vx * dt + ax * dt_sq_half;
            double ny = y + vy * dt + ay * dt_sq_half;
            if (nx < -500.0 || nx > 2385.0 || ny < -500.0 || ny > 1560.0) break;

            double sdx = nx - x, sdy = ny - y;
            double seg_sq = sdx*sdx + sdy*sdy;
            double v_sq = vx*vx + vy*vy;
            if (v_sq < 1e-6) v_sq = 1e-6;
            t_frame += dt;

            double nax = 0.0, nay = 0.0;
            int crashed = 0;

            int gx = (int)((nx - INF_XMIN) * INF_INV);
            int gy = (int)((ny - INF_YMIN) * INF_INV);
            int cell_idx = gy * INF_GW + gx;

            if (use_grid && gx >= 0 && gx < INF_GW - 1 && gy >= 0 && gy < INF_GH - 1 && !g_inf_flyby_mask[cell_idx]) {
                near_planet = 0;
                double fx = (nx - INF_XMIN) * INF_INV - gx;
                double fy = (ny - INF_YMIN) * INF_INV - gy;
                double w00 = (1.0 - fx) * (1.0 - fy);
                double w10 = fx * (1.0 - fy);
                double w01 = (1.0 - fx) * fy;
                double w11 = fx * fy;
                nax = w00 * g_inf_ax[cell_idx] + w10 * g_inf_ax[cell_idx + 1] + w01 * g_inf_ax[cell_idx + INF_GW] + w11 * g_inf_ax[cell_idx + INF_GW + 1];
                nay = w00 * g_inf_ay[cell_idx] + w10 * g_inf_ay[cell_idx + 1] + w01 * g_inf_ay[cell_idx + INF_GW] + w11 * g_inf_ay[cell_idx + INF_GW + 1];
            } else {
                near_planet = 0;
                #pragma GCC ivdep
                for (int i = 0; i < n_pad; ++i) {
                    double dx = l_px[i] - nx, dy = l_py[i] - ny;
                    double d2 = dx*dx + dy*dy;
                    double inv_d = 1.0 / sqrt(d2);
                    double f = l_pm[i] * inv_d * inv_d * inv_d;
                    nax += dx * f; nay += dy * f;
                }
                for (int i = 0; i < n_planets; ++i) {
                    double dx = l_px[i] - nx, dy = l_py[i] - ny;
                    double d2 = dx*dx + dy*dy;
                    if (d2 <= l_close_sq[i]) {
                        near_planet = 1;
                        if (d2 <= l_pr_sq[i]) {
                            crashed = 1;
                            break;
                        }
                        if (dt >= 0.2 && seg_sq > 0.0) {
                            double u = ((l_px[i] - x)*sdx + (l_py[i] - y)*sdy) / seg_sq;
                            double frac = u < 0.0 ? 0.0 : (u > 1.0 ? 1.0 : u);
                            double cdx = x + frac*sdx - l_px[i];
                            double cdy = y + frac*sdy - l_py[i];
                            if (cdx*cdx + cdy*cdy <= l_pr_sq[i]) {
                                crashed = 1;
                                break;
                            }
                        }
                    }
                    if (min_slingshots > 0 && !(completed_mask & (1ULL << i)) && d2 <= l_fly_sq[i]) {
                        double rx = -dx, ry = -dy;
                        double radial_dot = rx * sdx + ry * sdy;
                        if (radial_dot < 0.0) {
                            approached[i] = 1;
                        }
                        if (approached[i]) {
                            double d_theta = (rx * sdy - ry * sdx) / d2;
                            swept[i] += d_theta;
                            double inv_d = 1.0 / sqrt(d2);
                            double f = l_pm[i] * inv_d * inv_d * inv_d;
                            double pax = dx * f, pay = dy * f;
                            double d_psi = fabs(vx * pay - vy * pax) * dt / v_sq;
                            bent[i] += d_psi;
                            if ((fabs(swept[i]) >= 0.85 && bent[i] >= 0.22 && radial_dot > 0.0) ||
                                (fabs(swept[i]) >= 1.50 && bent[i] >= 0.35)) {
                                completed_mask |= (1ULL << i);
                                slingshots++;
                            }
                        }
                    }
                }
            }
            if (crashed) {
                if (best_sq <= 16.0) break;
                best_sq = 1e30;
                break;
            }

            double nvx = vx + (ax + nax) * dt_half;
            double nvy = vy + (ay + nay) * dt_half;

            double src_d2 = (nx - ox)*(nx - ox) + (ny - oy)*(ny - oy);
            if (left_source && src_d2 <= 16.0) {
                if (best_sq > 16.0) best_sq = 1e30;
                break;
            }
            if (src_d2 > 25.0) left_source = 1;

            if (slingshots < min_slingshots) {
                int early_hit = 0;
                for (int e = 0; e < n_enemies; ++e) {
                    double edx0 = nx - ex[e], edy0 = ny - ey[e];
                    if (edx0*edx0 + edy0*edy0 > 3600.0) continue;
                    double d2;
                    if (seg_sq > 0.0) {
                        double u = ((ex[e] - x)*sdx + (ey[e] - y)*sdy) / seg_sq;
                        double frac = u < 0.0 ? 0.0 : (u > 1.0 ? 1.0 : u);
                        double edx = x + frac*sdx - ex[e];
                        double edy = y + frac*sdy - ey[e];
                        d2 = edx*edx + edy*edy;
                    } else {
                        d2 = edx0*edx0 + edy0*edy0;
                    }
                    if (d2 <= 23.04) {
                        early_hit = 1;
                        break;
                    }
                }
                if (early_hit) {
                    best_sq = 1e30;
                    slingshots = -1;
                    break;
                }
            } else {
                int e_start = (focus_target >= 0 && focus_target < n_enemies) ? focus_target : 0;
                int e_end = (focus_target >= 0 && focus_target < n_enemies) ? (focus_target + 1) : n_enemies;
                for (int e = e_start; e < e_end; ++e) {
                    double px_e = nx - ex[e], py_e = ny - ey[e];
                    double d2_end = px_e*px_e + py_e*py_e;
                    if (d2_end > best_sq + 3600.0) continue;
                    double d2 = d2_end;
                    if (dt >= 0.2 && seg_sq > 0.0 && d2_end < 3600.0) {
                        double u = ((ex[e] - x)*sdx + (ey[e] - y)*sdy) / seg_sq;
                        double frac = u < 0.0 ? 0.0 : (u > 1.0 ? 1.0 : u);
                        px_e = x + frac*sdx - ex[e];
                        py_e = y + frac*sdy - ey[e];
                        d2 = px_e*px_e + py_e*py_e;
                    }
                    if (d2 < best_sq) {
                        best_sq = d2;
                        best_target = e;
                        best_frame = t_frame;
                        best_slingshots = slingshots;
                        double d_val = sqrt(d2);
                        best_signed = (sdx * py_e - sdy * px_e) >= 0.0 ? d_val : -d_val;
                    }
                }
                if (best_sq <= 16.0 && best_frame < t_frame) {
                    break;
                }
            }

            x = nx; y = ny;
            vx = nvx; vy = nvy;
            ax = nax; ay = nay;
        }
        results[a].miss = best_sq < 1e29 ? sqrt(best_sq) : 1e30;
        results[a].signed_miss = best_signed;
        results[a].confidence = 1.0;
        results[a].flight_frames = best_frame;
        results[a].target_index = best_target;
        results[a].slingshots = best_slingshots;
        results[a].max_slingshots = slingshots;
    }
}

/* ── Hidden-Mode 20-unit Residual & Total Gravity Grid ── */
#define HID_GW 145
#define HID_GH 104
#define HID_XMIN -500.0
#define HID_YMIN -500.0
#define HID_INV 0.05

static float g_hid_rax[HID_GW * HID_GH];
static float g_hid_ray[HID_GW * HID_GH];
static float g_hid_cov[HID_GW * HID_GH];
static float g_hid_tax[HID_GW * HID_GH];
static float g_hid_tay[HID_GW * HID_GH];
static float g_hid_conf[HID_GW * HID_GH];
static int g_hid_ver = -1;
static int g_hid_samples = -1;

void build_hidden_grid(
    int planet_version, int total_samples,
    int n_planets, const double* px, const double* py, const double* pr_sq, const double* pm,
    int n_cells, const int* cell_xi, const int* cell_yi,
    const double* cell_cx, const double* cell_cy,
    const double* cell_rx, const double* cell_ry,
    const double* cell_rel, const int* cell_cnt
) {
    if (g_hid_ver == planet_version && g_hid_samples == total_samples) return;
    g_hid_ver = planet_version;
    g_hid_samples = total_samples;

    if (n_planets > 64) n_planets = 64;
    __attribute__((aligned(32))) double l_px[64] = {0};
    __attribute__((aligned(32))) double l_py[64] = {0};
    __attribute__((aligned(32))) double l_pr_sq[64] = {0};
    __attribute__((aligned(32))) double l_pm[64] = {0};
    int n_pad = (n_planets + 3) & ~3;
    for (int i = 0; i < n_planets; ++i) {
        l_px[i] = px[i]; l_py[i] = py[i]; l_pr_sq[i] = pr_sq[i]; l_pm[i] = pm[i];
    }

    /* Index 100x100 cells covering xi in [-6..24], yi in [-6..16] */
    int bucket_head[32 * 24];
    int bucket_next[512];
    for (int i = 0; i < 32 * 24; ++i) bucket_head[i] = -1;
    int nc = n_cells > 512 ? 512 : n_cells;
    for (int i = 0; i < nc; ++i) {
        int bxi = cell_xi[i] + 6;
        int byi = cell_yi[i] + 6;
        if (bxi >= 0 && bxi < 32 && byi >= 0 && byi < 24) {
            int b = byi * 32 + bxi;
            bucket_next[i] = bucket_head[b];
            bucket_head[b] = i;
        }
    }

    double base_conf = 0.024 * n_planets;
    if (base_conf > 0.55) base_conf = 0.55;
    double conf_scale = 1.0 - base_conf;
    double inv_cell_sq = 1.0 / (100.0 * 100.0);

    for (int gy = 0; gy < HID_GH; ++gy) {
        double qy = HID_YMIN + (gy + 0.5) * 20.0;
        int cy_i = (int)floor(qy / 100.0);
        int row = gy * HID_GW;
        for (int gx = 0; gx < HID_GW; ++gx) {
            double qx = HID_XMIN + (gx + 0.5) * 20.0;
            int cx_i = (int)floor(qx / 100.0);
            double wx = 0.0, wy = 0.0, wt = 0.0, cov = 0.0;

            for (int xi = cx_i - 1; xi <= cx_i + 1; ++xi) {
                int bxi = xi + 6;
                if (bxi < 0 || bxi >= 32) continue;
                for (int yi = cy_i - 1; yi <= cy_i + 1; ++yi) {
                    int byi = yi + 6;
                    if (byi < 0 || byi >= 24) continue;
                    int idx = bucket_head[byi * 32 + bxi];
                    while (idx != -1) {
                        double d2 = (qx - cell_cx[idx])*(qx - cell_cx[idx]) + (qy - cell_cy[idx])*(qy - cell_cy[idx]);
                        double kernel = 1.0 / (1.0 + 2.0 * d2 * inv_cell_sq);
                        double w = kernel * cell_rel[idx];
                        wx += cell_rx[idx] * w;
                        wy += cell_ry[idx] * w;
                        wt += kernel;
                        double cnt_f = cell_cnt[idx] / 8.0;
                        if (cnt_f > 1.0) cnt_f = 1.0;
                        cov += kernel * cnt_f;
                        idx = bucket_next[idx];
                    }
                }
            }
            double rax = 0.0, ray = 0.0, rcov = 0.0;
            if (wt > 0.0) {
                double shrink = wt + 0.6;
                rax = wx / shrink;
                ray = wy / shrink;
                rcov = cov * 0.6;
                if (rcov > 1.0) rcov = 1.0;
            }
            double pax = 0.0, pay = 0.0;
            #pragma GCC ivdep
            for (int p = 0; p < n_pad; ++p) {
                double dx = l_px[p] - qx, dy = l_py[p] - qy;
                double d2 = dx*dx + dy*dy;
                if (d2 < l_pr_sq[p]) d2 = l_pr_sq[p];
                double inv_d = 1.0 / sqrt(d2);
                double f = l_pm[p] * inv_d * inv_d * inv_d;
                pax += dx * f; pay += dy * f;
            }
            int cell = row + gx;
            g_hid_rax[cell] = (float)rax;
            g_hid_ray[cell] = (float)ray;
            g_hid_cov[cell] = (float)rcov;
            g_hid_tax[cell] = (float)(pax + rax);
            g_hid_tay[cell] = (float)(pay + ray);
            double c = base_conf + conf_scale * rcov;
            if (c > 1.0) c = 1.0;
            g_hid_conf[cell] = (float)c;
        }
    }
}

void eval_hidden_batch(
    double ox, double oy,
    int n_planets, const double* px, const double* py, const double* pr_sq, const double* pm,
    int n_obstacles, const double* obx, const double* oby, const double* obr, const double* obr_sq,
    int n_enemies, const double* ex, const double* ey, const double* max_enemy_frames,
    int n_angles, const double* angles,
    double speed, double dt, int max_steps, int min_slingshots, int exact,
    EvalResult* results
) {
    if (n_planets > 64) n_planets = 64;
    __attribute__((aligned(32))) double l_px[64] = {0};
    __attribute__((aligned(32))) double l_py[64] = {0};
    __attribute__((aligned(32))) double l_pr_sq[64] = {0};
    __attribute__((aligned(32))) double l_pm[64] = {0};
    __attribute__((aligned(32))) double flyby_r_sq[64] = {0};
    int n_pad = (n_planets + 3) & ~3;
    for (int i = 0; i < n_planets; ++i) {
        l_px[i] = px[i];
        l_py[i] = py[i];
        l_pr_sq[i] = pr_sq[i];
        l_pm[i] = pm[i];
        double pr_i = sqrt(pr_sq[i]);
        double fr = pr_i + 65.0;
        flyby_r_sq[i] = fr * fr;
    }
    double base_conf = 0.024 * n_planets;
    if (base_conf > 0.55) base_conf = 0.55;
    double conf_scale = 1.0 - base_conf;
    double dt_half = 0.5 * dt;
    double dt_sq_half = 0.5 * dt * dt;

    for (int a = 0; a < n_angles; ++a) {
        double rad = angles[a] * (3.14159265358979323846 / 180.0);
        double vx = speed * cos(rad);
        double vy = -speed * sin(rad);
        double x = ox, y = oy;

        int gx0 = (int)floor((x - HID_XMIN) * HID_INV);
        int gy0 = (int)floor((y - HID_YMIN) * HID_INV);
        double ax = 0.0, ay = 0.0, c = base_conf;
        if (gx0 >= 0 && gx0 < HID_GW && gy0 >= 0 && gy0 < HID_GH) {
            int idx0 = gy0 * HID_GW + gx0;
            if (exact) {
                int near_any = 0;
                for (int p = 0; p < n_planets; ++p) {
                    double dx = l_px[p] - x, dy = l_py[p] - y;
                    if (dx*dx + dy*dy <= flyby_r_sq[p]) { near_any = 1; break; }
                }
                if (near_any) {
                    ax = g_hid_rax[idx0];
                    ay = g_hid_ray[idx0];
                    c = base_conf + conf_scale * g_hid_cov[idx0];
                    #pragma GCC ivdep
                    for (int p = 0; p < n_pad; ++p) {
                        double dx = l_px[p] - x, dy = l_py[p] - y;
                        double d2 = dx*dx + dy*dy;
                        if (d2 < l_pr_sq[p]) d2 = l_pr_sq[p];
                        double inv_d = 1.0 / sqrt(d2);
                        double f = l_pm[p] * inv_d * inv_d * inv_d;
                        ax += dx * f; ay += dy * f;
                    }
                } else {
                    ax = g_hid_tax[idx0];
                    ay = g_hid_tay[idx0];
                    c = g_hid_conf[idx0];
                }
            } else {
                ax = g_hid_tax[idx0];
                ay = g_hid_tay[idx0];
                c = g_hid_conf[idx0];
            }
        }

        double swept[64] = {0};
        double bent[64] = {0};
        int approached[64] = {0};
        int completed[64] = {0};
        int slingshots = 0;
        int left_source = 0;

        double best_sq = 1e30;
        double best_signed = 1e30;
        double best_conf = 0.0;
        double conf_total = 0.0;
        int best_target = 0;
        int best_step = 1;
        int best_slingshots = 0;

        for (int s = 0; s < max_steps; ++s) {
            conf_total += c;
            double nx = x + vx * dt + ax * dt_sq_half;
            double ny = y + vy * dt + ay * dt_sq_half;
            double sdx = nx - x, sdy = ny - y;
            double abs_dx = sdx < 0.0 ? -sdx : sdx;
            double abs_dy = sdy < 0.0 ? -sdy : sdy;
            double seg_sq = sdx*sdx + sdy*sdy;
            double v_sq = vx*vx + vy*vy;
            if (v_sq < 1e-6) v_sq = 1e-6;
            double t_frame = (s + 1) * dt;

            /* 1. Obstacle collision + soft near-graze penalty */
            int hit_obs = 0;
            for (int o = 0; o < n_obstacles; ++o) {
                double dox = nx - obx[o];
                double aox = dox < 0.0 ? -dox : dox;
                if (aox > obr[o] + 4.0 + abs_dx) continue;
                double doy = ny - oby[o];
                double aoy = doy < 0.0 ? -doy : doy;
                if (aoy > obr[o] + 4.0 + abs_dy) continue;
                double d_obs_sq;
                if (seg_sq == 0.0) {
                    d_obs_sq = dox*dox + doy*doy;
                } else {
                    double u = ((obx[o] - x)*sdx + (oby[o] - y)*sdy) / seg_sq;
                    double frac = u <= 0.0 ? 0.0 : (u >= 1.0 ? 1.0 : u);
                    double cx_o = x + frac*sdx - obx[o];
                    double cy_o = y + frac*sdy - oby[o];
                    d_obs_sq = cx_o*cx_o + cy_o*cy_o;
                }
                if (d_obs_sq <= obr_sq[o]) {
                    double src_to_obs = (ox - obx[o])*(ox - obx[o]) + (oy - oby[o])*(oy - oby[o]);
                    if (src_to_obs <= obr_sq[o] + 0.5) {
                        if (d_obs_sq < src_to_obs - 4.0) {
                            hit_obs = 1;
                            break;
                        }
                    } else {
                        hit_obs = 1;
                        break;
                    }
                }
                double graze_r = obr[o] + 3.0;
                if (d_obs_sq <= graze_r * graze_r) {
                    c *= 0.70;
                }
            }
            if (hit_obs) {
                if (best_sq <= 484.0 && best_step <= s && best_slingshots >= min_slingshots) {
                    break;
                }
                best_sq = 1e30;
                break;
            }

            /* 2. Track slingshots around confirmed/inferred planets */
            if (min_slingshots > 0) {
                for (int i = 0; i < n_planets; ++i) {
                    if (completed[i]) continue;
                    double dx = l_px[i] - nx, dy = l_py[i] - ny;
                    double d2 = dx*dx + dy*dy;
                    if (d2 <= flyby_r_sq[i] && d2 > l_pr_sq[i]) {
                        double rx = -dx, ry = -dy;
                        double radial_dot = rx * sdx + ry * sdy;
                        if (radial_dot < 0.0) approached[i] = 1;
                        if (approached[i]) {
                            double d_theta = (rx * sdy - ry * sdx) / d2;
                            swept[i] += d_theta;
                            double inv_d = 1.0 / sqrt(d2);
                            double f = l_pm[i] * inv_d * inv_d * inv_d;
                            double pax = dx * f, pay = dy * f;
                            double d_psi = fabs(vx * pay - vy * pax) * dt / v_sq;
                            bent[i] += d_psi;
                            if ((fabs(swept[i]) >= 0.85 && bent[i] >= 0.22 && radial_dot > 0.0) ||
                                (fabs(swept[i]) >= 1.50 && bent[i] >= 0.35)) {
                                completed[i] = 1;
                                slingshots++;
                            }
                        }
                    }
                }
            }

            /* 3. Enemy proximity / premature hit check */
            if (slingshots < min_slingshots) {
                int early_hit = 0;
                for (int e = 0; e < n_enemies; ++e) {
                    double edx0 = nx - ex[e], edy0 = ny - ey[e];
                    if (edx0*edx0 + edy0*edy0 > 3600.0) continue;
                    double d2;
                    if (seg_sq > 0.0) {
                        double u = ((ex[e] - x)*sdx + (ey[e] - y)*sdy) / seg_sq;
                        double frac = u <= 0.0 ? 0.0 : (u >= 1.0 ? 1.0 : u);
                        double edx = x + frac*sdx - ex[e];
                        double edy = y + frac*sdy - ey[e];
                        d2 = edx*edx + edy*edy;
                    } else {
                        d2 = edx0*edx0 + edy0*edy0;
                    }
                    if (d2 <= 23.04) {
                        early_hit = 1;
                        break;
                    }
                }
                if (early_hit) {
                    best_sq = 1e30;
                    slingshots = -1;
                    break;
                }
            } else {
                for (int e = 0; e < n_enemies; ++e) {
                    if (t_frame > max_enemy_frames[e]) continue;
                    double diff_x = nx - ex[e];
                    double abs_ex = diff_x < 0.0 ? -diff_x : diff_x;
                    double diff_y = ny - ey[e];
                    double abs_ey = diff_y < 0.0 ? -diff_y : diff_y;
                    double px_e, py_e, d2;
                    if (abs_ex > 60.0 + abs_dx || abs_ey > 60.0 + abs_dy || seg_sq == 0.0) {
                        px_e = diff_x;
                        py_e = diff_y;
                        d2 = diff_x*diff_x + diff_y*diff_y;
                    } else {
                        double u = ((ex[e] - x)*sdx + (ey[e] - y)*sdy) / seg_sq;
                        double frac = u <= 0.0 ? 0.0 : (u >= 1.0 ? 1.0 : u);
                        px_e = x + frac*sdx - ex[e];
                        py_e = y + frac*sdy - ey[e];
                        d2 = px_e*px_e + py_e*py_e;
                    }
                    if (d2 < best_sq) {
                        best_sq = d2;
                        best_target = e;
                        best_step = s + 1;
                        best_conf = conf_total / best_step;
                        best_slingshots = slingshots;
                        double d_val = sqrt(d2);
                        best_signed = (sdx * py_e - sdy * px_e) >= 0.0 ? d_val : -d_val;
                    }
                }
                if (best_sq <= 16.0 && best_step <= s) {
                    break;
                }
            }

            /* 4. Next acceleration & velocity update */
            int gxn = (int)floor((nx - HID_XMIN) * HID_INV);
            int gyn = (int)floor((ny - HID_YMIN) * HID_INV);
            double nax = 0.0, nay = 0.0;
            if (gxn >= 0 && gxn < HID_GW && gyn >= 0 && gyn < HID_GH) {
                int idxn = gyn * HID_GW + gxn;
                if (exact) {
                    int near_any = 0;
                    for (int p = 0; p < n_planets; ++p) {
                        double dx = l_px[p] - nx, dy = l_py[p] - ny;
                        if (dx*dx + dy*dy <= flyby_r_sq[p]) { near_any = 1; break; }
                    }
                    if (near_any) {
                        nax = g_hid_rax[idxn];
                        nay = g_hid_ray[idxn];
                        c = base_conf + conf_scale * g_hid_cov[idxn];
                        #pragma GCC ivdep
                        for (int p = 0; p < n_pad; ++p) {
                            double dx = l_px[p] - nx, dy = l_py[p] - ny;
                            double d2 = dx*dx + dy*dy;
                            if (d2 < l_pr_sq[p]) d2 = l_pr_sq[p];
                            double inv_d = 1.0 / sqrt(d2);
                            double f = l_pm[p] * inv_d * inv_d * inv_d;
                            nax += dx * f; nay += dy * f;
                        }
                    } else {
                        nax = g_hid_tax[idxn];
                        nay = g_hid_tay[idxn];
                        c = g_hid_conf[idxn];
                    }
                } else {
                    nax = g_hid_tax[idxn];
                    nay = g_hid_tay[idxn];
                    c = g_hid_conf[idxn];
                }
            } else {
                c = 0.0;
            }

            vx += (ax + nax) * dt_half;
            vy += (ay + nay) * dt_half;
            ax = nax; ay = nay;
            x = nx; y = ny;

            double src_d2 = (x - ox)*(x - ox) + (y - oy)*(y - oy);
            if (left_source && src_d2 <= 16.0) {
                if (best_sq > 16.0) best_sq = 1e30;
                break;
            }
            if (src_d2 > 25.0) left_source = 1;
            if (x < -500.0 || x > 2385.0 || y < -500.0 || y > 1560.0) break;
        }

        results[a].miss = best_sq < 1e29 ? sqrt(best_sq) : 1e30;
        results[a].signed_miss = best_signed;
        results[a].confidence = best_sq < 1e29 ? best_conf : 0.0;
        results[a].flight_frames = best_step * dt;
        results[a].target_index = best_target;
        results[a].slingshots = best_slingshots;
        results[a].max_slingshots = slingshots;
    }
}
"""


class _CEvalResult(ctypes.Structure):
    _fields_ = [
        ("miss", ctypes.c_double),
        ("signed_miss", ctypes.c_double),
        ("confidence", ctypes.c_double),
        ("flight_frames", ctypes.c_double),
        ("target_index", ctypes.c_int),
        ("slingshots", ctypes.c_int),
        ("max_slingshots", ctypes.c_int),
    ]


def _load_fastsim() -> ctypes.CDLL | None:
    """Compile or load cached C batch trajectory library; return None if no C compiler is available."""
    digest = hashlib.sha256(_C_SOURCE.encode("utf-8")).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir())
    so_path = cache_dir / f"nwbot_fastsim_{digest}.so"
    if not so_path.is_file():
        compiler = shutil.which("gcc") or shutil.which("cc")
        if compiler is None:
            known_nix_gcc = "/nix/store/vdaz6sk455r8sbpi7wzaf9vlz5i9yyvx-gcc-wrapper-15.2.0/bin/gcc"
            if os.path.isfile(known_nix_gcc):
                compiler = known_nix_gcc
            else:
                nix_gccs = sorted(glob.glob("/nix/store/*-gcc-wrapper-*/bin/gcc"))
                if nix_gccs:
                    compiler = nix_gccs[-1]
        if compiler is None:
            return None
        c_path = cache_dir / f"nwbot_fastsim_{digest}_{os.getpid()}.c"
        tmp_so = cache_dir / f"nwbot_fastsim_{digest}_{os.getpid()}.so"
        try:
            c_path.write_text(_C_SOURCE, encoding="utf-8")
            res = subprocess.run(
                [compiler, "-O3", "-ffast-math", "-mavx2", "-mfma", "-shared", "-fPIC", str(c_path), "-o", str(tmp_so), "-lm"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
            if res.returncode != 0:
                subprocess.run(
                    [compiler, "-O3", "-ffast-math", "-shared", "-fPIC", str(c_path), "-o", str(tmp_so), "-lm"],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                )
            tmp_so.replace(so_path)
        except Exception:
            return None
        finally:
            c_path.unlink(missing_ok=True)
            tmp_so.unlink(missing_ok=True)
    try:
        return ctypes.CDLL(str(so_path))
    except OSError:
        return None


_FASTSIM: Final = _load_fastsim()

_HIDDEN_GRID_CACHE: tuple[int, int, int, tuple[int, Any, Any, Any, Any]] | None = None


def _sync_hidden_grid_c(gravity: GravityField) -> tuple[
    int,
    ctypes.Array[ctypes.c_double],
    ctypes.Array[ctypes.c_double],
    ctypes.Array[ctypes.c_double],
    ctypes.Array[ctypes.c_double],
]:
    """Ensure the C 20-unit hidden-mode gravity grid is synchronized with GravityField."""
    global _HIDDEN_GRID_CACHE
    version_key = (gravity.planet_version, gravity.samples, len(gravity.cells))
    if _HIDDEN_GRID_CACHE is not None and _HIDDEN_GRID_CACHE[:3] == version_key:
        return _HIDDEN_GRID_CACHE[3]

    planets = gravity.planet_tuple()
    np = len(planets)
    D_NP = ctypes.c_double * max(1, np)
    px = D_NP(*(p[0] for p in planets))
    py = D_NP(*(p[1] for p in planets))
    pr_sq = D_NP(*(p[2] for p in planets))
    pm = D_NP(*(p[3] for p in planets))

    if _FASTSIM is not None:
        cell_list = gravity.cell_residuals_list()
        nc = len(cell_list)
        I_NC = ctypes.c_int * max(1, nc)
        D_NC = ctypes.c_double * max(1, nc)
        c_xi = I_NC(*(math.floor(c[0] / 100.0) for c in cell_list))
        c_yi = I_NC(*(math.floor(c[1] / 100.0) for c in cell_list))
        c_cx = D_NC(*(c[0] for c in cell_list))
        c_cy = D_NC(*(c[1] for c in cell_list))
        c_rx = D_NC(*(c[2] for c in cell_list))
        c_ry = D_NC(*(c[3] for c in cell_list))
        c_rel = D_NC(*(c[4] for c in cell_list))
        c_cnt = I_NC(*(c[5] for c in cell_list))
        _FASTSIM.build_hidden_grid(
            ctypes.c_int(gravity.planet_version),
            ctypes.c_int(gravity.samples),
            ctypes.c_int(np),
            px,
            py,
            pr_sq,
            pm,
            ctypes.c_int(nc),
            c_xi,
            c_yi,
            c_cx,
            c_cy,
            c_rx,
            c_ry,
            c_rel,
            c_cnt,
        )
    result = (np, px, py, pr_sq, pm)
    _HIDDEN_GRID_CACHE = (gravity.planet_version, gravity.samples, len(gravity.cells), result)
    return result


# ── Slingshot Verification & Geometry Helpers ────────────────────────────────

def _normalize_planet_tuples(
    planets: tuple[Planet, ...] | tuple[tuple[float, float, float, float], ...],
) -> tuple[tuple[float, float, float, float, float, float], ...]:
    """Normalize planets to (x, y, radius, radius_sq, flyby_r_sq, mass)."""
    if not planets:
        return ()
    first = planets[0]
    if isinstance(first, Planet):
        return tuple(
            (p.x, p.y, p.radius, p.radius * p.radius, (p.radius + SLINGSHOT_FLYBY_MARGIN) ** 2, p.mass)
            for p in planets  # type: ignore[union-attr]
        )
    out = []
    for cx, cy, r_sq, m in planets:  # type: ignore[misc]
        r = math.sqrt(r_sq)
        fr = r + SLINGSHOT_FLYBY_MARGIN
        out.append((cx, cy, r, r_sq, fr * fr, m))
    return tuple(out)


def count_path_slingshots(
    path: tuple[Point, ...],
    planets: tuple[Planet, ...] | tuple[tuple[float, float, float, float], ...] = (),
    target: Point | None = None,
) -> int:
    """Count how many distinct planets a trajectory path slingshotted around before reaching target."""
    if len(path) < 4:
        return 0
    pt_data = _normalize_planet_tuples(planets)
    n_p = len(pt_data)
    swept = [0.0] * n_p
    bent = [0.0] * n_p
    approached = [False] * n_p
    completed = [False] * n_p
    slingshots = 0

    stop_index = len(path) - 1
    if target is not None:
        tx, ty = target.x, target.y
        best_d2 = math.inf
        for i, pt in enumerate(path):
            d2 = (pt.x - tx) ** 2 + (pt.y - ty) ** 2
            if d2 < best_d2:
                best_d2 = d2
                stop_index = i
            if best_d2 <= PLAYER_RADIUS_SQ and i > stop_index:
                break

    for idx in range(min(stop_index, len(path) - 1)):
        p0 = path[idx]
        p1 = path[idx + 1]
        sdx = p1.x - p0.x
        sdy = p1.y - p0.y
        v_sq = sdx * sdx + sdy * sdy
        if v_sq < 1e-6:
            continue
        for i, (px, py, _, pr_sq, fly_sq, pm) in enumerate(pt_data):
            if completed[i]:
                continue
            dx = px - p1.x
            dy = py - p1.y
            d2 = dx * dx + dy * dy
            if pr_sq < d2 <= fly_sq:
                rx, ry = -dx, -dy
                radial_dot = rx * sdx + ry * sdy
                if radial_dot < 0.0:
                    approached[i] = True
                if approached[i]:
                    d_theta = (rx * sdy - ry * sdx) / d2
                    swept[i] += d_theta
                    inv_d = 1.0 / math.sqrt(d2)
                    f = pm * inv_d * inv_d * inv_d
                    pax, pay = dx * f, dy * f
                    d_psi = abs(sdx * pay - sdy * pax) / v_sq
                    bent[i] += d_psi
                    if (abs(swept[i]) >= SLINGSHOT_MIN_SWEEP and bent[i] >= SLINGSHOT_MIN_BEND and radial_dot > 0.0) or (
                        abs(swept[i]) >= SLINGSHOT_DEEP_SWEEP and bent[i] >= SLINGSHOT_DEEP_BEND
                    ):
                        completed[i] = True
                        slingshots += 1
    return slingshots


def _direct_target(context: AimContext) -> tuple[Point, float]:
    target = min(context.enemies, key=lambda enemy: math.hypot(enemy.x - context.origin.x, enemy.y - context.origin.y))
    angle = math.degrees(math.atan2(context.origin.y - target.y, target.x - context.origin.x))
    return target, angle


def _available_speeds(energy: float) -> tuple[float, ...]:
    return tuple(speed for speed in SHOT_SPEEDS if speed + ENERGY_RESERVE <= energy)


def _segment_distance(start: Point, end: Point, target: Point) -> float:
    dx, dy = end.x - start.x, end.y - start.y
    length_squared = dx * dx + dy * dy
    fraction = 0.0 if length_squared == 0 else min(1.0, max(0.0, ((target.x - start.x) * dx + (target.y - start.y) * dy) / length_squared))
    return math.hypot(start.x + fraction * dx - target.x, start.y + fraction * dy - target.y)


def _closest_approach(enemies: tuple[Point, ...], start: Point, end: Point) -> tuple[float, int]:
    dx, dy = end.x - start.x, end.y - start.y
    length_squared = dx * dx + dy * dy
    best_squared, target_index = math.inf, 0
    for index, target in enumerate(enemies):
        fraction = 0.0 if length_squared == 0 else min(1.0, max(0.0, ((target.x - start.x) * dx + (target.y - start.y) * dy) / length_squared))
        ex, ey = start.x + fraction * dx - target.x, start.y + fraction * dy - target.y
        distance_squared = ex * ex + ey * ey
        if distance_squared < best_squared:
            best_squared, target_index = distance_squared, index
    return math.sqrt(best_squared), target_index


def _candidate_angles(
    context: AimContext,
    planets: tuple[Planet, ...] | tuple[tuple[float, float, float, float], ...] = (),
    min_slingshots: int = 0,
) -> tuple[float, ...]:
    """Generate dense full-circle candidate angles plus planet-limb gravitational slingshot tangents."""
    ox, oy = context.origin.x, context.origin.y
    if _FASTSIM is not None:
        step_deg = 0.08 if min_slingshots >= 4 else (0.10 if min_slingshots == 3 else (0.15 if min_slingshots >= 2 else 0.35))
        bin_size = 0.04 if min_slingshots >= 4 else (0.05 if min_slingshots == 3 else (0.07 if min_slingshots >= 2 else 0.18))
    else:
        step_deg = 1.5 if min_slingshots > 0 else 3.0
        bin_size = 0.8 if min_slingshots > 0 else 1.5

    bins: dict[int, float] = {}
    n_base = round(360.0 / step_deg)
    for i in range(n_base):
        a = (i * step_deg) % 360.0
        bins[int(a / bin_size)] = a

    if min_slingshots == 0:
        for target in context.enemies:
            bearing = math.degrees(math.atan2(oy - target.y, target.x - ox)) % 360.0
            for offset in (-18, -15, -12.5, -10.2, -8.2, -6.5, -5.0, -3.8, -2.8, -2.0, -1.3, -0.7, 0.0, 0.7, 1.3, 2.0, 2.8, 3.8, 5.0, 6.5, 8.2, 10.2, 12.5, 15, 18):
                a = (bearing + offset) % 360.0
                bins[int(a / bin_size)] = a

    pt_data = _normalize_planet_tuples(planets)
    clearances = (2.0, 4.5, 7.5, 11.5, 16.5, 22.5, 30.0, 40.0, 52.0) if min_slingshots > 0 else (6.0, 16.0, 32.0)
    deltas = (-0.7, -0.35, -0.15, 0.0, 0.15, 0.35, 0.7) if min_slingshots > 0 else (0.0,)
    for px, py, pr, _, _, _ in pt_data:
        dist = math.hypot(px - ox, py - oy)
        if dist <= pr + 2.0:
            continue
        bearing = math.degrees(math.atan2(oy - py, px - ox)) % 360.0
        for cl in clearances:
            ratio = min(0.99, (pr + cl) / dist)
            limb_off = math.degrees(math.asin(ratio))
            for d in deltas:
                a1 = (bearing + limb_off + d) % 360.0
                a2 = (bearing - limb_off + d) % 360.0
                bins[int(a1 / bin_size)] = a1
                bins[int(a2 / bin_size)] = a2

    return tuple(sorted(bins.values()))


def _capture_radius(oradius: float, speed: float) -> float:
    """Return speed-dependent gravitational capture radius for straight-line ray clearance."""
    r = max(20.0, oradius - 6.0)
    return r * math.sqrt(1.0 + (r * r) / (5.0 * speed * speed)) + 6.0


def _exploration_shot(
    context: AimContext,
    speeds: tuple[float, ...],
    obstacles: tuple[tuple[float, float, float], ...] = (),
    exhausted_targets: set[tuple[Point, float]] | frozenset[tuple[Point, float]] = frozenset(),
    gravity: GravityField | None = None,
) -> ShotPlan:
    min_slingshots = context.min_slingshots
    ordered = sorted(context.enemies, key=lambda enemy: math.hypot(enemy.x - context.origin.x, enemy.y - context.origin.y))
    target_pool = ordered[:min(3, len(ordered))] if min_slingshots == 0 else ordered
    enemy_index = context.shot_number % len(target_pool)
    rotated_enemies = target_pool[enemy_index:] + target_pool[:enemy_index]
    target = rotated_enemies[0]
    origin_x, origin_y = context.origin.x, context.origin.y
    bearing = math.degrees(math.atan2(origin_y - target.y, target.x - origin_x))

    if min_slingshots > 0:
        # When slingshots are required, never aim directly at an enemy during exploration;
        # fire grazing probes at wide angles to discover planet gravity wells safely.
        offsets = (-22.0, 22.0, -35.0, 35.0, -50.0, 50.0, -68.0, 68.0, -90.0, 90.0, -115.0, 115.0, -145.0, 145.0, 180.0)
        offset_index = context.shot_number % 7
        rotated_offsets = offsets[offset_index:7] + offsets[:offset_index] + offsets[7:]
        candidate_speeds = [s for s in (20.0, 15.0, 30.0, 10.0, 5.0) if s in speeds] or [speeds[-1]]
    else:
        rotated_offsets = (0.0, -1.2, 1.2, -2.5, 2.5, -4.5, 4.5, -7.5, 7.5, -12.0, 12.0, -18.0, 18.0, -26.0, 26.0)
        candidate_speeds = [s for s in (20.0, 15.0, 30.0) if s in speeds] or [speeds[-1]]
    sim_obstacles = tuple((ox, oy, oradius, oradius * oradius) for ox, oy, oradius in obstacles)
    enemy_coords = tuple((e.x, e.y) for e in context.enemies)
    enemy_bearings = tuple(math.degrees(math.atan2(origin_y - e.y, e.x - origin_x)) % 360.0 for e in context.enemies)
    best_candidate: tuple[float, ShotPlan] | None = None

    for enemy in rotated_enemies:
        for speed in candidate_speeds:
            if (enemy, speed) in exhausted_targets:
                continue
            obstacle_data = tuple(
                (ox, oy, cap_r, cap_r * cap_r)
                for ox, oy, oradius in obstacles
                for cap_r in (_capture_radius(oradius, speed),)
            )
            b = math.degrees(math.atan2(origin_y - enemy.y, enemy.x - origin_x))
            dist = math.hypot(enemy.x - origin_x, enemy.y - origin_y)
            traj = ShotTrajectory(context, speed)
            for offset in rotated_offsets:
                cand_angle = (b + offset) % 360.0
                if min_slingshots > 0 and any(abs((cand_angle - eb + 180.0) % 360.0 - 180.0) < 12.0 for eb in enemy_bearings):
                    continue
                rad = math.radians(cand_angle)
                ray_dx = dist * math.cos(rad)
                ray_dy = -dist * math.sin(rad)
                seg_sq = ray_dx * ray_dx + ray_dy * ray_dy
                clear = True
                min_obstacle_clearance = math.inf
                for ox, oy, cap_r, r_sq in obstacle_data:
                    if seg_sq == 0.0:
                        d_sq = (origin_x - ox) ** 2 + (origin_y - oy) ** 2
                        if d_sq <= r_sq:
                            clear = False
                        min_obstacle_clearance = min(min_obstacle_clearance, math.sqrt(d_sq) - cap_r)
                        continue
                    u = ((ox - origin_x) * ray_dx + (oy - origin_y) * ray_dy) / seg_sq
                    if u <= 0.0:
                        continue
                    frac = min(1.0, u)
                    d_sq = (origin_x + frac * ray_dx - ox) ** 2 + (origin_y + frac * ray_dy - oy) ** 2
                    if d_sq <= r_sq:
                        clear = False
                    min_obstacle_clearance = min(min_obstacle_clearance, math.sqrt(d_sq) - cap_r)
                if clear and gravity is not None and (gravity.paths_seen > 0 or sim_obstacles or min_slingshots > 0):
                    # Verify trajectory does not crash into an obstacle or hit an enemy before min_slingshots
                    check_ctx = AimContext(context.origin, context.enemies, context.shot_number, 0)
                    miss0, _, _, _ = _trajectory_score(
                        ShotTrajectory(check_ctx, speed), cand_angle, gravity, sim_obstacles, enemy_coords, max_steps=200
                    )
                    if math.isinf(miss0):
                        clear = False
                        min_obstacle_clearance = min(min_obstacle_clearance, -10.0)
                    elif min_slingshots > 0 and miss0 <= 12.0:
                        # Avoid accidentally hitting an enemy with 0 slingshots during exploration!
                        clear = False
                        min_obstacle_clearance = min(min_obstacle_clearance, -25.0)
                if clear:
                    return ShotPlan(cand_angle, speed, False, enemy, 0)
                if best_candidate is None or min_obstacle_clearance > best_candidate[0]:
                    best_candidate = (min_obstacle_clearance, ShotPlan(cand_angle, speed, False, enemy, 0))

    if best_candidate is not None:
        return best_candidate[1]
    fallback_off = rotated_offsets[0] if min_slingshots == 0 else 45.0
    return ShotPlan((bearing + fallback_off) % 360.0, candidate_speeds[0], False, target, 0)


def _planning_frames(trajectory: ShotTrajectory) -> int:
    origin = trajectory.context.origin
    min_slingshots = trajectory.context.min_slingshots
    distance = max(math.hypot(target.x - origin.x, target.y - origin.y) for target in trajectory.context.enemies)
    if min_slingshots <= 0:
        return min(420, max(120, math.ceil(2.3 * distance / trajectory.speed + 45)))
    return min(1400, max(450 + min_slingshots * 180, math.ceil((2.5 + 0.85 * min_slingshots) * distance / trajectory.speed + 120)))


def _trajectory_score(
    trajectory: ShotTrajectory,
    angle: float,
    gravity: GravityField,
    obstacle_data: tuple[tuple[float, float, float, float], ...] = (),
    enemy_coords: tuple[tuple[float, float], ...] = (),
    max_steps: int | None = None,
    exact: bool = False,
) -> tuple[float, float, int, int]:
    """Score target proximity, observation confidence, obstacle avoidance, and slingshot count."""
    context = trajectory.context
    min_slingshots = context.min_slingshots
    origin_x, origin_y = context.origin.x, context.origin.y
    dt = trajectory.timestep
    speed = trajectory.speed
    if not enemy_coords:
        enemy_coords = tuple((e.x, e.y) for e in context.enemies)
    if max_steps is None:
        max_steps = round(_planning_frames(trajectory) / dt)

    if _FASTSIM is not None:
        np, px, py, pr_sq, pm = _sync_hidden_grid_c(gravity)
        no = len(obstacle_data)
        D_NO = ctypes.c_double * max(1, no)
        obx = D_NO(*(o[0] for o in obstacle_data))
        oby = D_NO(*(o[1] for o in obstacle_data))
        obr = D_NO(*(o[2] for o in obstacle_data))
        obr_sq = D_NO(*(o[3] for o in obstacle_data))
        ne = len(enemy_coords)
        D_NE = ctypes.c_double * max(1, ne)
        ex = D_NE(*(e[0] for e in enemy_coords))
        ey = D_NE(*(e[1] for e in enemy_coords))
        if min_slingshots > 0:
            max_ef = D_NE(*(max_steps * dt + 10.0 for _ in enemy_coords))
        else:
            max_ef = D_NE(*(2.2 * math.hypot(e[0] - origin_x, e[1] - origin_y) / speed + 45.0 for e in enemy_coords))
        ang_arr = (ctypes.c_double * 1)(angle % 360.0)
        res_arr = (_CEvalResult * 1)()
        _FASTSIM.eval_hidden_batch(
            ctypes.c_double(origin_x),
            ctypes.c_double(origin_y),
            ctypes.c_int(np),
            px,
            py,
            pr_sq,
            pm,
            ctypes.c_int(no),
            obx,
            oby,
            obr,
            obr_sq,
            ctypes.c_int(ne),
            ex,
            ey,
            max_ef,
            ctypes.c_int(1),
            ang_arr,
            ctypes.c_double(speed),
            ctypes.c_double(dt),
            ctypes.c_int(max_steps),
            ctypes.c_int(min_slingshots),
            ctypes.c_int(1 if exact else 0),
            res_arr,
        )
        r0 = res_arr[0]
        miss = math.inf if r0.miss >= 1e29 else r0.miss
        return miss, r0.confidence, max(1, round(r0.flight_frames / dt)), r0.target_index

    # Pure-Python fallback
    rad = math.radians(angle)
    vx = speed * math.cos(rad)
    vy = -speed * math.sin(rad)
    best_sq = math.inf
    target_index = 0
    best_step = 1
    best_conf = 0.0
    confidence_total = 0.0
    left_source = False
    x, y = origin_x, origin_y
    _sqrt = math.sqrt
    _floor = math.floor

    planets = gravity.planet_tuple()
    n_p = len(planets)
    flyby_r_sq = tuple((_sqrt(r_sq) + SLINGSHOT_FLYBY_MARGIN) ** 2 for _, _, r_sq, _ in planets)
    swept = [0.0] * n_p
    bent = [0.0] * n_p
    approached = [False] * n_p
    completed = [False] * n_p
    slingshots = 0

    res_cache = gravity.residual_cache
    res_at = gravity.residual_at_xy
    acc_cache = gravity.acceleration_cache
    estimate = gravity._estimate_at_xy
    base_conf = min(0.55, 0.024 * n_p)
    conf_scale = 1.0 - base_conf

    k0_x = int(x * 0.05) if x >= 0.0 else _floor(x * 0.05)
    k0_y = int(y * 0.05) if y >= 0.0 else _floor(y * 0.05)
    key0 = (k0_x, k0_y)
    if exact:
        res0 = res_cache.get(key0)
        if res0 is None:
            res0 = res_at(x, y)
        ax, ay, cov0 = res0
        c = base_conf + conf_scale * cov0
        for cx, cy, r_sq, m in planets:
            pdx = cx - x
            pdy = cy - y
            d_sq = pdx * pdx + pdy * pdy
            if d_sq < r_sq:
                d_sq = r_sq
            f = m / (d_sq * _sqrt(d_sq))
            ax += pdx * f
            ay += pdy * f
    else:
        acc0 = acc_cache.get(key0)
        if acc0 is None:
            acc0 = estimate((k0_x + 0.5) * 20.0, (k0_y + 0.5) * 20.0)
            acc_cache[key0] = acc0
        ax, ay, c = acc0

    max_enemy_steps = tuple(
        max_steps + 10
        if min_slingshots > 0
        else round((2.2 * math.hypot(ex - origin_x, ey - origin_y) / speed + 45.0) / dt)
        for ex, ey in enemy_coords
    )

    dt_sq_half = 0.5 * dt * dt
    dt_half = 0.5 * dt

    for step in range(max_steps):
        confidence_total += c
        nx = x + vx * dt + ax * dt_sq_half
        ny = y + vy * dt + ay * dt_sq_half
        dx = nx - x
        dy = ny - y
        abs_dx = -dx if dx < 0.0 else dx
        abs_dy = -dy if dy < 0.0 else dy
        seg_len_sq = dx * dx + dy * dy
        v_sq = max(1e-6, vx * vx + vy * vy)

        for ox, oy, oradius, r_sq in obstacle_data:
            diff_ox = nx - ox
            abs_ox = -diff_ox if diff_ox < 0.0 else diff_ox
            if abs_ox > oradius + 4.0 + abs_dx:
                continue
            diff_oy = ny - oy
            abs_oy = -diff_oy if diff_oy < 0.0 else diff_oy
            if abs_oy > oradius + 4.0 + abs_dy:
                continue
            if seg_len_sq == 0.0:
                d_obs_sq = diff_ox * diff_ox + diff_oy * diff_oy
            else:
                u = ((ox - x) * dx + (oy - y) * dy) / seg_len_sq
                frac = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u)
                d_obs_sq = (x + frac * dx - ox) ** 2 + (y + frac * dy - oy) ** 2
            if d_obs_sq <= r_sq:
                if best_sq <= 484.0 and best_step <= step and slingshots >= min_slingshots:
                    return _sqrt(best_sq), best_conf, best_step, target_index
                return math.inf, 0.0, step + 1, target_index
            if d_obs_sq <= (oradius + 3.0) ** 2:
                c *= 0.70

        for i, (cx, cy, r_sq, m) in enumerate(planets):
            if completed[i]:
                continue
            pdx = cx - nx
            pdy = cy - ny
            d_sq = pdx * pdx + pdy * pdy
            if r_sq < d_sq <= flyby_r_sq[i]:
                rx, ry = -pdx, -pdy
                radial_dot = rx * dx + ry * dy
                if radial_dot < 0.0:
                    approached[i] = True
                if approached[i]:
                    swept[i] += (rx * dy - ry * dx) / d_sq
                    f = m / (d_sq * _sqrt(d_sq))
                    pax, pay = pdx * f, pdy * f
                    bent[i] += abs(vx * pay - vy * pax) * dt / v_sq
                    if (abs(swept[i]) >= SLINGSHOT_MIN_SWEEP and bent[i] >= SLINGSHOT_MIN_BEND and radial_dot > 0.0) or (
                        abs(swept[i]) >= SLINGSHOT_DEEP_SWEEP and bent[i] >= SLINGSHOT_DEEP_BEND
                    ):
                        completed[i] = True
                        slingshots += 1

        if slingshots < min_slingshots:
            for ex, ey in enemy_coords:
                if (nx - ex) ** 2 + (ny - ey) ** 2 > 3600.0:
                    continue
                if seg_len_sq == 0.0:
                    d_sq = (nx - ex) ** 2 + (ny - ey) ** 2
                else:
                    u = ((ex - x) * dx + (ey - y) * dy) / seg_len_sq
                    frac = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u)
                    d_sq = (x + frac * dx - ex) ** 2 + (y + frac * dy - ey) ** 2
                if d_sq <= EARLY_HIT_RADIUS_SQ:
                    return math.inf, 0.0, step + 1, target_index
        else:
            for idx, (ex, ey) in enumerate(enemy_coords):
                if step > max_enemy_steps[idx]:
                    continue
                diff_x = nx - ex
                abs_diff_x = -diff_x if diff_x < 0.0 else diff_x
                diff_y = ny - ey
                abs_diff_y = -diff_y if diff_y < 0.0 else diff_y
                if abs_diff_x > 60.0 + abs_dx or abs_diff_y > 60.0 + abs_dy or seg_len_sq == 0.0:
                    d_sq = diff_x * diff_x + diff_y * diff_y
                else:
                    u = ((ex - x) * dx + (ey - y) * dy) / seg_len_sq
                    frac = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u)
                    d_sq = (x + frac * dx - ex) ** 2 + (y + frac * dy - ey) ** 2
                if d_sq < best_sq:
                    best_sq, target_index = d_sq, idx
                    best_step = step + 1
                    best_conf = confidence_total / best_step

            if best_sq <= PLAYER_RADIUS_SQ and best_step <= step:
                return _sqrt(best_sq), best_conf, best_step, target_index

        k_nx = int(nx * 0.05) if nx >= 0.0 else _floor(nx * 0.05)
        k_ny = int(ny * 0.05) if ny >= 0.0 else _floor(ny * 0.05)
        key_n = (k_nx, k_ny)
        if exact:
            res_n = res_cache.get(key_n)
            if res_n is None:
                res_n = res_at(nx, ny)
            nax, nay, cov = res_n
            c = base_conf + conf_scale * cov
            for cx, cy, r_sq, m in planets:
                pdx = cx - nx
                pdy = cy - ny
                d_sq = pdx * pdx + pdy * pdy
                if d_sq < r_sq:
                    d_sq = r_sq
                f = m / (d_sq * _sqrt(d_sq))
                nax += pdx * f
                nay += pdy * f
        else:
            acc_n = acc_cache.get(key_n)
            if acc_n is None:
                acc_n = estimate((k_nx + 0.5) * 20.0, (k_ny + 0.5) * 20.0)
                acc_cache[key_n] = acc_n
            nax, nay, c = acc_n

        vx += (ax + nax) * dt_half
        vy += (ay + nay) * dt_half
        ax, ay = nax, nay
        x, y = nx, ny
        src_dist_sq = (x - origin_x) ** 2 + (y - origin_y) ** 2
        if left_source and src_dist_sq <= PLAYER_RADIUS_SQ:
            return math.inf, 0.0, step + 1, target_index
        left_source |= src_dist_sq > 25.0
        if x < -500.0 or x > 2385.0 or y < -500.0 or y > 1560.0:
            break

    return _sqrt(best_sq), best_conf if best_sq < math.inf else 0.0, best_step, target_index


def _single_target_eval(
    origin_x: float,
    origin_y: float,
    ex: float,
    ey: float,
    speed: float,
    angle: float,
    dt: float,
    max_steps: int,
    gravity: GravityField,
    obstacle_data: tuple[tuple[float, float, float, float], ...],
    min_slingshots: int = 0,
    all_enemies: tuple[tuple[float, float], ...] = (),
) -> tuple[float, float, float, float]:
    """Exact continuous-gravity trajectory evaluation returning (signed_miss, abs_miss, confidence, flight_time)."""
    if _FASTSIM is not None:
        np, px, py, pr_sq, pm = _sync_hidden_grid_c(gravity)
        no = len(obstacle_data)
        D_NO = ctypes.c_double * max(1, no)
        obx = D_NO(*(o[0] for o in obstacle_data))
        oby = D_NO(*(o[1] for o in obstacle_data))
        obr = D_NO(*(o[2] for o in obstacle_data))
        obr_sq = D_NO(*(o[3] for o in obstacle_data))
        ex_arr = (ctypes.c_double * 1)(ex)
        ey_arr = (ctypes.c_double * 1)(ey)
        max_ef = (ctypes.c_double * 1)(max_steps * dt + 10.0)
        ang_arr = (ctypes.c_double * 1)(angle % 360.0)
        res_arr = (_CEvalResult * 1)()
        _FASTSIM.eval_hidden_batch(
            ctypes.c_double(origin_x),
            ctypes.c_double(origin_y),
            ctypes.c_int(np),
            px,
            py,
            pr_sq,
            pm,
            ctypes.c_int(no),
            obx,
            oby,
            obr,
            obr_sq,
            ctypes.c_int(1),
            ex_arr,
            ey_arr,
            max_ef,
            ctypes.c_int(1),
            ang_arr,
            ctypes.c_double(speed),
            ctypes.c_double(dt),
            ctypes.c_int(max_steps),
            ctypes.c_int(min_slingshots),
            ctypes.c_int(1),
            res_arr,
        )
        r0 = res_arr[0]
        if r0.miss >= 1e29:
            return math.inf, math.inf, 0.0, r0.flight_frames
        return r0.signed_miss, r0.miss, r0.confidence, r0.flight_frames

    # Pure-Python fallback
    ctx = AimContext(Point(origin_x, origin_y), (Point(ex, ey),), 0, min_slingshots)
    miss, conf, steps, _ = _trajectory_score(
        ShotTrajectory(ctx, speed, dt), angle, gravity, obstacle_data, ((ex, ey),), max_steps=max_steps, exact=True
    )
    if math.isinf(miss):
        return math.inf, math.inf, 0.0, steps * dt
    bearing = math.degrees(math.atan2(origin_y - ey, ex - origin_x))
    sign = 1.0 if ((angle - bearing + 180.0) % 360.0 - 180.0) >= 0.0 else -1.0
    return sign * miss, miss, conf, steps * dt


def choose_hidden_shot(
    context: AimContext,
    gravity: GravityField,
    energy: float,
    obstacles: tuple[tuple[float, float, float], ...] = (),
    engaged_target: Point | None = None,
    exhausted_targets: set[tuple[Point, float]] | frozenset[tuple[Point, float]] = frozenset(),
    crashed_angles: tuple[tuple[float, float], ...] = (),
) -> ShotPlan | None:
    """Choose a physics-simulated, obstacle-avoiding angle and speed (with min_slingshots constraint), or wait for energy."""
    min_slingshots = context.min_slingshots
    speeds = _available_speeds(energy)
    if not speeds or (min_slingshots == 0 and max(speeds) < 10.0):
        return None
    planets_tuple = gravity.planet_tuple()
    if (gravity.paths_seen == 0 and not obstacles) or (min_slingshots > 0 and len(planets_tuple) < min_slingshots):
        return _exploration_shot(context, speeds, obstacles, exhausted_targets, gravity)

    obstacle_data = tuple((ox, oy, oradius, oradius * oradius) for ox, oy, oradius in obstacles)
    enemy_coords = tuple((e.x, e.y) for e in context.enemies)
    origin_x, origin_y = context.origin.x, context.origin.y
    distances = [math.hypot(e.x - origin_x, e.y - origin_y) for e in context.enemies]
    min_distance = min(distances) if distances else 0.0
    max_distance = max(distances) if distances else 0.0

    if min_slingshots > 0:
        preferred = [s for s in (15.0, 20.0, 10.0, 5.0, 30.0) if s in speeds]
        eval_speeds = tuple(preferred[:4]) if preferred else speeds[:1]
    elif max_distance < 550.0:
        preferred = [s for s in (30.0, 20.0, 40.0, 15.0, 10.0) if s in speeds]
        eval_speeds = tuple(preferred[:4]) if preferred else speeds[:1]
    elif min_distance < 450.0:
        preferred = [s for s in (30.0, 20.0, 40.0, 15.0, 10.0) if s in speeds]
        eval_speeds = tuple(preferred[:4]) if preferred else speeds[:1]
    else:
        preferred = [s for s in (30.0, 40.0, 20.0, 15.0, 10.0) if s in speeds]
        eval_speeds = tuple(preferred[:4]) if preferred else speeds[:1]

    candidates = _candidate_angles(context, planets_tuple, min_slingshots)
    choices: list[tuple[bool, float, float, float, int, float, float, int]] = []

    if _FASTSIM is not None:
        np, px, py, pr_sq, pm = _sync_hidden_grid_c(gravity)
        no = len(obstacle_data)
        D_NO = ctypes.c_double * max(1, no)
        obx = D_NO(*(o[0] for o in obstacle_data))
        oby = D_NO(*(o[1] for o in obstacle_data))
        obr = D_NO(*(o[2] for o in obstacle_data))
        obr_sq = D_NO(*(o[3] for o in obstacle_data))
        ne = len(enemy_coords)
        D_NE = ctypes.c_double * max(1, ne)
        ex = D_NE(*(e[0] for e in enemy_coords))
        ey = D_NE(*(e[1] for e in enemy_coords))

        direct_hit_count = 0
        for s_idx, speed in enumerate(eval_speeds):
            blocked_for_speed = tuple(ang for spd, ang in crashed_angles if abs(spd - speed) < 0.1)
            valid_angs = [
                angle
                for angle in candidates
                if not any(abs((angle - bang + 180.0) % 360.0 - 180.0) <= 1.4 for bang in blocked_for_speed)
            ]
            if not valid_angs:
                continue
            n_ang = len(valid_angs)
            ang_arr = (ctypes.c_double * n_ang)(*valid_angs)
            res_arr = (_CEvalResult * n_ang)()
            coarse_dt = 1.0 if min_slingshots > 0 else 1.5
            if min_slingshots > 0:
                max_frames = min(1100.0, max(420.0 + min_slingshots * 160.0, 2.4 * max_distance / speed + 100.0))
                max_ef = D_NE(*(max_frames + 10.0 for _ in enemy_coords))
            else:
                max_frames = min(320.0, max(85.0, 1.85 * max_distance / speed + 35.0))
                max_ef = D_NE(*(1.85 * math.hypot(e[0] - origin_x, e[1] - origin_y) / speed + 35.0 for e in enemy_coords))
            max_steps = round(max_frames / coarse_dt)
            _FASTSIM.eval_hidden_batch(
                ctypes.c_double(origin_x),
                ctypes.c_double(origin_y),
                ctypes.c_int(np),
                px,
                py,
                pr_sq,
                pm,
                ctypes.c_int(no),
                obx,
                oby,
                obr,
                obr_sq,
                ctypes.c_int(ne),
                ex,
                ey,
                max_ef,
                ctypes.c_int(n_ang),
                ang_arr,
                ctypes.c_double(speed),
                ctypes.c_double(coarse_dt),
                ctypes.c_int(max_steps),
                ctypes.c_int(min_slingshots),
                ctypes.c_int(1 if min_slingshots > 0 or np > 0 else 0),
                res_arr,
            )
            for i in range(n_ang):
                r = res_arr[i]
                if r.miss >= 1e29:
                    continue
                if speed < 10.0 and obstacles and r.miss > (28.0 if min_slingshots > 0 else 16.0):
                    continue
                target_pt = context.enemies[r.target_index]
                if (target_pt, speed) in exhausted_targets:
                    continue
                is_engaged = (
                    engaged_target is not None
                    and math.hypot(target_pt.x - engaged_target.x, target_pt.y - engaged_target.y) <= PLAYER_RADIUS
                )
                engagement_bonus = 6.0 if is_engaged else 0.0
                speed_scale = 18.0 / max(10.0, speed)
                uncertainty = 18.0 * (1.0 - r.confidence) * speed_scale
                speed_penalty = (40.0 - speed) * 0.08
                ff_weight = 0.015 if min_slingshots > 0 else 0.07
                flight_penalty = r.flight_frames * ff_weight
                dist_to_target = math.hypot(target_pt.x - origin_x, target_pt.y - origin_y)
                dist_penalty = (dist_to_target / 100.0) * 0.35 * (1.0 - r.confidence)
                miss_pen = max(0.0, r.miss - PLAYER_RADIUS) + 0.35 * min(r.miss, PLAYER_RADIUS)
                cost = miss_pen + uncertainty + speed_penalty + flight_penalty + dist_penalty - engagement_bonus
                is_hit_cand = (r.miss <= PLAYER_RADIUS) and (min_slingshots > 0 or r.confidence >= 0.50 or speed >= 20.0)
                if is_hit_cand:
                    direct_hit_count += 1
                choices.append((not is_hit_cand, cost, speed, valid_angs[i], r.target_index, r.confidence, r.flight_frames, r.slingshots))
            if direct_hit_count >= 2:
                break
    else:
        for speed in eval_speeds:
            blocked_for_speed = tuple(ang for spd, ang in crashed_angles if abs(spd - speed) < 0.1)
            coarse_dt = 1.5
            trajectory = ShotTrajectory(context, speed, timestep=coarse_dt)
            max_steps = round(_planning_frames(trajectory) / coarse_dt)
            for angle in candidates:
                if any(abs((angle - bang + 180.0) % 360.0 - 180.0) <= 1.5 for bang in blocked_for_speed):
                    continue
                miss, confidence, steps, target_index = _trajectory_score(
                    trajectory, angle, gravity, obstacle_data, enemy_coords, max_steps=max_steps, exact=False
                )
                if math.isinf(miss):
                    continue
                if speed < 10.0 and obstacles and miss > 16.0:
                    continue
                target_pt = context.enemies[target_index]
                if (target_pt, speed) in exhausted_targets:
                    continue
                is_engaged = (
                    engaged_target is not None
                    and math.hypot(target_pt.x - engaged_target.x, target_pt.y - engaged_target.y) <= PLAYER_RADIUS
                )
                engagement_bonus = 6.0 if is_engaged else 0.0
                flight_time = steps * coarse_dt
                speed_scale = 18.0 / max(10.0, speed)
                uncertainty = 18.0 * (1.0 - confidence) * speed_scale
                speed_penalty = (40.0 - speed) * 0.08
                ff_weight = 0.015 if min_slingshots > 0 else 0.07
                flight_penalty = flight_time * ff_weight
                miss_pen = max(0.0, miss - PLAYER_RADIUS) + 0.35 * min(miss, PLAYER_RADIUS)
                cost = miss_pen + uncertainty + speed_penalty + flight_penalty - engagement_bonus
                is_hit_cand = (miss <= PLAYER_RADIUS) and (min_slingshots > 0 or confidence >= 0.50 or speed >= 20.0)
                choices.append((not is_hit_cand, cost, speed, angle, target_index, confidence, flight_time, min_slingshots))

    if not choices:
        if max(speeds) < 15.0 and obstacles:
            return None
        return _exploration_shot(context, speeds, obstacles, exhausted_targets, gravity)

    ranked = sorted(choices)
    max_finalists = 5 if min_slingshots > 0 else 4
    finalists: list[tuple[bool, float, float, float, int, float, float, int]] = []
    for choice in ranked:
        if all(choice[4] != other[4] for other in finalists):
            finalists.append(choice)
        if len(finalists) == max_finalists:
            break
    for choice in ranked:
        if len(finalists) >= max_finalists:
            break
        if all(choice[2] != other[2] or abs((choice[3] - other[3] + 180) % 360 - 180) >= 3.0 for other in finalists):
            finalists.append(choice)

    # Stage 2: Refine each finalist corridor with exact continuous planet gravity (dt=0.5)
    stage2_winners: list[tuple[float, float, float, float, int, int, list[tuple[float, float]]]] = []
    s2_offsets = (
        tuple(k * 0.04 for k in range(-15, 16))
        + tuple(k * 0.12 for k in range(-14, -5))
        + tuple(k * 0.12 for k in range(6, 15))
    ) if _FASTSIM is not None else (0.0, -0.5, 0.5, -1.1, 1.1, -1.8, 1.8, -2.6, 2.6)
    for _, _, speed, base_angle, index, _, coarse_flight, coarse_slingshots in finalists:
        blocked_for_speed = tuple(ang for spd, ang in crashed_angles if abs(spd - speed) < 0.1)
        target_pt = context.enemies[index]
        dist_to_target = math.hypot(target_pt.x - origin_x, target_pt.y - origin_y)
        est_frames = max(int(coarse_flight) + 28, int(1.3 * dist_to_target / speed) + 20)
        refine_frames = min(1200 if min_slingshots > 0 else 320, max(55, est_frames))
        s2_dt = 0.5 if _FASTSIM is not None else 1.0
        refine_steps = round(refine_frames / s2_dt)

        samples_s2: list[tuple[float, float]] = []
        best_med: tuple[float, float, float, float, int] | None = None

        if _FASTSIM is not None:
            np, px, py, pr_sq, pm = _sync_hidden_grid_c(gravity)
            no = len(obstacle_data)
            D_NO = ctypes.c_double * max(1, no)
            obx = D_NO(*(o[0] for o in obstacle_data))
            oby = D_NO(*(o[1] for o in obstacle_data))
            obr = D_NO(*(o[2] for o in obstacle_data))
            obr_sq = D_NO(*(o[3] for o in obstacle_data))
            ex1 = (ctypes.c_double * 1)(target_pt.x)
            ey1 = (ctypes.c_double * 1)(target_pt.y)
            max_ef1 = (ctypes.c_double * 1)(refine_frames + 10.0)
            unwrapped_list = [
                base_angle + off
                for off in s2_offsets
                if not any(abs(((base_angle + off) % 360.0 - bang + 180.0) % 360.0 - 180.0) <= 1.2 for bang in blocked_for_speed)
            ]
            if unwrapped_list:
                ns2 = len(unwrapped_list)
                ang_arr = (ctypes.c_double * ns2)(*(u % 360.0 for u in unwrapped_list))
                res_arr = (_CEvalResult * ns2)()
                _FASTSIM.eval_hidden_batch(
                    ctypes.c_double(origin_x),
                    ctypes.c_double(origin_y),
                    ctypes.c_int(np),
                    px,
                    py,
                    pr_sq,
                    pm,
                    ctypes.c_int(no),
                    obx,
                    oby,
                    obr,
                    obr_sq,
                    ctypes.c_int(1),
                    ex1,
                    ey1,
                    max_ef1,
                    ctypes.c_int(ns2),
                    ang_arr,
                    ctypes.c_double(speed),
                    ctypes.c_double(s2_dt),
                    ctypes.c_int(refine_steps),
                    ctypes.c_int(min_slingshots),
                    ctypes.c_int(1),
                    res_arr,
                )
                for k, cand_u in enumerate(unwrapped_list):
                    rk = res_arr[k]
                    if rk.miss >= 1e29:
                        continue
                    samples_s2.append((cand_u, rk.signed_miss))
                    if best_med is None or rk.miss < best_med[0]:
                        best_med = (rk.miss, rk.confidence, rk.flight_frames, cand_u, rk.slingshots)
        else:
            for offset in s2_offsets:
                cand_unwrapped = base_angle + offset
                candidate = cand_unwrapped % 360.0
                if any(abs((candidate - bang + 180.0) % 360.0 - 180.0) <= 1.2 for bang in blocked_for_speed):
                    continue
                s_miss, a_miss, certainty, flight = _single_target_eval(
                    origin_x, origin_y, target_pt.x, target_pt.y, speed, candidate, s2_dt, refine_steps, gravity, obstacle_data, min_slingshots
                )
                if math.isinf(a_miss):
                    continue
                samples_s2.append((cand_unwrapped, s_miss))
                if best_med is None or a_miss < best_med[0]:
                    best_med = (a_miss, certainty, flight, cand_unwrapped, coarse_slingshots)

        if best_med is not None:
            stage2_winners.append((best_med[0], best_med[1], best_med[2], speed, index, best_med[4], samples_s2))

    if not stage2_winners:
        best_choice = ranked[0]
        return ShotPlan(best_choice[3] % 360.0, best_choice[2], True, context.enemies[best_choice[4]], best_choice[7])

    def _corridor_rank(item: tuple[float, float, float, float, int, int, list[tuple[float, float]]]) -> tuple[bool, float]:
        a_miss, cert, flight, spd, idx, _, _ = item
        t_pt = context.enemies[idx]
        eng = 8.0 if (engaged_target is not None and math.hypot(t_pt.x - engaged_target.x, t_pt.y - engaged_target.y) <= PLAYER_RADIUS) else 0.0
        spd_scale = 18.0 / max(10.0, spd)
        unc = 18.0 * (1.0 - cert) * spd_scale
        spd_pen = (40.0 - spd) * 0.08
        ff_weight = 0.015 if min_slingshots > 0 else 0.07
        is_hit = (a_miss <= PLAYER_RADIUS + 1.0) and (min_slingshots > 0 or cert >= 0.55 or spd >= 20.0)
        miss_pen = max(0.0, a_miss - PLAYER_RADIUS) + 0.35 * min(a_miss, PLAYER_RADIUS)
        return (not is_hit, miss_pen + unc + spd_pen + flight * ff_weight - eng)

    stage2_winners.sort(key=_corridor_rank)

    # Stage 3: High-precision dt=0.08 (or 0.5) refinement + secant root-finding on top Stage-2 finalists
    fine_dt = 0.08 if _FASTSIM is not None else 0.5
    best_overall: tuple[bool, float, float, float, int, int] | None = None
    for a_miss, best_cert, best_flight, speed, index, s2_slingshots, samples_s2 in stage2_winners[:3]:
        if best_overall is not None and not best_overall[0]:
            break
        blocked_for_speed = tuple(ang for spd, ang in crashed_angles if abs(spd - speed) < 0.1)
        target_pt = context.enemies[index]
        is_engaged = (
            engaged_target is not None
            and math.hypot(target_pt.x - engaged_target.x, target_pt.y - engaged_target.y) <= PLAYER_RADIUS
        )
        engagement_bonus = 12.0 if is_engaged else 0.0
        fine_steps = min(round(1300.0 / fine_dt) if min_slingshots > 0 else round(320.0 / fine_dt), max(80, round((best_flight + 18.0) / fine_dt)))

        samples_s2.sort(key=lambda pair: abs(pair[1]))
        center_ang = samples_s2[0][0]
        fine_samples: list[tuple[float, float, float, float]] = []

        if _FASTSIM is not None:
            fine_offsets = (0.0, -0.012, 0.012, -0.025, 0.025, -0.045, 0.045, -0.075, 0.075, -0.12, 0.12, -0.18, 0.18, -0.26, 0.26)
            unwrapped_f = [
                center_ang + off
                for off in fine_offsets
                if not any(abs(((center_ang + off) % 360.0 - bang + 180.0) % 360.0 - 180.0) <= 1.0 for bang in blocked_for_speed)
            ]
            if unwrapped_f:
                np, px, py, pr_sq, pm = _sync_hidden_grid_c(gravity)
                no = len(obstacle_data)
                D_NO = ctypes.c_double * max(1, no)
                obx = D_NO(*(o[0] for o in obstacle_data))
                oby = D_NO(*(o[1] for o in obstacle_data))
                obr = D_NO(*(o[2] for o in obstacle_data))
                obr_sq = D_NO(*(o[3] for o in obstacle_data))
                ex1 = (ctypes.c_double * 1)(target_pt.x)
                ey1 = (ctypes.c_double * 1)(target_pt.y)
                max_ef1 = (ctypes.c_double * 1)(fine_steps * fine_dt + 10.0)
                nf = len(unwrapped_f)
                ang_arr = (ctypes.c_double * nf)(*(u % 360.0 for u in unwrapped_f))
                res_arr = (_CEvalResult * nf)()
                _FASTSIM.eval_hidden_batch(
                    ctypes.c_double(origin_x),
                    ctypes.c_double(origin_y),
                    ctypes.c_int(np),
                    px,
                    py,
                    pr_sq,
                    pm,
                    ctypes.c_int(no),
                    obx,
                    oby,
                    obr,
                    obr_sq,
                    ctypes.c_int(1),
                    ex1,
                    ey1,
                    max_ef1,
                    ctypes.c_int(nf),
                    ang_arr,
                    ctypes.c_double(speed),
                    ctypes.c_double(fine_dt),
                    ctypes.c_int(fine_steps),
                    ctypes.c_int(min_slingshots),
                    ctypes.c_int(1),
                    res_arr,
                )
                for k, cand_u in enumerate(unwrapped_f):
                    rk = res_arr[k]
                    if rk.miss < 1e29:
                        fine_samples.append((cand_u, rk.signed_miss, rk.confidence, rk.flight_frames))
        else:
            for fine_off in (0.0, -0.12, 0.12, -0.25, 0.25):
                cand_unwrapped = center_ang + fine_off
                candidate = cand_unwrapped % 360.0
                if any(abs((candidate - bang + 180.0) % 360.0 - 180.0) <= 1.0 for bang in blocked_for_speed):
                    continue
                s_m, a_m, cert, flight = _single_target_eval(
                    origin_x, origin_y, target_pt.x, target_pt.y, speed, candidate, fine_dt, fine_steps, gravity, obstacle_data, min_slingshots
                )
                if not math.isinf(a_m):
                    fine_samples.append((cand_unwrapped, s_m, cert, flight))

        for _ in range(4):
            if not fine_samples:
                break
            fine_samples.sort(key=lambda item: abs(item[1]))
            if abs(fine_samples[0][1]) <= PLAYER_RADIUS * 0.35:
                break
            pos = [it for it in fine_samples if it[1] > 0.0]
            neg = [it for it in fine_samples if it[1] < 0.0]
            if pos and neg:
                p1 = min(pos, key=lambda it: it[1])
                p2 = max(neg, key=lambda it: it[1])
            elif len(fine_samples) >= 2:
                p1, p2 = fine_samples[0], fine_samples[1]
            else:
                break
            da = p2[0] - p1[0]
            dm = p2[1] - p1[1]
            if abs(da) < 1e-4 or abs(dm) < 1e-3:
                break
            step_ang = max(-0.6, min(0.6, -p1[1] * da / dm))
            next_ang = p1[0] + step_ang
            if any(abs(next_ang - it[0]) < 0.002 for it in fine_samples):
                break
            candidate = next_ang % 360.0
            if any(abs((candidate - bang + 180.0) % 360.0 - 180.0) <= 1.0 for bang in blocked_for_speed):
                break
            s_m, a_m, cert, flight = _single_target_eval(
                origin_x, origin_y, target_pt.x, target_pt.y, speed, candidate, fine_dt, fine_steps, gravity, obstacle_data, min_slingshots
            )
            if math.isinf(a_m):
                break
            fine_samples.append((next_ang, s_m, cert, flight))

        if fine_samples:
            fine_samples.sort(key=lambda item: abs(item[1]))
            best_ang_u, best_sm, best_cert, best_flight = fine_samples[0]
            best_miss = abs(best_sm)
            best_ang = best_ang_u % 360.0
        else:
            best_miss = a_miss
            best_ang = center_ang % 360.0

        spd_scale = 18.0 / max(10.0, speed)
        unc = 18.0 * (1.0 - best_cert) * spd_scale
        spd_pen = (40.0 - speed) * 0.08
        cost = (
            max(0.0, best_miss - PLAYER_RADIUS)
            + 0.35 * min(best_miss, PLAYER_RADIUS)
            + unc
            + spd_pen
            + best_flight * (0.015 if min_slingshots > 0 else 0.07)
            - engagement_bonus
        )
        cand_tuple = (best_miss > PLAYER_RADIUS, cost, speed, best_ang, index, s2_slingshots)
        if best_overall is None or cand_tuple < best_overall:
            best_overall = cand_tuple

    if best_overall is None:
        best_choice = ranked[0]
        return ShotPlan(best_choice[3] % 360.0, best_choice[2], True, context.enemies[best_choice[4]], best_choice[7])
    _, _, speed, angle, index, final_slingshots = best_overall
    return ShotPlan(angle % 360.0, speed, True, context.enemies[index], final_slingshots)


def _planet_acceleration(point: Point, planets: tuple[Planet, ...]) -> tuple[float, float]:
    ax = ay = 0.0
    px_pt, py_pt = point.x, point.y
    _sqrt = math.sqrt
    for planet in planets:
        dx, dy = planet.x - px_pt, planet.y - py_pt
        distance_sq = dx * dx + dy * dy
        distance = _sqrt(distance_sq)
        acceleration = planet.mass / (distance_sq * distance)
        ax += dx * acceleration
        ay += dy * acceleration
    return ax, ay


def _known_trajectory_score(
    trajectory: ShotTrajectory,
    angle: float,
    planets: tuple[Planet, ...],
) -> tuple[float, float, int]:
    """Evaluate a single trajectory against known planets with min_slingshots enforcement."""
    context = trajectory.context
    min_slingshots = context.min_slingshots
    ox, oy = context.origin.x, context.origin.y
    dt = trajectory.timestep
    max_frames = float(_planning_frames(trajectory))

    if _FASTSIM is not None:
        np = len(planets)
        D_NP = ctypes.c_double * max(1, np)
        px = D_NP(*(p.x for p in planets))
        py = D_NP(*(p.y for p in planets))
        pr = D_NP(*(p.radius for p in planets))
        pr_sq = D_NP(*(p.radius * p.radius for p in planets))
        pm = D_NP(*(p.mass for p in planets))
        ne = len(context.enemies)
        D_NE = ctypes.c_double * max(1, ne)
        ex = D_NE(*(e.x for e in context.enemies))
        ey = D_NE(*(e.y for e in context.enemies))
        ang_arr = (ctypes.c_double * 1)(angle % 360.0)
        res_arr = (_CEvalResult * 1)()
        _FASTSIM.eval_informed_batch(
            ctypes.c_double(ox),
            ctypes.c_double(oy),
            ctypes.c_int(np),
            px,
            py,
            pr,
            pr_sq,
            pm,
            ctypes.c_int(ne),
            ex,
            ey,
            ctypes.c_int(-1),
            ctypes.c_int(1),
            ang_arr,
            ctypes.c_double(trajectory.speed),
            ctypes.c_double(dt),
            ctypes.c_double(max_frames),
            ctypes.c_int(min_slingshots),
            ctypes.c_int(0),
            res_arr,
        )
        r0 = res_arr[0]
        return (math.inf if r0.miss >= 1e29 else r0.miss), r0.flight_frames, r0.target_index

    # Pure-Python fallback
    x, y = ox, oy
    rad = math.radians(angle)
    vx = trajectory.speed * math.cos(rad)
    vy = -trajectory.speed * math.sin(rad)
    best_sq = math.inf
    target_index = 0
    best_step = 1
    _sqrt = math.sqrt
    pt_data = tuple((p.x, p.y, p.radius * p.radius, (p.radius + SLINGSHOT_FLYBY_MARGIN) ** 2, p.mass) for p in planets)
    enemy_coords = tuple((e.x, e.y) for e in context.enemies)
    n_p = len(pt_data)
    swept = [0.0] * n_p
    bent = [0.0] * n_p
    approached = [False] * n_p
    completed = [False] * n_p
    slingshots = 0

    ax = ay = 0.0
    for px, py, _, _, pm in pt_data:
        dx, dy = px - x, py - y
        d_sq = dx * dx + dy * dy
        f = pm / (d_sq * _sqrt(d_sq))
        ax += dx * f
        ay += dy * f

    left_source = False
    dt_half = 0.5 * dt
    dt_sq_half = 0.5 * dt * dt
    max_steps = round(max_frames / dt)
    for step in range(max_steps):
        nx = x + vx * dt + ax * dt_sq_half
        ny = y + vy * dt + ay * dt_sq_half
        sdx = nx - x
        sdy = ny - y
        seg_sq = sdx * sdx + sdy * sdy
        v_sq = max(1e-6, vx * vx + vy * vy)

        nax = nay = 0.0
        for i, (px, py, pr_sq, fly_sq, pm) in enumerate(pt_data):
            dx = px - nx
            dy = py - ny
            d_sq = dx * dx + dy * dy
            if d_sq <= pr_sq:
                if best_sq <= PLAYER_RADIUS_SQ and slingshots >= min_slingshots:
                    return _sqrt(best_sq), best_step * dt, target_index
                return math.inf, (step + 1) * dt, target_index
            f = pm / (d_sq * _sqrt(d_sq))
            pax, pay = dx * f, dy * f
            nax += pax
            nay += pay
            if not completed[i] and d_sq <= fly_sq:
                rx, ry = -dx, -dy
                radial_dot = rx * sdx + ry * sdy
                if radial_dot < 0.0:
                    approached[i] = True
                if approached[i]:
                    swept[i] += (rx * sdy - ry * sdx) / d_sq
                    bent[i] += abs(vx * pay - vy * pax) * dt / v_sq
                    if (abs(swept[i]) >= SLINGSHOT_MIN_SWEEP and bent[i] >= SLINGSHOT_MIN_BEND and radial_dot > 0.0) or (
                        abs(swept[i]) >= SLINGSHOT_DEEP_SWEEP and bent[i] >= SLINGSHOT_DEEP_BEND
                    ):
                        completed[i] = True
                        slingshots += 1

        if slingshots < min_slingshots:
            for ex, ey in enemy_coords:
                if seg_sq == 0.0:
                    d_sq = (nx - ex) ** 2 + (ny - ey) ** 2
                else:
                    u = ((ex - x) * sdx + (ey - y) * sdy) / seg_sq
                    frac = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u)
                    d_sq = (x + frac * sdx - ex) ** 2 + (y + frac * sdy - ey) ** 2
                if d_sq <= EARLY_HIT_RADIUS_SQ:
                    return math.inf, (step + 1) * dt, target_index
        else:
            for idx, (ex, ey) in enumerate(enemy_coords):
                if dt >= 0.25 and seg_sq > 0.0:
                    u = ((ex - x) * sdx + (ey - y) * sdy) / seg_sq
                    frac = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u)
                    d_sq = (x + frac * sdx - ex) ** 2 + (y + frac * sdy - ey) ** 2
                else:
                    d_sq = (nx - ex) ** 2 + (ny - ey) ** 2
                if d_sq < best_sq:
                    best_sq = d_sq
                    target_index = idx
                    best_step = step + 1
            if best_sq <= PLAYER_RADIUS_SQ and best_step <= step:
                return _sqrt(best_sq), best_step * dt, target_index

        vx += (ax + nax) * dt_half
        vy += (ay + nay) * dt_half
        ax, ay = nax, nay
        x, y = nx, ny
        src_d2 = (x - ox) ** 2 + (y - oy) ** 2
        if left_source and src_d2 <= PLAYER_RADIUS_SQ:
            return math.inf, (step + 1) * dt, target_index
        left_source |= src_d2 > 25.0
        if x < -500.0 or x > 2385.0 or y < -500.0 or y > 1560.0:
            break
    return _sqrt(best_sq), best_step * dt, target_index


def choose_informed_shot(
    context: AimContext,
    planets: tuple[Planet, ...],
    energy: float,
    min_slingshots: int | None = None,
) -> ShotPlan | None:
    """Choose an exact-physics trajectory that slingshots around at least min_slingshots planets before hitting."""
    req_slingshots = context.min_slingshots if min_slingshots is None else min_slingshots
    if req_slingshots != context.min_slingshots:
        context = AimContext(context.origin, context.enemies, context.shot_number, req_slingshots)

    speeds = _available_speeds(energy)
    min_speed = 10.0
    if not speeds or max(speeds) < min_speed:
        return None

    if req_slingshots > 0:
        if req_slingshots >= 4:
            ordered_speeds = tuple(s for s in (10.0, 15.0, 20.0) if s in speeds)
        else:
            ordered_speeds = tuple(s for s in (20.0, 15.0, 10.0) if s in speeds)
        if not ordered_speeds:
            return None
    else:
        # High speeds arrive in 1-2s, preventing targets from dodging or dying before bullet arrives
        ordered_speeds = tuple(s for s in (30.0, 20.0, 40.0, 15.0, 10.0) if s in speeds) or speeds

    candidates = _candidate_angles(context, planets, req_slingshots)
    ox, oy = context.origin.x, context.origin.y

    if _FASTSIM is not None:
        np = len(planets)
        D_NP = ctypes.c_double * max(1, np)
        px = D_NP(*(p.x for p in planets))
        py = D_NP(*(p.y for p in planets))
        pr = D_NP(*(p.radius for p in planets))
        pr_sq = D_NP(*(p.radius * p.radius for p in planets))
        pm = D_NP(*(p.mass for p in planets))
        ne = len(context.enemies)
        D_NE = ctypes.c_double * max(1, ne)
        ex = D_NE(*(e.x for e in context.enemies))
        ey = D_NE(*(e.y for e in context.enemies))

        n_ang = len(candidates)
        ang_arr = (ctypes.c_double * n_ang)(*candidates)
        corridors: list[tuple[bool, float, float, float, int, int, float]] = []
        best_safe_slingshot: tuple[int, float, float, int] | None = None
        direct_hit_count = 0
        ff_weight = 0.05 if req_slingshots > 0 else 0.05

        for s_idx, speed in enumerate(ordered_speeds):
            max_f = min(500.0, float(_planning_frames(ShotTrajectory(context, speed)))) if req_slingshots >= 4 else float(_planning_frames(ShotTrajectory(context, speed)))
            res_arr = (_CEvalResult * n_ang)()
            stage1_dt = 0.50 if req_slingshots >= 4 else 1.0
            stage1_grid = 0 if req_slingshots >= 3 else 1
            _FASTSIM.eval_informed_batch(
                ctypes.c_double(ox),
                ctypes.c_double(oy),
                ctypes.c_int(np),
                px,
                py,
                pr,
                pr_sq,
                pm,
                ctypes.c_int(ne),
                ex,
                ey,
                ctypes.c_int(-1),
                ctypes.c_int(n_ang),
                ang_arr,
                ctypes.c_double(speed),
                ctypes.c_double(stage1_dt),
                ctypes.c_double(max_f),
                ctypes.c_int(req_slingshots),
                ctypes.c_int(stage1_grid),
                res_arr,
            )
            miss_cap = 160.0 if req_slingshots > 0 else 90.0
            for i in range(n_ang):
                r = res_arr[i]
                if r.max_slingshots >= 0:
                    cand_safe = (r.max_slingshots, speed, candidates[i], r.target_index)
                    if best_safe_slingshot is None or cand_safe > best_safe_slingshot:
                        best_safe_slingshot = cand_safe
                if r.miss < miss_cap:
                    if r.miss <= PLAYER_RADIUS:
                        direct_hit_count += 1
                    cost = max(0.0, r.miss - PLAYER_RADIUS) + (50.0 - speed) * 0.02 + r.flight_frames * ff_weight
                    corridors.append((r.miss > PLAYER_RADIUS, cost, speed, candidates[i], r.target_index, r.slingshots, r.flight_frames))
            if direct_hit_count >= 1:
                break

        if not corridors:
            if req_slingshots > 0 and max(speeds) < 30.0:
                return None
            if best_safe_slingshot is not None:
                s_cnt, safe_spd, s_ang, s_idx = best_safe_slingshot
                return ShotPlan(s_ang % 360.0, abs(safe_spd), False, context.enemies[s_idx], max(0, s_cnt))
            return None

        corridors.sort()
        max_finalists = 8 if req_slingshots > 0 else 4
        finalists: list[tuple[bool, float, float, float, int, int, float]] = []
        for c in corridors:
            if all(c[4] != f[4] for f in finalists):
                finalists.append(c)
            if len(finalists) >= max_finalists:
                break
        for c in corridors:
            if len(finalists) >= max_finalists:
                break
            if all(c[2] != f[2] or abs((c[3] - f[3] + 180.0) % 360.0 - 180.0) >= 2.0 for f in finalists):
                finalists.append(c)

        best_exact: tuple[bool, float, float, float, int, int] | None = None
        s2_dense_offs = (
            tuple(k * 0.02 for k in range(-20, 21))
            + tuple(k * 0.08 for k in range(-18, -5))
            + tuple(k * 0.08 for k in range(6, 19))
        )
        fine_offs = (
            tuple(k * 0.001 for k in range(-5, 6))
            + (-0.015, -0.010, -0.007, 0.007, 0.010, 0.015, -0.03, 0.03, -0.06, 0.06, -0.10, 0.10, -0.15, 0.15)
        )
        nf = len(fine_offs)

        for _, _, spd, base_ang, tidx, coarse_s, coarse_f in finalists:
            if best_exact is not None and not best_exact[0]:
                break
            # Stage 2: dense sweep at dt=0.25 with exact 24-planet gravity
            med_unwrapped = [base_ang + off for off in s2_dense_offs]
            nm = len(med_unwrapped)
            med_arr = (ctypes.c_double * nm)(*(u % 360.0 for u in med_unwrapped))
            m_res = (_CEvalResult * nm)()
            max_f_exact = min(1500.0, coarse_f + 45.0)
            _FASTSIM.eval_informed_batch(
                ctypes.c_double(ox),
                ctypes.c_double(oy),
                ctypes.c_int(np),
                px,
                py,
                pr,
                pr_sq,
                pm,
                ctypes.c_int(ne),
                ex,
                ey,
                ctypes.c_int(tidx),
                ctypes.c_int(nm),
                med_arr,
                ctypes.c_double(spd),
                ctypes.c_double(0.25),
                ctypes.c_double(max_f_exact),
                ctypes.c_int(req_slingshots),
                ctypes.c_int(0),
                m_res,
            )
            best_m: tuple[bool, float, float, float, float, int, int] | None = None
            for k in range(nm):
                if m_res[k].miss < 1e20:
                    cand_m = (
                        m_res[k].miss > PLAYER_RADIUS,
                        m_res[k].miss + m_res[k].flight_frames * ff_weight,
                        m_res[k].miss,
                        med_unwrapped[k],
                        m_res[k].flight_frames,
                        m_res[k].slingshots,
                        m_res[k].target_index,
                    )
                    if best_m is None or cand_m < best_m:
                        best_m = cand_m
            if best_m is None:
                continue

            center_ang = best_m[3]
            max_f_fine = min(1500.0, best_m[4] + 30.0)
            focus_tidx = best_m[6]
            # Stage 3: 13-point micro-bracket + secant root-finding at exact server substep dt=0.04!
            f_res = (_CEvalResult * nf)()
            _FASTSIM.eval_informed_batch(
                ctypes.c_double(ox),
                ctypes.c_double(oy),
                ctypes.c_int(np),
                px,
                py,
                pr,
                pr_sq,
                pm,
                ctypes.c_int(ne),
                ex,
                ey,
                ctypes.c_int(focus_tidx),
                ctypes.c_int(nf),
                (ctypes.c_double * nf)(*((center_ang + o) % 360.0 for o in fine_offs)),
                ctypes.c_double(spd),
                ctypes.c_double(0.04),
                ctypes.c_double(max_f_fine),
                ctypes.c_int(req_slingshots),
                ctypes.c_int(0),
                f_res,
            )
            samples: list[tuple[float, float, float, int, float]] = []
            for k, o in enumerate(fine_offs):
                if f_res[k].miss < 1e20:
                    samples.append((center_ang + o, f_res[k].signed_miss, f_res[k].miss, f_res[k].slingshots, f_res[k].flight_frames))

            for _ in range(5):
                if not samples:
                    break
                samples.sort(key=lambda s: s[2])
                if samples[0][2] <= 0.04:
                    break
                pos = [s for s in samples if s[1] > 0.0]
                neg = [s for s in samples if s[1] < 0.0]
                if pos and neg:
                    p1 = min(pos, key=lambda s: s[2])
                    p2 = min(neg, key=lambda s: s[2])
                elif len(samples) >= 2:
                    p1, p2 = samples[0], samples[1]
                else:
                    break
                da = p2[0] - p1[0]
                dm = p2[1] - p1[1]
                if abs(da) < 1e-6 or abs(dm) < 1e-5:
                    break
                nxt = max(center_ang - 0.8, min(center_ang + 0.8, p1[0] - p1[1] * da / dm))
                if any(abs(nxt - s[0]) < 1e-4 for s in samples):
                    break
                r1 = (_CEvalResult * 1)()
                a1 = (ctypes.c_double * 1)(nxt % 360.0)
                _FASTSIM.eval_informed_batch(
                    ctypes.c_double(ox),
                    ctypes.c_double(oy),
                    ctypes.c_int(np),
                    px,
                    py,
                    pr,
                    pr_sq,
                    pm,
                    ctypes.c_int(ne),
                    ex,
                    ey,
                    ctypes.c_int(focus_tidx),
                    ctypes.c_int(1),
                    a1,
                    ctypes.c_double(spd),
                    ctypes.c_double(0.04),
                    ctypes.c_double(max_f_fine),
                    ctypes.c_int(req_slingshots),
                    ctypes.c_int(0),
                    r1,
                )
                if r1[0].miss < 1e20:
                    samples.append((nxt, r1[0].signed_miss, r1[0].miss, r1[0].slingshots, r1[0].flight_frames))

            if samples:
                samples.sort(key=lambda s: s[2])
                win_ang, _, win_miss, win_s, win_f = samples[0]
                cost = max(0.0, win_miss - PLAYER_RADIUS) + 0.25 * min(win_miss, PLAYER_RADIUS) + (50.0 - spd) * 0.02 + win_f * ff_weight
                cand_e = (win_miss > PLAYER_RADIUS, cost, spd, win_ang % 360.0, focus_tidx, win_s, win_f)
                if best_exact is None or cand_e < best_exact:
                    best_exact = cand_e
                if win_miss <= 0.8 and win_f <= 300.0:
                    break

        if best_exact is not None:
            is_miss, _, spd, ang, tidx, s_cnt, f_f = best_exact
            if req_slingshots > 0 and is_miss:
                return None
            return ShotPlan(ang % 360.0, spd, False, context.enemies[tidx], s_cnt, f_f)
        if req_slingshots > 0:
            if corridors and not corridors[0][0]:
                top_c = corridors[0]
                return ShotPlan(top_c[3] % 360.0, top_c[2], False, context.enemies[top_c[4]], top_c[5], top_c[6])
            return None
        top_c = corridors[0]
        return ShotPlan(top_c[3] % 360.0, top_c[2], False, context.enemies[top_c[4]], top_c[5], top_c[6])

    # Pure-Python fallback
    choices = [
        (miss > PLAYER_RADIUS, max(0.0, miss - PLAYER_RADIUS) + speed * 0.1 + steps * 0.005, speed, angle, index)
        for speed in ordered_speeds
        for angle in candidates
        for miss, steps, index in (_known_trajectory_score(ShotTrajectory(context, speed), angle, planets),)
        if not math.isinf(miss)
    ]
    if not choices:
        return None
    ranked = sorted(choices)
    finalists_py: list[tuple[bool, float, float, float, int]] = []
    for choice in ranked:
        if all(choice[4] != other[4] for other in finalists_py):
            finalists_py.append(choice)
        if len(finalists_py) == 3:
            break
    for choice in ranked:
        if len(finalists_py) >= 3:
            break
        if all(choice[2] != other[2] or abs((choice[3] - other[3] + 180) % 360 - 180) >= 5 for other in finalists_py):
            finalists_py.append(choice)
    refined: list[tuple[float, float, float, int]] = []
    for offset in (0.0, -0.5, 0.5, -1.0, 1.0, -2.0, 2.0, -3.0, 3.0):
        for _, _, speed, angle, index in finalists_py:
            target_context = AimContext(context.origin, (context.enemies[index],), context.shot_number, req_slingshots)
            candidate = angle + offset
            miss, duration, _ = _known_trajectory_score(ShotTrajectory(target_context, speed, 0.04), candidate, planets)
            if miss <= PLAYER_RADIUS:
                return ShotPlan(candidate % 360.0, speed, False, context.enemies[index], req_slingshots)
            if not math.isinf(miss):
                refined.append((miss + speed * 0.1 + duration * 0.005, speed, candidate, index))
    if not refined:
        _, _, speed, angle, index = ranked[0]
        return ShotPlan(angle % 360.0, speed, False, context.enemies[index], req_slingshots)
    _, speed, angle, index = min(refined)
    return ShotPlan(angle % 360.0, speed, False, context.enemies[index], req_slingshots)
