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
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TypeVar

from gravity import GravityField, Point
from visible_refinement import (
    EvaluationInput,
    EvaluationResult,
    RefinementRequest,
    affordable_speed_tiers,
    constrained_horizon_frames,
    preserve_seed_angles,
    refine_wire_speed,
)

SHOT_SPEEDS: Final = (5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0)
_HiddenCandidate = TypeVar("_HiddenCandidate")
_ClearanceCandidate = TypeVar("_ClearanceCandidate")
BATTLEFIELD_W: Final = math.sqrt(2_000_000.0 * 16.0 / 9.0)
BATTLEFIELD_H: Final = math.sqrt(2_000_000.0 * 9.0 / 16.0)
ARENA_MARGIN: Final = 500.0
ENERGY_RESERVE: Final = 0.0
PLAYER_RADIUS: Final = 4.0
PLAYER_RADIUS_SQ: Final = 16.0
_SLINGSHOT_CORRIDOR_CACHE: OrderedDict[tuple[Point, tuple[Planet, ...], int, Point], list[tuple[float, float, float, int, float]]] = OrderedDict()
EARLY_HIT_RADIUS_SQ: Final = 23.04  # 4.8 ** 2 safety margin against premature enemy hits
LEARNED_MIN_PATHS: Final = 12
_WINDOW_BRACKET_OFFSETS: Final[tuple[float, ...]] = (
    -0.70, -0.48, -0.32, -0.20, -0.12, -0.07, -0.035, -0.015,
    0.015, 0.035, 0.07, 0.12, 0.20, 0.32, 0.48, 0.70,
)
LEARNED_MIN_CONFIDENCE: Final = 0.65


def _rank_hidden_hit_robustness(
    candidates: tuple[tuple[_HiddenCandidate, tuple[bool, float, float, float, int, int, float], float | None], ...],
) -> tuple[tuple[_HiddenCandidate, tuple[bool, float, float, float, int, int, float], float | None], ...]:
    if os.environ.get("NW_HIDDEN_HIT_ROBUST") == "1":
        return tuple(sorted(candidates, key=lambda candidate: (candidate[1], candidate[2] is None, candidate[2] or 0.0)))
    return tuple(sorted(candidates, key=lambda candidate: candidate[1]))


def _rank_hidden_clearance(
    candidates: tuple[tuple[_ClearanceCandidate, bool, float, float, float, float], ...],
) -> tuple[tuple[_ClearanceCandidate, bool, float, float, float, float], ...]:
    """Rank hidden candidates, optionally rewarding clearance for confident hits."""
    if os.environ.get("NW_HIDDEN_CLEARANCE_RANK") != "1":
        return tuple(sorted(candidates, key=lambda candidate: (not candidate[1], candidate[4])))
    return tuple(sorted(
        candidates,
        key=lambda candidate: (
            not candidate[1],
            _clearance_adjusted_cost(candidate[4], candidate[2], candidate[3], candidate[5]),
        ),
    ))


def _clearance_adjusted_cost(cost: float, miss: float, confidence: float, clearance: float) -> float:
    if (
        os.environ.get("NW_HIDDEN_CLEARANCE_RANK") == "1"
        and miss <= PLAYER_RADIUS
        and confidence >= 0.30
        and clearance < 1e29
    ):
        return cost - 0.01 * min(max(clearance, 0.0), 120.0)
    return cost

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
    enemy_weights: tuple[float, ...] = ()
    blocked_enemies: tuple[Point, ...] = ()


@dataclass(frozen=True, slots=True)
class ShotTrajectory:
    context: AimContext
    speed: float
    timestep: float = 1.0
    max_frames: float | None = None


@dataclass(frozen=True, slots=True)
class ShotPlan:
    angle: float
    speed: float
    learned_field: bool
    target: Point
    slingshots: int = 0
    flight_frames: float = 0.0
    exact_planets: tuple[Planet, ...] | None = None
    exact_collision_radii: tuple[float, ...] | None = None


# ── Optional C Batch Trajectory Accelerator (via standard library ctypes) ────

_C_SOURCE: Final = r"""
#include <math.h>
#include <string.h>
#include <fenv.h>
#if defined(__i386__) || defined(__x86_64__)
#include <cpuid.h>
#endif
#if defined(__SSE2__)
#include <emmintrin.h>
#endif
#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

typedef struct {
    double miss;
    double signed_miss;
    double confidence;
    double flight_frames;
    double min_planet_clearance;
    int target_index;
    int slingshots;
    int max_slingshots;
} EvalResult;

#define IDENTICAL_REUSE_X_MAX 2385
#define IDENTICAL_REUSE_Y_MAX 1560

typedef struct {
    double x, y;
    double vx, vy;
    double ax, ay;
    double t_frame;
    int near_planet;
    int left_source;
    double best_sq;
    double best_signed_sq;
    int best_signed_positive;
    int best_signed_valid;
    int best_target;
    double best_frame;
    int best_slingshots;
    int slingshots;
    int active;
    int finished;
} GridTrajectoryLane;

static unsigned long long g_grid_trajectory_eval_calls = 0;

void reset_grid_trajectory_eval_calls(void) { g_grid_trajectory_eval_calls = 0; }
unsigned long long get_grid_trajectory_eval_calls(void) { return g_grid_trajectory_eval_calls; }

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
static int g_inf_key_n = 0;
static double g_inf_key_px[64] = {0.0}, g_inf_key_py[64] = {0.0};
static double g_inf_key_pr[64] = {0.0}, g_inf_key_pm[64] = {0.0};
static unsigned long long g_informed_grid_rebuild_calls = 0;
static unsigned long long g_informed_grid_simd_builder_calls = 0;

void reset_informed_grid_rebuild_calls(void) { g_informed_grid_rebuild_calls = 0; }
unsigned long long get_informed_grid_rebuild_calls(void) { return g_informed_grid_rebuild_calls; }
void reset_informed_grid_simd_builder_calls(void) { g_informed_grid_simd_builder_calls = 0ULL; }
unsigned long long get_informed_grid_simd_builder_calls(void) { return g_informed_grid_simd_builder_calls; }

static inline double closest_segment_sq(double x, double y, double sdx, double sdy,
                                        double seg_sq, double tx, double ty,
                                        double* dx_out, double* dy_out) {
    double dx = x - tx, dy = y - ty;
    if (seg_sq > 0.0) {
        double u = ((tx - x) * sdx + (ty - y) * sdy) / seg_sq;
        double frac = u < 0.0 ? 0.0 : (u > 1.0 ? 1.0 : u);
        dx = x + frac * sdx - tx;
        dy = y + frac * sdy - ty;
    }
    if (dx_out) *dx_out = dx;
    if (dy_out) *dy_out = dy;
    return dx * dx + dy * dy;
}

static inline void planet_accel(double x, double y, int n_pad,
                                const double* px, const double* py,
                                const double* pm, double min_d2,
                                double* ax, double* ay,
                                double* out_dx, double* out_dy,
                                double* out_d2, double* out_inv_d) {
    *ax = 0.0;
    *ay = 0.0;
    int i = 0;
#if defined(__SSE2__)
    const __m128d x_v = _mm_set1_pd(x);
    const __m128d floor_v = _mm_set1_pd(1e-6);
    for (; i + 1 < n_pad; i += 2) {
        __m128d dx_v = _mm_sub_pd(_mm_loadu_pd(px + i), x_v);
        __m128d dy_v = _mm_sub_pd(_mm_loadu_pd(py + i), _mm_set1_pd(y));
        __m128d d2_v = _mm_add_pd(_mm_mul_pd(dx_v, dx_v), _mm_mul_pd(dy_v, dy_v));
        __m128d raw_d2_v = d2_v;
        if (min_d2 > 0.0) {
            __m128d clamp_v = _mm_cmplt_pd(d2_v, _mm_set1_pd(min_d2));
            d2_v = _mm_or_pd(_mm_and_pd(clamp_v, _mm_set1_pd(min_d2)), _mm_andnot_pd(clamp_v, d2_v));
        }
        d2_v = _mm_max_pd(d2_v, floor_v);
        __m128d inv_v = _mm_div_pd(_mm_set1_pd(1.0), _mm_sqrt_pd(d2_v));
        __m128d f_v = _mm_mul_pd(_mm_loadu_pd(pm + i), inv_v);
        f_v = _mm_mul_pd(f_v, inv_v);
        f_v = _mm_mul_pd(f_v, inv_v);
        double dx_lane[2], dy_lane[2], d2_lane[2], inv_lane[2], f_lane[2];
        _mm_storeu_pd(dx_lane, dx_v);
        _mm_storeu_pd(dy_lane, dy_v);
        _mm_storeu_pd(d2_lane, raw_d2_v);
        _mm_storeu_pd(inv_lane, inv_v);
        _mm_storeu_pd(f_lane, f_v);
        for (int lane = 0; lane < 2; ++lane) {
            int j = i + lane;
            if (out_dx) out_dx[j] = dx_lane[lane];
            if (out_dy) out_dy[j] = dy_lane[lane];
            if (out_d2) out_d2[j] = d2_lane[lane];
            if (out_inv_d) out_inv_d[j] = inv_lane[lane];
            *ax += dx_lane[lane] * f_lane[lane];
            *ay += dy_lane[lane] * f_lane[lane];
        }
    }
#endif
    for (; i < n_pad; ++i) {
        double dx = px[i] - x, dy = py[i] - y;
        double d2 = dx*dx + dy*dy;
        if (d2 < min_d2) d2 = min_d2;
        double floor_d2 = d2 > 1e-6 ? d2 : 1e-6;
        double inv_d = 1.0 / sqrt(floor_d2);
        double f = pm[i] * inv_d * inv_d * inv_d;
        if (out_dx) out_dx[i] = dx;
        if (out_dy) out_dy[i] = dy;
        if (out_d2) out_d2[i] = d2;
        if (out_inv_d) out_inv_d[i] = inv_d;
        *ax += dx * f;
        *ay += dy * f;
    }
}

static inline void planet_accel_radii(double x, double y, int n_pad,
                                      const double* px, const double* py,
                                      const double* pr_sq, const double* pm,
                                      double* ax, double* ay) {
    *ax = 0.0;
    *ay = 0.0;
    for (int i = 0; i < n_pad; ++i) {
        double dx = px[i] - x, dy = py[i] - y;
        double d2 = dx*dx + dy*dy;
        if (d2 < pr_sq[i]) d2 = pr_sq[i];
        double inv_d = 1.0 / sqrt(fmax(d2, 1e-6));
        double f = pm[i] * inv_d * inv_d * inv_d;
        *ax += dx * f;
        *ay += dy * f;
    }
}

static inline void grid_lane_init(
    GridTrajectoryLane* lane, double ox, double oy, double angle, double speed,
    int n_planets, int n_pad, const double* px, const double* py,
    const double* pm, const double* close_sq, double max_frames
) {
    double rad = angle * (3.14159265358979323846 / 180.0);
    lane->x = ox;
    lane->y = oy;
    lane->vx = speed * cos(rad);
    lane->vy = -speed * sin(rad);
    lane->ax = 0.0;
    lane->ay = 0.0;
    lane->t_frame = 0.0;
    lane->near_planet = 0;
    lane->left_source = 0;
    lane->best_sq = 1e30;
    lane->best_signed_sq = 0.0;
    lane->best_signed_positive = 1;
    lane->best_signed_valid = 0;
    lane->best_target = 0;
    lane->best_frame = 1.0;
    lane->best_slingshots = 0;
    lane->slingshots = 0;
    lane->active = max_frames > 0.0;
    lane->finished = 0;
    planet_accel(ox, oy, n_pad, px, py, pm, 0.0,
                 &lane->ax, &lane->ay, NULL, NULL, NULL, NULL);
    for (int i = 0; i < n_planets; ++i) {
        double dx = px[i] - ox, dy = py[i] - oy;
        if (dx * dx + dy * dy <= close_sq[i]) lane->near_planet = 1;
    }
}

static inline int informed_update_slingshots(double rx, double ry, double sdx, double sdy,
                                     double d2, double dx, double dy, double mass,
                                     double inv_d, double vx, double vy, double dt, double v_sq,
                                     double* swept, double* bent, int* approached);

static inline void grid_lane_finish_step(
    GridTrajectoryLane* lane, double ox, double oy, double nx, double ny,
    double sampled_ax, double sampled_ay, int sampled_eligible, double dt,
    double arena_xmin, double arena_xmax, double arena_ymin, double arena_ymax,
    int n_planets, int n_pad, const double* px, const double* py,
    const double* pr_sq, const double* pm, const double* close_sq,
    const double* fly_sq, int n_enemies, const double* ex, const double* ey,
    int min_slingshots, double* swept, double* bent, int* approached,
    unsigned long long* completed_mask, double max_frames
) {
    if (!lane->active || lane->finished) return;

    const double old_x = lane->x, old_y = lane->y;
    const double sdx = nx - old_x, sdy = ny - old_y;
    const double seg_sq = sdx * sdx + sdy * sdy;
    double v_sq = lane->vx * lane->vx + lane->vy * lane->vy;
    if (v_sq < 1e-6) v_sq = 1e-6;
    const double old_ax = lane->ax, old_ay = lane->ay;
    double nax = sampled_ax, nay = sampled_ay;
    int crashed = 0;
    lane->t_frame += dt;

    if (sampled_eligible) {
        lane->near_planet = 0;
    } else {
        double step_dx[64], step_dy[64], step_d2[64], step_inv_d[64];
        lane->near_planet = 0;
        planet_accel(nx, ny, n_pad, px, py, pm, 0.0, &nax, &nay,
                     min_slingshots > 0 ? step_dx : NULL,
                     min_slingshots > 0 ? step_dy : NULL,
                     step_d2, min_slingshots > 0 ? step_inv_d : NULL);
        for (int i = 0; i < n_planets; ++i) {
            const double d2 = step_d2[i];
            if (d2 <= close_sq[i]) {
                lane->near_planet = 1;
                if (d2 <= pr_sq[i]) crashed = 1;
                if (dt >= 0.2 && seg_sq > 0.0 &&
                    closest_segment_sq(old_x, old_y, sdx, sdy, seg_sq,
                                       px[i], py[i], NULL, NULL) <= pr_sq[i])
                    crashed = 1;
            }
            if (min_slingshots > 0 && !(*completed_mask & (1ULL << i)) &&
                d2 <= fly_sq[i] && informed_update_slingshots(
                    -step_dx[i], -step_dy[i], sdx, sdy, d2, step_dx[i], step_dy[i],
                    pm[i], step_inv_d[i], lane->vx, lane->vy, dt, v_sq,
                    &swept[i], &bent[i], &approached[i])) {
                *completed_mask |= 1ULL << i;
                ++lane->slingshots;
            }
        }
    }

    if (nx < arena_xmin || nx > arena_xmax || ny < arena_ymin || ny > arena_ymax) {
        lane->active = 0;
        lane->finished = 1;
        return;
    }
    const double nvx = lane->vx + (old_ax + nax) * (0.5 * dt);
    const double nvy = lane->vy + (old_ay + nay) * (0.5 * dt);
    if (crashed) {
        const double passed_dot = (nx - ex[lane->best_target]) * lane->vx +
                                  (ny - ey[lane->best_target]) * lane->vy;
        if (!(lane->best_sq <= 16.0 && lane->best_slingshots >= min_slingshots) &&
            !((lane->best_sq <= 225.0 && passed_dot > 0.0) &&
              lane->best_slingshots >= min_slingshots)) lane->best_sq = 1e30;
        lane->active = 0;
        lane->finished = 1;
        return;
    }

    const double src_dx = nx - ox, src_dy = ny - oy;
    const double src_d2 = src_dx * src_dx + src_dy * src_dy;
    if (lane->left_source && src_d2 <= 16.0) {
        if (lane->best_sq > 16.0 || lane->best_slingshots < min_slingshots)
            lane->best_sq = 1e30;
        lane->active = 0;
        lane->finished = 1;
        return;
    }
    if (src_d2 > 25.0) lane->left_source = 1;

    if (lane->slingshots < min_slingshots) {
        for (int e = 0; e < n_enemies; ++e) {
            const double edx = nx - ex[e], edy = ny - ey[e];
            if (edx * edx + edy * edy > 3600.0) continue;
            if (closest_segment_sq(old_x, old_y, sdx, sdy, seg_sq,
                                   ex[e], ey[e], NULL, NULL) <= 23.04) {
                lane->best_sq = 1e30;
                lane->slingshots = -1;
                lane->active = 0;
                lane->finished = 1;
                return;
            }
        }
    } else {
        for (int e = 0; e < n_enemies; ++e) {
            double dx = nx - ex[e], dy = ny - ey[e];
            const double endpoint_d2 = dx * dx + dy * dy;
            if (endpoint_d2 > lane->best_sq + 3600.0) continue;
            double d2 = endpoint_d2;
            if (dt >= 0.2 && seg_sq > 0.0 && endpoint_d2 < 3600.0)
                d2 = closest_segment_sq(old_x, old_y, sdx, sdy, seg_sq,
                                        ex[e], ey[e], &dx, &dy);
            if (d2 < lane->best_sq) {
                lane->best_sq = d2;
                lane->best_target = e;
                lane->best_frame = lane->t_frame;
                lane->best_slingshots = lane->slingshots;
                lane->best_signed_sq = d2;
                lane->best_signed_positive = (sdx * dy - sdy * dx) >= 0.0;
                lane->best_signed_valid = 1;
            }
        }
        if (lane->best_sq <= 16.0 && lane->best_frame < lane->t_frame) {
            lane->active = 0;
            lane->finished = 1;
            return;
        }
    }

    lane->x = nx; lane->y = ny;
    lane->vx = nvx; lane->vy = nvy;
    lane->ax = nax; lane->ay = nay;
    if (lane->t_frame >= max_frames) {
        lane->active = 0;
        lane->finished = 1;
    }
}

int gravity_pair_uses_sse2(void) {
#if defined(__SSE2__)
    unsigned int eax, ebx, ecx, edx;
    return __get_cpuid(1, &eax, &ebx, &ecx, &edx) && (edx & bit_SSE2) != 0;
#else
    return 0;
#endif
}

static void gravity_pair_accel_impl(double x0, double y0, double x1, double y1,
                                    int n_planets, const double* px, const double* py,
                                    const double* pr_sq, const double* pm,
                                    double min_d2, int clamp_radius,
                                    double* out_ax, double* out_ay) {
    double ax0 = 0.0, ay0 = 0.0, ax1 = 0.0, ay1 = 0.0;
#if defined(__SSE2__)
    const __m128d x = _mm_set_pd(x1, x0), y = _mm_set_pd(y1, y0);
    __m128d ax = _mm_setzero_pd(), ay = _mm_setzero_pd();
    const __m128d floor_v = _mm_set1_pd(1e-6);
    for (int i = 0; i < n_planets; ++i) {
        const __m128d dx = _mm_sub_pd(_mm_set1_pd(px[i]), x);
        const __m128d dy = _mm_sub_pd(_mm_set1_pd(py[i]), y);
        __m128d d2 = _mm_add_pd(_mm_mul_pd(dx, dx), _mm_mul_pd(dy, dy));
        if (clamp_radius) {
            const __m128d radius = _mm_set1_pd(pr_sq[i]);
            const __m128d use_radius = _mm_cmplt_pd(d2, radius);
            d2 = _mm_or_pd(_mm_and_pd(use_radius, radius), _mm_andnot_pd(use_radius, d2));
        }
        if (min_d2 > 0.0) {
            const __m128d use_min = _mm_cmplt_pd(d2, _mm_set1_pd(min_d2));
            const __m128d min_v = _mm_set1_pd(min_d2);
            d2 = _mm_or_pd(_mm_and_pd(use_min, min_v), _mm_andnot_pd(use_min, d2));
        }
        d2 = _mm_max_pd(d2, floor_v);
        const __m128d inv_d = _mm_div_pd(_mm_set1_pd(1.0), _mm_sqrt_pd(d2));
        __m128d factor = _mm_mul_pd(_mm_set1_pd(pm[i]), inv_d);
        factor = _mm_mul_pd(factor, inv_d);
        factor = _mm_mul_pd(factor, inv_d);
        ax = _mm_add_pd(ax, _mm_mul_pd(dx, factor));
        ay = _mm_add_pd(ay, _mm_mul_pd(dy, factor));
    }
    double ax_lane[2], ay_lane[2];
    _mm_storeu_pd(ax_lane, ax); _mm_storeu_pd(ay_lane, ay);
    ax0 = ax_lane[0]; ax1 = ax_lane[1]; ay0 = ay_lane[0]; ay1 = ay_lane[1];
#else
    for (int i = 0; i < n_planets; ++i) {
        double dx0 = px[i] - x0, dy0 = py[i] - y0;
        double dx1 = px[i] - x1, dy1 = py[i] - y1;
        double d20 = dx0 * dx0 + dy0 * dy0, d21 = dx1 * dx1 + dy1 * dy1;
        if (clamp_radius && d20 < pr_sq[i]) d20 = pr_sq[i];
        if (clamp_radius && d21 < pr_sq[i]) d21 = pr_sq[i];
        if (d20 < min_d2) d20 = min_d2;
        if (d21 < min_d2) d21 = min_d2;
        double floor_d20 = d20 > 1e-6 ? d20 : 1e-6;
        double floor_d21 = d21 > 1e-6 ? d21 : 1e-6;
        double inv_d0 = 1.0 / sqrt(floor_d20);
        double inv_d1 = 1.0 / sqrt(floor_d21);
        double f0 = pm[i] * inv_d0;
        f0 *= inv_d0;
        f0 *= inv_d0;
        double f1 = pm[i] * inv_d1;
        f1 *= inv_d1;
        f1 *= inv_d1;
        ax0 += dx0 * f0; ay0 += dy0 * f0;
        ax1 += dx1 * f1; ay1 += dy1 * f1;
    }
#endif
    out_ax[0] = ax0; out_ax[1] = ax1;
    out_ay[0] = ay0; out_ay[1] = ay1;
}

void gravity_pair_accel(double x0, double y0, double x1, double y1,
                        int n_planets, const double* px, const double* py,
                        const double* pr_sq, const double* pm,
                        double min_d2, double* out_ax, double* out_ay) {
    gravity_pair_accel_impl(x0, y0, x1, y1, n_planets, px, py, pr_sq, pm,
                            min_d2, 1, out_ax, out_ay);
}

void eval_informed_scalar(
    double ox, double oy, int n_planets,
    const double* px, const double* py, const double* pr, const double* pr_sq,
    const double* pm, int n_enemies, const double* ex, const double* ey,
    int focus_target, int n_angles, const double* angles,
    double speed, double base_dt, double max_frames,
    int min_slingshots, int use_grid, EvalResult* results);

#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512dq,avx512vl,no-fma")))
int gravity_octet_uses_avx512(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vl");
}

static unsigned long long g_octet_eval_calls = 0;
void reset_octet_eval_calls(void) { g_octet_eval_calls = 0; }
unsigned long long get_octet_eval_calls(void) { return g_octet_eval_calls; }
static unsigned long long g_octet_dt004_calls = 0;
void reset_octet_dt004_calls(void) { g_octet_dt004_calls = 0; }
unsigned long long get_octet_dt004_calls(void) { return g_octet_dt004_calls; }
static unsigned long long g_octet_refill_calls = 0;
void reset_octet_refill_calls(void) { g_octet_refill_calls = 0; }
unsigned long long get_octet_refill_calls(void) { return g_octet_refill_calls; }
static unsigned long long g_identical_angle_reuse_calls = 0;
void reset_identical_angle_reuse_calls(void) { g_identical_angle_reuse_calls = 0; }
unsigned long long get_identical_angle_reuse_calls(void) { return g_identical_angle_reuse_calls; }

__attribute__((target("avx512f,avx512dq,avx512vl,no-fma")))
static void gravity_octet(__m512d x, __m512d y, int n_planets,
                          const double* px, const double* py, const double* pr_sq,
                          const double* pm, const double* close_sq, int* collisions,
                          __mmask8 active_mask,
                           __m512d* out_ax, __m512d* out_ay) {
    const __m512d zero = _mm512_setzero_pd();
    x = _mm512_mask_mov_pd(zero, active_mask, x);
    y = _mm512_mask_mov_pd(zero, active_mask, y);
    __m512d ax = _mm512_setzero_pd(), ay = _mm512_setzero_pd();
    __mmask8 collision_mask = 0;
    const __m512d floor_v = _mm512_set1_pd(1e-6);
    for (int i = 0; i + 1 < n_planets; i += 2) {
        const int j0 = i;
        const __m512d dx0 = _mm512_sub_pd(_mm512_set1_pd(px[j0]), x);
        const __m512d dy0 = _mm512_sub_pd(_mm512_set1_pd(py[j0]), y);
        const __m512d raw0 = _mm512_add_pd(_mm512_mul_pd(dx0, dx0), _mm512_mul_pd(dy0, dy0));
        if (collisions) {
            const __mmask8 close = active_mask & _mm512_cmp_pd_mask(raw0, _mm512_set1_pd(close_sq[j0]), _CMP_LE_OQ);
            const __mmask8 inside = active_mask & _mm512_cmp_pd_mask(raw0, _mm512_set1_pd(pr_sq[j0]), _CMP_LE_OQ);
            collision_mask |= close & inside;
        }
        const __m512d d2_0 = _mm512_max_pd(raw0, floor_v);
        const __m512d inv0 = _mm512_div_pd(_mm512_set1_pd(1.0), _mm512_sqrt_pd(d2_0));
        __m512d factor0 = _mm512_mul_pd(_mm512_set1_pd(pm[j0]), inv0);
        factor0 = _mm512_mul_pd(factor0, inv0);
        factor0 = _mm512_mul_pd(factor0, inv0);
        ax = _mm512_add_pd(ax, _mm512_mul_pd(dx0, factor0));
        ay = _mm512_add_pd(ay, _mm512_mul_pd(dy0, factor0));

        const int j1 = i + 1;
        const __m512d dx1 = _mm512_sub_pd(_mm512_set1_pd(px[j1]), x);
        const __m512d dy1 = _mm512_sub_pd(_mm512_set1_pd(py[j1]), y);
        const __m512d raw1 = _mm512_add_pd(_mm512_mul_pd(dx1, dx1), _mm512_mul_pd(dy1, dy1));
        if (collisions) {
            const __mmask8 close = active_mask & _mm512_cmp_pd_mask(raw1, _mm512_set1_pd(close_sq[j1]), _CMP_LE_OQ);
            const __mmask8 inside = active_mask & _mm512_cmp_pd_mask(raw1, _mm512_set1_pd(pr_sq[j1]), _CMP_LE_OQ);
            collision_mask |= close & inside;
        }
        const __m512d d2_1 = _mm512_max_pd(raw1, floor_v);
        const __m512d inv1 = _mm512_div_pd(_mm512_set1_pd(1.0), _mm512_sqrt_pd(d2_1));
        __m512d factor1 = _mm512_mul_pd(_mm512_set1_pd(pm[j1]), inv1);
        factor1 = _mm512_mul_pd(factor1, inv1);
        factor1 = _mm512_mul_pd(factor1, inv1);
        ax = _mm512_add_pd(ax, _mm512_mul_pd(dx1, factor1));
        ay = _mm512_add_pd(ay, _mm512_mul_pd(dy1, factor1));
    }
    for (int j = n_planets - (n_planets % 2); j < n_planets; ++j) {
        const __m512d dx = _mm512_sub_pd(_mm512_set1_pd(px[j]), x);
        const __m512d dy = _mm512_sub_pd(_mm512_set1_pd(py[j]), y);
        const __m512d raw_d2 = _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy));
        if (collisions) {
            const __mmask8 close = active_mask & _mm512_cmp_pd_mask(raw_d2, _mm512_set1_pd(close_sq[j]), _CMP_LE_OQ);
            const __mmask8 inside = active_mask & _mm512_cmp_pd_mask(raw_d2, _mm512_set1_pd(pr_sq[j]), _CMP_LE_OQ);
            collision_mask |= close & inside;
        }
        const __m512d d2 = _mm512_max_pd(raw_d2, floor_v);
        const __m512d inv_d = _mm512_div_pd(_mm512_set1_pd(1.0), _mm512_sqrt_pd(d2));
        __m512d factor = _mm512_mul_pd(_mm512_set1_pd(pm[j]), inv_d);
        factor = _mm512_mul_pd(factor, inv_d);
        factor = _mm512_mul_pd(factor, inv_d);
        ax = _mm512_add_pd(ax, _mm512_mul_pd(dx, factor));
        ay = _mm512_add_pd(ay, _mm512_mul_pd(dy, factor));
    }
    if (collisions) *collisions = (int)collision_mask;
    *out_ax = _mm512_mask_mov_pd(zero, active_mask, ax);
    *out_ay = _mm512_mask_mov_pd(zero, active_mask, ay);
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((target("avx512f,avx512dq,avx512vl,no-fma"), optimize("fp-contract=off")))
#else
__attribute__((target("avx512f,avx512dq,avx512vl,no-fma")))
#endif
static void eval_informed_octet_core(double ox, double oy, int n_planets,
        const double* px, const double* py, const double* pr, const double* pr_sq,
    const double* pm, int n_enemies, const double* ex, const double* ey,
    const double* angles, double speed, const double* speeds_arr, double dt,
    double horizon, const double* horizons_arr, int n_angles,
    EvalResult* results) {
    ++g_octet_eval_calls;
    if (n_planets > 64) n_planets = 64;
    double xmin = -500.0, xmax = sqrt(2000000.0 * 16.0 / 9.0) + 500.0;
    double ymin = -500.0, ymax = sqrt(2000000.0 * 9.0 / 16.0) + 500.0;
    double close_sq[64];
    for (int i = 0; i < n_planets; ++i) {
        xmin = fmin(xmin, px[i] - 500.0); xmax = fmax(xmax, px[i] + 500.0);
        ymin = fmin(ymin, py[i] - 500.0); ymax = fmax(ymax, py[i] + 500.0);
        const double cr = pr[i] + 28.0; close_sq[i] = cr * cr;
    }
    for (int i = 0; i < n_enemies; ++i) {
        xmin = fmin(xmin, ex[i] - 500.0); xmax = fmax(xmax, ex[i] + 500.0);
        ymin = fmin(ymin, ey[i] - 500.0); ymax = fmax(ymax, ey[i] + 500.0);
    }
    double x0[8], y0[8], vx0[8], vy0[8], hor0[8];
    int original_index[8];
    int next_angle = 0;
    const double rad_scale = 3.14159265358979323846 / 180.0;
    const int real_lanes = n_angles < 8 ? n_angles : 8;
    for (int lane = 0; lane < 8; ++lane) {
        x0[lane] = ox; y0[lane] = oy;
        if (lane < real_lanes) {
            original_index[lane] = lane;
            const double sp = speeds_arr ? speeds_arr[lane] : speed;
            vx0[lane] = sp * cos(angles[lane] * rad_scale);
            vy0[lane] = -sp * sin(angles[lane] * rad_scale);
            hor0[lane] = horizons_arr ? horizons_arr[lane] : horizon;
        } else {
            original_index[lane] = -1;
            vx0[lane] = 0.0; vy0[lane] = 0.0;
            hor0[lane] = horizon;
        }
    }
    next_angle = real_lanes;
    __m512d x = _mm512_loadu_pd(x0), y = _mm512_loadu_pd(y0);
    __m512d vx = _mm512_loadu_pd(vx0), vy = _mm512_loadu_pd(vy0);
    __m512d horizon_v = _mm512_loadu_pd(hor0);
    __m512d ax, ay;
    gravity_octet(_mm512_set1_pd(ox), _mm512_set1_pd(oy), n_planets,
                  px, py, pr_sq, pm, NULL, NULL, 1, &ax, &ay);
    ax = _mm512_set1_pd(_mm_cvtsd_f64(_mm512_castpd512_pd128(ax)));
    ay = _mm512_set1_pd(_mm_cvtsd_f64(_mm512_castpd512_pd128(ay)));
    double initial_ax[8], initial_ay[8];
    _mm512_storeu_pd(initial_ax, ax); _mm512_storeu_pd(initial_ay, ay);
    double best[8] = {1e30,1e30,1e30,1e30,1e30,1e30,1e30,1e30};
    double signed_best[8] = {0}, best_frame[8] = {1,1,1,1,1,1,1,1};
    int target[8] = {0}, sign[8] = {1,1,1,1,1,1,1,1}, valid[8] = {0};
    int active = (1 << real_lanes) - 1, left_source = 0;
    __mmask8 active_mask = (__mmask8)active;
    const __m512d dtv = _mm512_set1_pd(dt), halfdt = _mm512_set1_pd(0.5 * dt * dt);
    const __m512d half = _mm512_set1_pd(0.5 * dt);
    __m512d best_v = _mm512_loadu_pd(best);
    __m512d best_frame_v = _mm512_loadu_pd(best_frame);
    __m512d time_v = _mm512_setzero_pd();
    while (active) {
        __m512d nxv = _mm512_add_pd(_mm512_add_pd(x, _mm512_mul_pd(vx, dtv)), _mm512_mul_pd(ax, halfdt));
        __m512d nyv = _mm512_add_pd(_mm512_add_pd(y, _mm512_mul_pd(vy, dtv)), _mm512_mul_pd(ay, halfdt));
        double nx[8], ny[8], oldx[8], oldy[8];
        _mm512_storeu_pd(nx, nxv); _mm512_storeu_pd(ny, nyv);
        _mm512_storeu_pd(oldx, x); _mm512_storeu_pd(oldy, y);
        int collision = 0;
        __m512d nax, nay;
        gravity_octet(nxv, nyv, n_planets, px, py, pr_sq, pm, close_sq, &collision,
                      (__mmask8)active, &nax, &nay);
        __m512d nvx = _mm512_add_pd(vx, _mm512_mul_pd(_mm512_add_pd(ax, nax), half));
        __m512d nvy = _mm512_add_pd(vy, _mm512_mul_pd(_mm512_add_pd(ay, nay), half));
        active_mask = (__mmask8)active;
        const __m512d xmin_v = _mm512_set1_pd(xmin), xmax_v = _mm512_set1_pd(xmax);
        const __m512d ymin_v = _mm512_set1_pd(ymin), ymax_v = _mm512_set1_pd(ymax);
        const __mmask8 outside = _mm512_cmp_pd_mask(nxv, xmin_v, _CMP_LT_OQ) |
            _mm512_cmp_pd_mask(nxv, xmax_v, _CMP_GT_OQ) |
            _mm512_cmp_pd_mask(nyv, ymin_v, _CMP_LT_OQ) |
            _mm512_cmp_pd_mask(nyv, ymax_v, _CMP_GT_OQ);
        __mmask8 out_lanes = active_mask & outside;
        __mmask8 collided = dt < 0.2 ? (__mmask8)collision & active_mask & ~out_lanes : 0;
        double vx_lanes[8], vy_lanes[8];
        _mm512_storeu_pd(vx_lanes, vx); _mm512_storeu_pd(vy_lanes, vy);
        if (dt >= 0.2) {
            const __m512d sdx_v = _mm512_sub_pd(nxv, _mm512_loadu_pd(oldx));
            const __m512d sdy_v = _mm512_sub_pd(nyv, _mm512_loadu_pd(oldy));
            const __m512d seg_sq_v = _mm512_add_pd(_mm512_mul_pd(sdx_v, sdx_v), _mm512_mul_pd(sdy_v, sdy_v));
            for (int planet = 0; planet < n_planets; ++planet) {
                const __m512d dx_v = _mm512_sub_pd(_mm512_set1_pd(px[planet]), nxv);
                const __m512d dy_v = _mm512_sub_pd(_mm512_set1_pd(py[planet]), nyv);
                const __m512d endpoint_d2 = _mm512_add_pd(_mm512_mul_pd(dx_v, dx_v), _mm512_mul_pd(dy_v, dy_v));
                const __mmask8 close = active_mask & ~out_lanes & _mm512_cmp_pd_mask(endpoint_d2, _mm512_set1_pd(close_sq[planet]), _CMP_LE_OQ);
                if (!close) continue;
                const __mmask8 endpoint_hit = close & _mm512_cmp_pd_mask(endpoint_d2, _mm512_set1_pd(pr_sq[planet]), _CMP_LE_OQ);
                const __mmask8 segment_possible = close & _mm512_cmp_pd_mask(seg_sq_v, _mm512_setzero_pd(), _CMP_GT_OQ);
                const __m512d numerator = _mm512_add_pd(
                    _mm512_mul_pd(_mm512_sub_pd(_mm512_set1_pd(px[planet]), _mm512_loadu_pd(oldx)), sdx_v),
                    _mm512_mul_pd(_mm512_sub_pd(_mm512_set1_pd(py[planet]), _mm512_loadu_pd(oldy)), sdy_v));
                const __m512d safe_seg_sq = _mm512_mask_mov_pd(_mm512_set1_pd(1.0), segment_possible, seg_sq_v);
                const __m512d u = _mm512_div_pd(numerator, safe_seg_sq);
                const __m512d fraction = _mm512_min_pd(_mm512_max_pd(u, _mm512_setzero_pd()), _mm512_set1_pd(1.0));
                const __m512d seg_dx = _mm512_sub_pd(
                    _mm512_add_pd(_mm512_loadu_pd(oldx), _mm512_mul_pd(fraction, sdx_v)), _mm512_set1_pd(px[planet]));
                const __m512d seg_dy = _mm512_sub_pd(
                    _mm512_add_pd(_mm512_loadu_pd(oldy), _mm512_mul_pd(fraction, sdy_v)), _mm512_set1_pd(py[planet]));
                const __m512d segment_d2 = _mm512_add_pd(_mm512_mul_pd(seg_dx, seg_dx), _mm512_mul_pd(seg_dy, seg_dy));
                const __mmask8 segment_hit = segment_possible & _mm512_cmp_pd_mask(segment_d2, _mm512_set1_pd(pr_sq[planet]), _CMP_LE_OQ);
                const __mmask8 planet_hit = (endpoint_hit | segment_hit) & ~collided;
                if (!planet_hit) continue;
                double d2_lane[8]; _mm512_storeu_pd(d2_lane, endpoint_d2);
                for (int lane = 0; lane < 8; ++lane) {
                    const __mmask8 lane_mask = (__mmask8)(1U << lane);
                    if (!(planet_hit & lane_mask)) continue;
                    const double passed_dot = (nx[lane] - ex[target[lane]]) * vx_lanes[lane] +
                                              (ny[lane] - ey[target[lane]]) * vy_lanes[lane];
                    if (!(best[lane] <= 16.0 || (best[lane] <= 225.0 && passed_dot > 0.0))) {
                        best[lane] = 1e30;
                        best_v = _mm512_mask_mov_pd(best_v, lane_mask, _mm512_set1_pd(1e30));
                    }
                }
                collided |= planet_hit;
            }
        }
        if (dt < 0.2) {
            collided |= (__mmask8)collision & active_mask & ~out_lanes;
        }
        active &= ~(int)out_lanes;
        active &= ~(int)collided;

        const __m512d src_dx_v = _mm512_sub_pd(nxv, _mm512_set1_pd(ox));
        const __m512d src_dy_v = _mm512_sub_pd(nyv, _mm512_set1_pd(oy));
        const __m512d src2_v = _mm512_add_pd(_mm512_mul_pd(src_dx_v, src_dx_v),
                                              _mm512_mul_pd(src_dy_v, src_dy_v));
        const __mmask8 returned = (__mmask8)left_source & (__mmask8)active &
            _mm512_cmp_pd_mask(src2_v, _mm512_set1_pd(16.0), _CMP_LE_OQ);
        const __mmask8 reset_best = (returned | (dt < 0.2 ? collided : 0)) &
            _mm512_cmp_pd_mask(best_v, _mm512_set1_pd(16.0), _CMP_GT_OQ);
        best_v = _mm512_mask_mov_pd(best_v, reset_best, _mm512_set1_pd(1e30));
        active &= ~(int)returned;
        left_source |= (int)((__mmask8)active &
            _mm512_cmp_pd_mask(src2_v, _mm512_set1_pd(25.0), _CMP_GT_OQ));
        const int enemy_active_mask = active;
        time_v = _mm512_mask_add_pd(time_v, (__mmask8)active_mask, time_v, _mm512_set1_pd(dt));
        const __m512d now_v = time_v;
        double frame_lanes[8];
        _mm512_storeu_pd(frame_lanes, now_v);
        const __mmask8 eligible_lanes = (__mmask8)enemy_active_mask;
        for (int enemy = 0; enemy < n_enemies; ++enemy) {
            if (dt < 0.2) {
                const __m512d dx_v = _mm512_sub_pd(nxv, _mm512_set1_pd(ex[enemy]));
                const __m512d dy_v = _mm512_sub_pd(nyv, _mm512_set1_pd(ey[enemy]));
                const __m512d d2_v = _mm512_add_pd(_mm512_mul_pd(dx_v, dx_v), _mm512_mul_pd(dy_v, dy_v));
                const __mmask8 eligible = eligible_lanes &
                    _mm512_cmp_pd_mask(d2_v, _mm512_add_pd(best_v, _mm512_set1_pd(3600.0)), _CMP_LE_OQ);
                const __mmask8 update = eligible & _mm512_cmp_pd_mask(d2_v, best_v, _CMP_LT_OQ);
                if (!update) continue;
                best_v = _mm512_mask_mov_pd(best_v, update, d2_v);
                best_frame_v = _mm512_mask_mov_pd(best_frame_v, update, now_v);
                double candidate_dx[8], candidate_dy[8], candidate_d2_lanes[8], frame_values[8];
                _mm512_storeu_pd(candidate_dx, dx_v);
                _mm512_storeu_pd(candidate_dy, dy_v);
                _mm512_storeu_pd(candidate_d2_lanes, d2_v);
                _mm512_storeu_pd(frame_values, now_v);
                for (int lane = 0; lane < 8; ++lane) {
                    const __mmask8 lane_mask = (__mmask8)(1U << lane);
                    if (!(update & lane_mask)) continue;
                    best[lane] = candidate_d2_lanes[lane]; best_frame[lane] = frame_values[lane];
                    target[lane] = enemy; signed_best[lane] = candidate_d2_lanes[lane];
                    sign[lane] = ((nx[lane] - oldx[lane]) * candidate_dy[lane] -
                                  (ny[lane] - oldy[lane]) * candidate_dx[lane]) >= 0.0;
                    valid[lane] = 1;
                }
                continue;
            } else {
                const __m512d dx_v = _mm512_sub_pd(nxv, _mm512_set1_pd(ex[enemy]));
                const __m512d dy_v = _mm512_sub_pd(nyv, _mm512_set1_pd(ey[enemy]));
                const __m512d endpoint_d2_v = _mm512_add_pd(_mm512_mul_pd(dx_v, dx_v), _mm512_mul_pd(dy_v, dy_v));
                const __mmask8 eligible = eligible_lanes & _mm512_cmp_pd_mask(endpoint_d2_v, _mm512_add_pd(best_v, _mm512_set1_pd(3600.0)), _CMP_LE_OQ);
                const __m512d sdx_v = _mm512_sub_pd(nxv, _mm512_loadu_pd(oldx));
                const __m512d sdy_v = _mm512_sub_pd(nyv, _mm512_loadu_pd(oldy));
                const __m512d seg_sq_v = _mm512_add_pd(_mm512_mul_pd(sdx_v, sdx_v), _mm512_mul_pd(sdy_v, sdy_v));
                const __mmask8 segment_possible = eligible &
                    _mm512_cmp_pd_mask(endpoint_d2_v, _mm512_set1_pd(3600.0), _CMP_LT_OQ) &
                    _mm512_cmp_pd_mask(seg_sq_v, _mm512_setzero_pd(), _CMP_GT_OQ);
                const __m512d numerator = _mm512_add_pd(
                    _mm512_mul_pd(_mm512_sub_pd(_mm512_set1_pd(ex[enemy]), _mm512_loadu_pd(oldx)), sdx_v),
                    _mm512_mul_pd(_mm512_sub_pd(_mm512_set1_pd(ey[enemy]), _mm512_loadu_pd(oldy)), sdy_v));
                const __m512d safe_seg_sq = _mm512_mask_mov_pd(_mm512_set1_pd(1.0), segment_possible, seg_sq_v);
                const __m512d u = _mm512_div_pd(numerator, safe_seg_sq);
                const __m512d fraction = _mm512_min_pd(_mm512_max_pd(u, _mm512_setzero_pd()), _mm512_set1_pd(1.0));
                const __m512d seg_dx = _mm512_sub_pd(_mm512_add_pd(_mm512_loadu_pd(oldx), _mm512_mul_pd(fraction, sdx_v)), _mm512_set1_pd(ex[enemy]));
                const __m512d seg_dy = _mm512_sub_pd(_mm512_add_pd(_mm512_loadu_pd(oldy), _mm512_mul_pd(fraction, sdy_v)), _mm512_set1_pd(ey[enemy]));
                const __m512d segment_d2 = _mm512_add_pd(_mm512_mul_pd(seg_dx, seg_dx), _mm512_mul_pd(seg_dy, seg_dy));
                const __m512d candidate_d2 = _mm512_mask_mov_pd(endpoint_d2_v, segment_possible, segment_d2);
                const __mmask8 update = eligible & _mm512_cmp_pd_mask(candidate_d2, best_v, _CMP_LT_OQ);
                if (!update) continue;
                best_v = _mm512_mask_mov_pd(best_v, update, candidate_d2);
                best_frame_v = _mm512_mask_mov_pd(best_frame_v, update, now_v);
                double candidate_dx[8], candidate_dy[8], candidate_d2_lanes[8], frame_values[8];
                _mm512_storeu_pd(candidate_dx, _mm512_mask_mov_pd(dx_v, segment_possible, seg_dx));
                _mm512_storeu_pd(candidate_dy, _mm512_mask_mov_pd(dy_v, segment_possible, seg_dy));
                _mm512_storeu_pd(candidate_d2_lanes, candidate_d2);
                _mm512_storeu_pd(frame_values, now_v);
                for (int lane = 0; lane < 8; ++lane) {
                    const __mmask8 lane_mask = (__mmask8)(1U << lane);
                    if (!(update & lane_mask)) continue;
                    best[lane] = candidate_d2_lanes[lane]; best_frame[lane] = frame_values[lane];
                    target[lane] = enemy; signed_best[lane] = candidate_d2_lanes[lane];
                    sign[lane] = ((nx[lane] - oldx[lane]) * candidate_dy[lane] - (ny[lane] - oldy[lane]) * candidate_dx[lane]) >= 0.0;
                    valid[lane] = 1;
                }
                continue;
            }
        }
        const __mmask8 hit_terminal = _mm512_cmp_pd_mask(best_v, _mm512_set1_pd(16.0), _CMP_LE_OQ) &
            _mm512_cmp_pd_mask(best_frame_v, now_v, _CMP_LT_OQ);
        const __mmask8 time_terminal = _mm512_cmp_pd_mask(now_v, horizon_v, _CMP_GE_OQ);
        const __mmask8 terminal = eligible_lanes & (hit_terminal | time_terminal);
        const __mmask8 finished = out_lanes | collided | returned | terminal;
        active &= ~(int)terminal;
        const __mmask8 update = eligible_lanes & ~terminal;
        x = _mm512_mask_mov_pd(x, update, nxv); y = _mm512_mask_mov_pd(y, update, nyv);
        vx = _mm512_mask_mov_pd(vx, update, nvx); vy = _mm512_mask_mov_pd(vy, update, nvy);
        ax = _mm512_mask_mov_pd(ax, update, nax); ay = _mm512_mask_mov_pd(ay, update, nay);

        if (finished) {
            double best_lanes[8], frame_lanes[8];
            _mm512_storeu_pd(best_lanes, best_v);
            _mm512_storeu_pd(frame_lanes, best_frame_v);
            double refill_vx[8], refill_vy[8], refill_ax[8], refill_ay[8], refill_hor[8];
            __mmask8 refill_mask = 0;
            for (int lane = 0; lane < 8; ++lane) {
                if (!(finished & (1U << lane))) continue;
                if (original_index[lane] < 0) continue;
                EvalResult* result = &results[original_index[lane]];
                result->miss = best_lanes[lane] < 1e29 ? sqrt(best_lanes[lane]) : 1e30;
                result->signed_miss = valid[lane] ? (sign[lane] ? sqrt(signed_best[lane]) : -sqrt(signed_best[lane])) : 1e30;
                result->confidence = 1.0; result->flight_frames = frame_lanes[lane];
                result->target_index = target[lane]; result->slingshots = 0; result->max_slingshots = 0;
                best[lane] = best_lanes[lane]; best_frame[lane] = frame_lanes[lane];
                if (next_angle >= n_angles) continue;
                const int index = next_angle++;
                const double rad = angles[index] * rad_scale;
                const double sp = speeds_arr ? speeds_arr[index] : speed;
                refill_vx[lane] = sp * cos(rad); refill_vy[lane] = -sp * sin(rad);
                refill_ax[lane] = initial_ax[lane]; refill_ay[lane] = initial_ay[lane];
                refill_hor[lane] = horizons_arr ? horizons_arr[index] : horizon;
                original_index[lane] = index;
                best[lane] = 1e30; signed_best[lane] = 0.0; best_frame[lane] = 1.0;
                target[lane] = 0; sign[lane] = 1; valid[lane] = 0;
                best_v = _mm512_mask_mov_pd(best_v, (__mmask8)(1U << lane), _mm512_set1_pd(1e30));
                best_frame_v = _mm512_mask_mov_pd(best_frame_v, (__mmask8)(1U << lane), _mm512_set1_pd(1.0));
                time_v = _mm512_mask_mov_pd(time_v, (__mmask8)(1U << lane), _mm512_setzero_pd());
                left_source &= ~(1U << lane);
                active |= 1U << lane;
                refill_mask |= (__mmask8)(1U << lane);
                ++g_octet_refill_calls;
            }
            const __m512d origin_x = _mm512_set1_pd(ox), origin_y = _mm512_set1_pd(oy);
            x = _mm512_mask_mov_pd(x, refill_mask, origin_x);
            y = _mm512_mask_mov_pd(y, refill_mask, origin_y);
            vx = _mm512_mask_loadu_pd(vx, refill_mask, refill_vx);
            vy = _mm512_mask_loadu_pd(vy, refill_mask, refill_vy);
            ax = _mm512_mask_loadu_pd(ax, refill_mask, refill_ax);
            ay = _mm512_mask_loadu_pd(ay, refill_mask, refill_ay);
            horizon_v = _mm512_mask_loadu_pd(horizon_v, refill_mask, refill_hor);
        }
    }
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, target("avx512f,avx512dq,avx512vl,no-fma"), optimize("fp-contract=off")))
#else
__attribute__((noinline, target("avx512f,avx512dq,avx512vl,no-fma")))
#endif
static void eval_informed_octet(double ox, double oy, int n_planets,
        const double* px, const double* py, const double* pr, const double* pr_sq,
    const double* pm, int n_enemies, const double* ex, const double* ey,
    const double* angles, double speed, double dt, double horizon, int n_angles,
    EvalResult* results) {
    eval_informed_octet_core(ox, oy, n_planets, px, py, pr, pr_sq, pm,
                             n_enemies, ex, ey, angles, speed, NULL, dt, horizon,
                             NULL, n_angles, results);
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, flatten, target("avx512f,avx512dq,avx512vl,no-fma"), optimize("fp-contract=off")))
#else
__attribute__((noinline, target("avx512f,avx512dq,avx512vl,no-fma")))
#endif
static void eval_informed_octet_dt004(double ox, double oy, int n_planets,
        const double* px, const double* py, const double* pr, const double* pr_sq,
    const double* pm, int n_enemies, const double* ex, const double* ey,
    const double* angles, double speed, double horizon, int n_angles,
    EvalResult* results) {
    ++g_octet_dt004_calls;
    eval_informed_octet_core(ox, oy, n_planets, px, py, pr, pr_sq, pm,
                             n_enemies, ex, ey, angles, speed, NULL, 0.04, horizon,
                             NULL, n_angles, results);
}

__attribute__((target("avx2,no-fma")))
static void gravity_quad_accel_impl(__m256d x, __m256d y,
                                    int n_planets, const double* px, const double* py,
                                    const double* pr_sq, const double* pm,
                                    double min_d2, int clamp_radius, const double* close_sq,
                                    int* out_collision_mask,
                                    __m256d* out_ax, __m256d* out_ay) {
    __m256d ax = _mm256_setzero_pd(), ay = _mm256_setzero_pd();
    const __m256d floor_v = _mm256_set1_pd(1e-6);
    int collision_mask = 0;
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#elif defined(__GNUC__)
#pragma GCC unroll 2
#endif
    for (int i = 0; i < n_planets; ++i) {
        const __m256d dx = _mm256_sub_pd(_mm256_set1_pd(px[i]), x);
        const __m256d dy = _mm256_sub_pd(_mm256_set1_pd(py[i]), y);
        __m256d d2 = _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy));
        const __m256d raw_d2 = d2;
        if (out_collision_mask) {
            const __m256d within_close = _mm256_cmp_pd(raw_d2, _mm256_set1_pd(close_sq[i]), _CMP_LE_OQ);
            const __m256d inside_planet = _mm256_cmp_pd(raw_d2, _mm256_set1_pd(pr_sq[i]), _CMP_LE_OQ);
            collision_mask |= _mm256_movemask_pd(_mm256_and_pd(within_close, inside_planet));
        }
        if (clamp_radius) {
            const __m256d radius = _mm256_set1_pd(pr_sq[i]);
            const __m256d use_radius = _mm256_cmp_pd(d2, radius, _CMP_LT_OQ);
            d2 = _mm256_blendv_pd(d2, radius, use_radius);
        }
        if (min_d2 > 0.0) {
            const __m256d minimum = _mm256_set1_pd(min_d2);
            const __m256d use_minimum = _mm256_cmp_pd(d2, minimum, _CMP_LT_OQ);
            d2 = _mm256_blendv_pd(d2, minimum, use_minimum);
        }
        d2 = _mm256_max_pd(d2, floor_v);
        const __m256d inv_d = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_sqrt_pd(d2));
        __m256d factor = _mm256_mul_pd(_mm256_set1_pd(pm[i]), inv_d);
        factor = _mm256_mul_pd(factor, inv_d);
        factor = _mm256_mul_pd(factor, inv_d);
        ax = _mm256_add_pd(ax, _mm256_mul_pd(dx, factor));
        ay = _mm256_add_pd(ay, _mm256_mul_pd(dy, factor));
    }
    if (out_collision_mask) *out_collision_mask = collision_mask;
    *out_ax = ax;
    *out_ay = ay;
}
#endif

static inline int update_slingshots(double r0x, double r0y, double r1x, double r1y,
                                    double sdx, double sdy,
                                    double d2, double dx, double dy, double mass,
                                    double vx, double vy, double dt, double v_sq,
                                    double* swept, double* bent, int* approached) {
    double radial_dot = r1x * sdx + r1y * sdy;
    if (radial_dot < 0.0) *approached = 1;
    if (!*approached) return 0;
    *swept += fabs(atan2(r0x * r1y - r0y * r1x, r0x * r1x + r0y * r1y));
    double inv_d = 1.0 / sqrt(fmax(d2, 1e-6));
    double f = mass * inv_d * inv_d * inv_d;
    double pax = dx * f, pay = dy * f;
    *bent += fabs(vx * pay - vy * pax) * dt / v_sq;
    return ((fabs(*swept) >= 0.85 && *bent >= 0.22 && radial_dot > 0.0) ||
            (fabs(*swept) >= 1.50 && *bent >= 0.35));
}

static inline int informed_update_slingshots(double rx, double ry, double sdx, double sdy,
                                    double d2, double dx, double dy, double mass,
                                    double inv_d, double vx, double vy, double dt, double v_sq,
                                    double* swept, double* bent, int* approached) {
    double radial_dot = rx * sdx + ry * sdy;
    if (radial_dot < 0.0) *approached = 1;
    if (!*approached) return 0;
    *swept += (rx * sdy - ry * sdx) / d2;
    double f = mass * inv_d * inv_d * inv_d;
    double pax = dx * f, pay = dy * f;
    *bent += fabs(vx * pay - vy * pax) * dt / v_sq;
    return ((fabs(*swept) >= 0.85 && *bent >= 0.22 && radial_dot > 0.0) ||
            (fabs(*swept) >= 1.50 && *bent >= 0.35));
}

static void ensure_informed_grid_scalar_reference_build(int n_planets, const double* px, const double* py, const double* pr, const double* pm) {
    if (n_planets > 64) n_planets = 64;
    double l_px[64] = {0.0}, l_py[64] = {0.0}, l_pm[64] = {0.0};
    __attribute__((aligned(32))) double l_close_sq[64] = {0};
    __attribute__((aligned(32))) double l_flyby_sq[64] = {0};
    int n_pad = (n_planets + 3) & ~3;
    for (int i = 0; i < n_planets; ++i) {
        l_px[i] = px[i]; l_py[i] = py[i]; l_pm[i] = pm[i];
        double cr = pr[i] + 28.0;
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
            planet_accel(x, y, n_pad, l_px, l_py, l_pm, 100.0,
                         &ax, &ay, NULL, NULL, NULL, NULL);
            for (int i = 0; i < n_planets; ++i) {
                double dx = px[i] - x, dy = py[i] - y;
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
    ++g_informed_grid_rebuild_calls;
}

static void informed_grid_build_avx512(int n_planets, const double* px, const double* py,
                                       const double* pr, const double* pm);
static int informed_grid_geometry_finite(int n, const double* px, const double* py,
                                         const double* pr, const double* pm);
static int informed_grid_fp_environment_supported(void);
int informed_grid_avx512_supported(void);

static int informed_grid_same_scene(int n_planets, const double* px, const double* py,
                                    const double* pr, const double* pm) {
    if (!g_inf_valid || n_planets != g_inf_key_n) return 0;
    for (int i = 0; i < n_planets; ++i) {
        if (px[i] != g_inf_key_px[i] || py[i] != g_inf_key_py[i] ||
            pr[i] != g_inf_key_pr[i] || pm[i] != g_inf_key_pm[i]) return 0;
    }
    return 1;
}

void ensure_informed_grid_scalar_reference(
    int n_planets, const double* px, const double* py, const double* pr, const double* pm,
    float* out_ax, float* out_ay, unsigned long long* out_close_mask, unsigned long long* out_flyby_mask
) {
    if (n_planets > 64) n_planets = 64;
    ensure_informed_grid_scalar_reference_build(n_planets, px, py, pr, pm);
    memcpy(out_ax, g_inf_ax, sizeof(g_inf_ax));
    memcpy(out_ay, g_inf_ay, sizeof(g_inf_ay));
    memcpy(out_close_mask, g_inf_close_mask, sizeof(g_inf_close_mask));
    memcpy(out_flyby_mask, g_inf_flyby_mask, sizeof(g_inf_flyby_mask));
    g_inf_valid = 0;
}

static void ensure_informed_grid(int n_planets, const double* px, const double* py, const double* pr, const double* pm) {
    if (n_planets > 64) n_planets = 64;
    if (informed_grid_same_scene(n_planets, px, py, pr, pm)) return;
    g_inf_key_n = n_planets;
    for (int i = 0; i < n_planets; ++i) {
        g_inf_key_px[i] = px[i]; g_inf_key_py[i] = py[i];
        g_inf_key_pr[i] = pr[i]; g_inf_key_pm[i] = pm[i];
    }
    g_inf_valid = 1;
    if (informed_grid_avx512_supported() && informed_grid_fp_environment_supported() &&
        informed_grid_geometry_finite(n_planets, px, py, pr, pm)) {
#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
        informed_grid_build_avx512(n_planets, px, py, pr, pm);
        ++g_informed_grid_rebuild_calls;
        return;
#endif
    }
    ensure_informed_grid_scalar_reference_build(n_planets, px, py, pr, pm);
}

#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, target("avx512f,avx512dq,avx512vl,no-fma"), optimize("fp-contract=off")))
#else
__attribute__((noinline, target("avx512f,avx512dq,avx512vl,no-fma")))
#endif
static void informed_grid_build_avx512(int n_planets, const double* px, const double* py,
        const double* pr, const double* pm) {
    ++g_informed_grid_simd_builder_calls;
    double l_px[64] = {0.0}, l_py[64] = {0.0}, l_pm[64] = {0.0};
    double close_sq[64], flyby_sq[64];
    const int n_pad = (n_planets + 3) & ~3;
    for (int i = 0; i < n_planets; ++i) {
        l_px[i] = px[i]; l_py[i] = py[i]; l_pm[i] = pm[i];
        double close_r = pr[i] + 28.0, flyby_r = pr[i] + 90.0;
        close_sq[i] = close_r * close_r;
        flyby_sq[i] = flyby_r * flyby_r;
    }
    for (int gy = 0; gy < INF_GH; ++gy) {
        const double y = INF_YMIN + gy * 10.0;
        int gx = 0;
        for (; gx + 7 < INF_GW; gx += 8) {
            const int lanes = 8;
            double xs[8], axv[8] = {0}, ayv[8] = {0};
            unsigned long long cm[8] = {0}, fm[8] = {0};
            for (int lane = 0; lane < lanes; ++lane) xs[lane] = INF_XMIN + (gx + lane) * 10.0;
            __m512d vx = _mm512_loadu_pd(xs), vaccx = _mm512_setzero_pd(), vaccy = _mm512_setzero_pd();
            for (int i = 0; i < n_pad; ++i) {
                __m512d dx = _mm512_sub_pd(_mm512_set1_pd(l_px[i]), vx);
                __m512d dy = _mm512_sub_pd(_mm512_set1_pd(l_py[i]), _mm512_set1_pd(y));
                __m512d d2 = _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy));
                __m512d min100 = _mm512_set1_pd(100.0), minfloor = _mm512_set1_pd(1e-6);
                d2 = _mm512_mask_mov_pd(d2, _mm512_cmp_pd_mask(d2, min100, _CMP_LT_OQ), min100);
                d2 = _mm512_mask_mov_pd(d2, _mm512_cmp_pd_mask(d2, minfloor, _CMP_LT_OQ), minfloor);
                __m512d inv = _mm512_div_pd(_mm512_set1_pd(1.0), _mm512_sqrt_pd(d2));
                __m512d factor = _mm512_mul_pd(_mm512_set1_pd(l_pm[i]), inv);
                factor = _mm512_mul_pd(factor, inv); factor = _mm512_mul_pd(factor, inv);
                vaccx = _mm512_add_pd(vaccx, _mm512_mul_pd(dx, factor));
                vaccy = _mm512_add_pd(vaccy, _mm512_mul_pd(dy, factor));
            }
            for (int i = 0; i < n_planets; ++i) {
                for (int lane = 0; lane < lanes; ++lane) {
                    double mdx = px[i] - xs[lane], mdy = py[i] - y;
                    double md2 = mdx * mdx + mdy * mdy;
                    if (md2 <= flyby_sq[i]) { fm[lane] |= 1ULL << i; if (md2 <= close_sq[i]) cm[lane] |= 1ULL << i; }
                }
            }
            _mm512_storeu_pd(axv, vaccx); _mm512_storeu_pd(ayv, vaccy);
            for (int lane = 0; lane < lanes; ++lane) {
                const int cell = gy * INF_GW + gx + lane;
                g_inf_ax[cell] = (float)axv[lane]; g_inf_ay[cell] = (float)ayv[lane];
                g_inf_close_mask[cell] = cm[lane]; g_inf_flyby_mask[cell] = fm[lane];
            }
        }
        for (; gx < INF_GW; ++gx) {
            const int cell = gy * INF_GW + gx;
            const double x = INF_XMIN + gx * 10.0;
            double ax = 0.0, ay = 0.0;
            unsigned long long cmask = 0ULL, fmask = 0ULL;
            for (int i = 0; i < n_pad; ++i) {
                double dx = l_px[i] - x, dy = l_py[i] - y, d2 = dx * dx + dy * dy;
                if (d2 < 100.0) d2 = 100.0;
                if (d2 < 1e-6) d2 = 1e-6;
                double inv = 1.0 / sqrt(d2), factor = ((l_pm[i] * inv) * inv) * inv;
                ax += dx * factor; ay += dy * factor;
            }
            for (int i = 0; i < n_planets; ++i) {
                double dx = px[i] - x, dy = py[i] - y, d2 = dx * dx + dy * dy;
                if (d2 <= flyby_sq[i]) { fmask |= 1ULL << i; if (d2 <= close_sq[i]) cmask |= 1ULL << i; }
            }
            g_inf_ax[cell] = (float)ax; g_inf_ay[cell] = (float)ay;
            g_inf_close_mask[cell] = cmask; g_inf_flyby_mask[cell] = fmask;
        }
    }
}
#endif

static int informed_grid_geometry_finite(int n, const double* px, const double* py, const double* pr, const double* pm) {
    for (int i = 0; i < n; ++i) if (!isfinite(px[i]) || !isfinite(py[i]) || !isfinite(pr[i]) || !isfinite(pm[i])) return 0;
    return 1;
}

int informed_grid_avx512_supported(void);

static int informed_grid_fp_environment_supported(void) {
#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
    return fegetround() == FE_TONEAREST &&
           (_mm_getcsr() & ((1U << 15) | (1U << 6) | 0x1f80U)) == 0x1f80U;
#else
    return 0;
#endif
}

int ensure_informed_grid_snapshot(
    int builder, int n_planets, const double* px, const double* py, const double* pr, const double* pm,
    float* out_ax, float* out_ay, unsigned long long* out_close_mask, unsigned long long* out_flyby_mask
) {
    if (n_planets > 64) n_planets = 64;
    if (builder != 0) return 0;
    ensure_informed_grid(n_planets, px, py, pr, pm);
    memcpy(out_ax, g_inf_ax, sizeof(g_inf_ax));
    memcpy(out_ay, g_inf_ay, sizeof(g_inf_ay));
    memcpy(out_close_mask, g_inf_close_mask, sizeof(g_inf_close_mask));
    memcpy(out_flyby_mask, g_inf_flyby_mask, sizeof(g_inf_flyby_mask));
    return 1;
}

int ensure_informed_grid_snapshot_avx512(int mode, int n_planets, const double* px, const double* py,
        const double* pr, const double* pm, float* out_ax, float* out_ay,
        unsigned long long* out_close_mask, unsigned long long* out_flyby_mask) {
    if (n_planets > 64) n_planets = 64;
    (void)mode;
    if (informed_grid_same_scene(n_planets, px, py, pr, pm)) {
        memcpy(out_ax, g_inf_ax, sizeof(g_inf_ax)); memcpy(out_ay, g_inf_ay, sizeof(g_inf_ay));
        memcpy(out_close_mask, g_inf_close_mask, sizeof(g_inf_close_mask)); memcpy(out_flyby_mask, g_inf_flyby_mask, sizeof(g_inf_flyby_mask));
        return 0;
    }
    int used_simd = 0;
    if (informed_grid_avx512_supported() && informed_grid_fp_environment_supported() &&
        informed_grid_geometry_finite(n_planets, px, py, pr, pm)) {
#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
        informed_grid_build_avx512(n_planets, px, py, pr, pm);
        ++g_informed_grid_rebuild_calls; used_simd = 1;
#endif
    }
    if (!used_simd) ensure_informed_grid_scalar_reference_build(n_planets, px, py, pr, pm);
    g_inf_key_n = n_planets;
    for (int i = 0; i < n_planets; ++i) {
        g_inf_key_px[i] = px[i]; g_inf_key_py[i] = py[i];
        g_inf_key_pr[i] = pr[i]; g_inf_key_pm[i] = pm[i];
    }
    g_inf_valid = 1;
    memcpy(out_ax, g_inf_ax, sizeof(g_inf_ax)); memcpy(out_ay, g_inf_ay, sizeof(g_inf_ay));
    memcpy(out_close_mask, g_inf_close_mask, sizeof(g_inf_close_mask)); memcpy(out_flyby_mask, g_inf_flyby_mask, sizeof(g_inf_flyby_mask));
    return used_simd;
}

void sample_informed_grid_scalar(int n_points, const double* x, const double* y,
                                 double* out_ax, double* out_ay, int* eligible) {
    for (int i = 0; i < n_points; ++i) {
        out_ax[i] = 0.0;
        out_ay[i] = 0.0;
        eligible[i] = 0;

        int gx = (int)((x[i] - INF_XMIN) * INF_INV);
        int gy = (int)((y[i] - INF_YMIN) * INF_INV);
        if (gx < 0 || gx >= INF_GW - 1 || gy < 0 || gy >= INF_GH - 1) continue;

        int cell_idx = gy * INF_GW + gx;
        if (g_inf_close_mask[cell_idx] != 0ULL) continue;

        double fx = (x[i] - INF_XMIN) * INF_INV - gx;
        double fy = (y[i] - INF_YMIN) * INF_INV - gy;
        double w00 = (1.0 - fx) * (1.0 - fy);
        double w10 = fx * (1.0 - fy);
        double w01 = (1.0 - fx) * fy;
        double w11 = fx * fy;
        out_ax[i] = w00 * g_inf_ax[cell_idx] + w10 * g_inf_ax[cell_idx + 1] +
                    w01 * g_inf_ax[cell_idx + INF_GW] +
                    w11 * g_inf_ax[cell_idx + INF_GW + 1];
        out_ay[i] = w00 * g_inf_ay[cell_idx] + w10 * g_inf_ay[cell_idx + 1] +
                    w01 * g_inf_ay[cell_idx + INF_GW] +
                    w11 * g_inf_ay[cell_idx + INF_GW + 1];
        eligible[i] = 1;
    }
}

#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((target("avx512f,avx512dq,avx512vl,no-fma"), optimize("fp-contract=off")))
#else
__attribute__((target("avx512f,avx512dq,avx512vl,no-fma")))
#endif
static void sample_informed_grid_avx512_masked_impl(
    int n, const double* x, const double* y,
    const unsigned long long* cell_mask,
    double* out_ax, double* out_ay, int* eligible
) {
    int indices[8] = {0};
    double fx_lane[8] = {0.0}, fy_lane[8] = {0.0};
    unsigned int lane_mask = 0;
    for (int lane = 0; lane < n; ++lane) {
        out_ax[lane] = 0.0;
        out_ay[lane] = 0.0;
        eligible[lane] = 0;
        int gx = (int)((x[lane] - INF_XMIN) * INF_INV);
        int gy = (int)((y[lane] - INF_YMIN) * INF_INV);
        if (gx < 0 || gx >= INF_GW - 1 || gy < 0 || gy >= INF_GH - 1) continue;
        int cell_idx = gy * INF_GW + gx;
        if (cell_mask[cell_idx] != 0ULL) continue;
        indices[lane] = cell_idx;
        fx_lane[lane] = (x[lane] - INF_XMIN) * INF_INV - gx;
        fy_lane[lane] = (y[lane] - INF_YMIN) * INF_INV - gy;
        eligible[lane] = 1;
        lane_mask |= 1U << lane;
    }

    __m256i idx = _mm256_loadu_si256((const __m256i*)indices);
    __m512d fx = _mm512_loadu_pd(fx_lane), fy = _mm512_loadu_pd(fy_lane);
    __m512d one_minus_fx = _mm512_sub_pd(_mm512_set1_pd(1.0), fx);
    __m512d one_minus_fy = _mm512_sub_pd(_mm512_set1_pd(1.0), fy);
    __m512d w00 = _mm512_mul_pd(one_minus_fx, one_minus_fy);
    __m512d w10 = _mm512_mul_pd(fx, one_minus_fy);
    __m512d w01 = _mm512_mul_pd(one_minus_fx, fy);
    __m512d w11 = _mm512_mul_pd(fx, fy);

    __m512d ax00 = _mm512_cvtps_pd(_mm256_mmask_i32gather_ps(_mm256_setzero_ps(), (__mmask8)0xff, idx, g_inf_ax, 4));
    __m512d ax10 = _mm512_cvtps_pd(_mm256_mmask_i32gather_ps(_mm256_setzero_ps(), (__mmask8)0xff, _mm256_add_epi32(idx, _mm256_set1_epi32(1)), g_inf_ax, 4));
    __m512d ax01 = _mm512_cvtps_pd(_mm256_mmask_i32gather_ps(_mm256_setzero_ps(), (__mmask8)0xff, _mm256_add_epi32(idx, _mm256_set1_epi32(INF_GW)), g_inf_ax, 4));
    __m512d ax11 = _mm512_cvtps_pd(_mm256_mmask_i32gather_ps(_mm256_setzero_ps(), (__mmask8)0xff, _mm256_add_epi32(idx, _mm256_set1_epi32(INF_GW + 1)), g_inf_ax, 4));
    __m512d ay00 = _mm512_cvtps_pd(_mm256_mmask_i32gather_ps(_mm256_setzero_ps(), (__mmask8)0xff, idx, g_inf_ay, 4));
    __m512d ay10 = _mm512_cvtps_pd(_mm256_mmask_i32gather_ps(_mm256_setzero_ps(), (__mmask8)0xff, _mm256_add_epi32(idx, _mm256_set1_epi32(1)), g_inf_ay, 4));
    __m512d ay01 = _mm512_cvtps_pd(_mm256_mmask_i32gather_ps(_mm256_setzero_ps(), (__mmask8)0xff, _mm256_add_epi32(idx, _mm256_set1_epi32(INF_GW)), g_inf_ay, 4));
    __m512d ay11 = _mm512_cvtps_pd(_mm256_mmask_i32gather_ps(_mm256_setzero_ps(), (__mmask8)0xff, _mm256_add_epi32(idx, _mm256_set1_epi32(INF_GW + 1)), g_inf_ay, 4));

    __m512d ax = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(w00, ax00), _mm512_mul_pd(w10, ax10)), _mm512_mul_pd(w01, ax01)), _mm512_mul_pd(w11, ax11));
    __m512d ay = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(w00, ay00), _mm512_mul_pd(w10, ay10)), _mm512_mul_pd(w01, ay01)), _mm512_mul_pd(w11, ay11));
    double ax_result[8], ay_result[8];
    _mm512_storeu_pd(ax_result, ax);
    _mm512_storeu_pd(ay_result, ay);
    for (int lane = 0; lane < n; ++lane) {
        out_ax[lane] = (lane_mask & (1U << lane)) != 0 ? ax_result[lane] : 0.0;
        out_ay[lane] = (lane_mask & (1U << lane)) != 0 ? ay_result[lane] : 0.0;
    }
}

static void sample_informed_grid_avx512_impl(int n, const double* x, const double* y,
                                             double* out_ax, double* out_ay, int* eligible) {
    sample_informed_grid_avx512_masked_impl(n, x, y, g_inf_close_mask, out_ax, out_ay, eligible);
}
#endif

#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512dq,avx512vl,no-fma"), optimize("fp-contract=off")))
static void eval_informed_grid_octet(
    double ox, double oy, int n_planets, const double* px, const double* py,
    const double* pr, const double* pr_sq, const double* pm, int n_enemies,
    const double* ex, const double* ey, int n_angles, const double* angles,
    double speed, double base_dt, double max_frames, int min_slingshots,
    EvalResult* results
) {
    if (min_slingshots == 0) {
        g_grid_trajectory_eval_calls += (unsigned long long)(n_angles / 8);
    }
    if (n_planets > 64) n_planets = 64;
    double arena_xmin = -500.0, arena_ymin = -500.0;
    double arena_xmax = sqrt(2000000.0 * 16.0 / 9.0) + 500.0;
    double arena_ymax = sqrt(2000000.0 * 9.0 / 16.0) + 500.0;
    __attribute__((aligned(32))) double l_px[64] = {0.0}, l_py[64] = {0.0};
    __attribute__((aligned(32))) double l_pr_sq[64] = {0.0}, l_pm[64] = {0.0};
    double close_sq[64] = {0.0}, fly_sq[64] = {0.0};
    const int n_pad = (n_planets + 3) & ~3;
    for (int i = 0; i < n_planets; ++i) {
        l_px[i] = px[i]; l_py[i] = py[i]; l_pr_sq[i] = pr_sq[i]; l_pm[i] = pm[i];
        arena_xmin = fmin(arena_xmin, px[i] - 500.0);
        arena_xmax = fmax(arena_xmax, px[i] + 500.0);
        arena_ymin = fmin(arena_ymin, py[i] - 500.0);
        arena_ymax = fmax(arena_ymax, py[i] + 500.0);
        const double close_radius = pr[i] + (min_slingshots > 0 ? 65.0 : 28.0);
        close_sq[i] = close_radius * close_radius;
        const double fly_radius = pr[i] + 65.0;
        fly_sq[i] = fly_radius * fly_radius;
    }
    for (int i = 0; i < n_enemies; ++i) {
        arena_xmin = fmin(arena_xmin, ex[i] - 500.0);
        arena_xmax = fmax(arena_xmax, ex[i] + 500.0);
        arena_ymin = fmin(arena_ymin, ey[i] - 500.0);
        arena_ymax = fmax(arena_ymax, ey[i] + 500.0);
    }

    const unsigned long long* cell_mask = min_slingshots > 0 ? g_inf_flyby_mask : g_inf_close_mask;
    GridTrajectoryLane lanes[8];
    double swept[8][64] = {{0.0}}, bent[8][64] = {{0.0}};
    int approached[8][64] = {{0}};
    unsigned long long completed_mask[8] = {0};
    int original_index[8];
    int next_angle = 0;
    __mmask8 active_mask = 0;
    for (int lane = 0; lane < 8; ++lane) {
        original_index[lane] = -1;
        if (next_angle < n_angles) {
            original_index[lane] = next_angle;
            grid_lane_init(&lanes[lane], ox, oy, angles[next_angle], speed,
                           n_planets, n_pad, l_px, l_py, l_pm, close_sq, max_frames);
            ++next_angle;
            if (lanes[lane].active) active_mask |= (__mmask8)(1U << lane);
            else {
                EvalResult* result = &results[original_index[lane]];
                result->miss = 1e30; result->signed_miss = 1e30; result->confidence = 1.0;
                result->flight_frames = 1.0; result->target_index = 0;
                result->slingshots = 0; result->max_slingshots = 0;
                original_index[lane] = -1;
            }
        } else {
            memset(&lanes[lane], 0, sizeof(lanes[lane]));
        }
    }

    while (active_mask) {
        double query_x[8] = {ox, ox, ox, ox, ox, ox, ox, ox};
        double query_y[8] = {oy, oy, oy, oy, oy, oy, oy, oy};
        double next_x[8] = {ox, ox, ox, ox, ox, ox, ox, ox};
        double next_y[8] = {oy, oy, oy, oy, oy, oy, oy, oy};
        double sampled_ax[8] = {0.0}, sampled_ay[8] = {0.0};
        int sampled_eligible[8] = {0};
        double lane_dt[8] = {0.0};
        for (int lane = 0; lane < 8; ++lane) {
            if (!(active_mask & (__mmask8)(1U << lane))) continue;
            const double dt = (base_dt > 0.25 && lanes[lane].near_planet) ? 0.25 : base_dt;
            lane_dt[lane] = dt;
            const double half_dt_sq = 0.5 * dt * dt;
            next_x[lane] = lanes[lane].x + lanes[lane].vx * dt + lanes[lane].ax * half_dt_sq;
            next_y[lane] = lanes[lane].y + lanes[lane].vy * dt + lanes[lane].ay * half_dt_sq;
            query_x[lane] = next_x[lane];
            query_y[lane] = next_y[lane];
        }
        sample_informed_grid_avx512_masked_impl(8, query_x, query_y, cell_mask,
                                                sampled_ax, sampled_ay, sampled_eligible);
        for (int lane = 0; lane < 8; ++lane) {
            if (!(active_mask & (__mmask8)(1U << lane))) continue;
            grid_lane_finish_step(&lanes[lane], ox, oy, next_x[lane], next_y[lane],
                                 sampled_ax[lane], sampled_ay[lane], sampled_eligible[lane],
                                 lane_dt[lane], arena_xmin, arena_xmax, arena_ymin, arena_ymax,
                                 n_planets, n_pad, l_px, l_py, l_pr_sq, l_pm, close_sq, fly_sq,
                                 n_enemies, ex, ey, min_slingshots, swept[lane], bent[lane],
                                 approached[lane], &completed_mask[lane], max_frames);
            if (!lanes[lane].active) {
                EvalResult* result = &results[original_index[lane]];
                result->miss = lanes[lane].best_sq < 1e29 ? sqrt(lanes[lane].best_sq) : 1e30;
                if (!lanes[lane].best_signed_valid) result->signed_miss = 1e30;
                else {
                    const double signed_distance = lanes[lane].best_sq == lanes[lane].best_signed_sq &&
                                                   lanes[lane].best_sq < 1e29
                        ? result->miss : sqrt(lanes[lane].best_signed_sq);
                    result->signed_miss = lanes[lane].best_signed_positive ? signed_distance : -signed_distance;
                }
                result->confidence = 1.0;
                result->flight_frames = lanes[lane].best_frame;
                result->target_index = lanes[lane].best_target;
                result->slingshots = lanes[lane].best_slingshots;
                result->max_slingshots = lanes[lane].slingshots;

                if (next_angle < n_angles) {
                    original_index[lane] = next_angle;
                    memset(swept[lane], 0, (size_t)n_planets * sizeof(double));
                    memset(bent[lane], 0, (size_t)n_planets * sizeof(double));
                    memset(approached[lane], 0, (size_t)n_planets * sizeof(int));
                    completed_mask[lane] = 0ULL;
                    grid_lane_init(&lanes[lane], ox, oy, angles[next_angle], speed,
                                   n_planets, n_pad, l_px, l_py, l_pm, close_sq, max_frames);
                    ++next_angle;
                    if (!lanes[lane].active) active_mask &= (__mmask8)~(1U << lane);
                } else {
                    original_index[lane] = -1;
                    active_mask &= (__mmask8)~(1U << lane);
                }
            }
        }
    }
}
#endif

int informed_grid_avx512_supported(void) {
#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
#else
    return 0;
#endif
}

int sample_informed_grid_avx512(int n, const double* x, const double* y,
                                double* out_ax, double* out_ay, int* eligible) {
    if (n < 1 || n > 8 || !informed_grid_avx512_supported()) return 0;
#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
    sample_informed_grid_avx512_impl(n, x, y, out_ax, out_ay, eligible);
    return 1;
#else
    return 0;
#endif
}

static unsigned long long g_informed_grid_simd_chunks = 0ULL;

unsigned long long informed_grid_simd_chunk_count(void) { return g_informed_grid_simd_chunks; }

void sample_informed_grid_batch(int n, const double* x, const double* y,
                                double* out_ax, double* out_ay, int* eligible) {
    if (n <= 0) return;
    if (!informed_grid_avx512_supported()) {
        sample_informed_grid_scalar(n, x, y, out_ax, out_ay, eligible);
        return;
    }
    int offset = 0;
    for (; offset + 8 <= n; offset += 8) {
        sample_informed_grid_avx512_impl(8, x + offset, y + offset,
                                         out_ax + offset, out_ay + offset, eligible + offset);
        ++g_informed_grid_simd_chunks;
    }
    if (offset < n) {
        sample_informed_grid_avx512_impl(n - offset, x + offset, y + offset,
                                         out_ax + offset, out_ay + offset, eligible + offset);
        ++g_informed_grid_simd_chunks;
    }
}

void eval_informed_scalar(
    double ox, double oy,
    int n_planets, const double* px, const double* py, const double* pr, const double* pr_sq, const double* pm,
    int n_enemies, const double* ex, const double* ey, int focus_target,
    int n_angles, const double* angles,
    double speed, double base_dt, double max_frames, int min_slingshots, int use_grid,
    EvalResult* results
) {
    (void)focus_target;
    if (n_planets > 64) n_planets = 64;
    double arena_xmin = -500.0, arena_ymin = -500.0;
    double arena_xmax = sqrt(2000000.0 * 16.0 / 9.0) + 500.0;
    double arena_ymax = sqrt(2000000.0 * 9.0 / 16.0) + 500.0;
    for (int i = 0; i < n_planets; ++i) {
        arena_xmin = fmin(arena_xmin, px[i] - 500.0);
        arena_xmax = fmax(arena_xmax, px[i] + 500.0);
        arena_ymin = fmin(arena_ymin, py[i] - 500.0);
        arena_ymax = fmax(arena_ymax, py[i] + 500.0);
    }
    for (int i = 0; i < n_enemies; ++i) {
        arena_xmin = fmin(arena_xmin, ex[i] - 500.0);
        arena_xmax = fmax(arena_xmax, ex[i] + 500.0);
        arena_ymin = fmin(arena_ymin, ey[i] - 500.0);
        arena_ymax = fmax(arena_ymax, ey[i] + 500.0);
    }
    if (use_grid) {
        ensure_informed_grid(n_planets, px, py, pr, pm);
    }
    __attribute__((aligned(32))) double l_px[64] = {0};
    __attribute__((aligned(32))) double l_py[64] = {0};
    __attribute__((aligned(32))) double l_pr_sq[64] = {0};
    __attribute__((aligned(32))) double l_pm[64] = {0};
    __attribute__((aligned(32))) double l_fly_sq[64] = {0};
    __attribute__((aligned(32))) double l_close_sq[64] = {0};
    int n_pad = (n_planets + 3) & ~3;
    for (int i = 0; i < n_planets; ++i) {
        l_px[i] = px[i];
        l_py[i] = py[i];
        l_pr_sq[i] = pr_sq[i];
        l_pm[i] = pm[i];
        double fr = pr[i] + 65.0;
        l_fly_sq[i] = fr * fr;
        double cr = pr[i] + (min_slingshots > 0 ? 65.0 : 28.0);
        l_close_sq[i] = cr * cr;
    }

    for (int a = 0; a < n_angles; ++a) {
        double rad = angles[a] * (3.14159265358979323846 / 180.0);
        double vx = speed * cos(rad);
        double vy = -speed * sin(rad);
        double x = ox, y = oy;
        double ax = 0.0, ay = 0.0;
        int near_planet = 0;
        planet_accel(x, y, n_pad, l_px, l_py, l_pm, 0.0, &ax, &ay, NULL, NULL, NULL, NULL);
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
        double best_signed_sq = 0.0;
        int best_signed_positive = 1;
        int best_signed_valid = 0;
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
            if (nx < arena_xmin || nx > arena_xmax || ny < arena_ymin || ny > arena_ymax) break;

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

            int in_grid = use_grid && gx >= 0 && gx < INF_GW - 1 && gy >= 0 && gy < INF_GH - 1;
            unsigned long long step_mask = in_grid ? (min_slingshots > 0 ? g_inf_flyby_mask[cell_idx] : g_inf_close_mask[cell_idx]) : 1ULL;
            if (use_grid && in_grid && !step_mask) {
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
                double step_dx[64], step_dy[64], step_d2[64], step_inv_d[64];
                if (min_slingshots > 0) {
                    planet_accel(nx, ny, n_pad, l_px, l_py, l_pm, 0.0, &nax, &nay,
                                 step_dx, step_dy, step_d2, step_inv_d);
                } else {
                    planet_accel(nx, ny, n_pad, l_px, l_py, l_pm, 0.0, &nax, &nay,
                                 NULL, NULL, step_d2, NULL);
                }
                for (int i = 0; i < n_planets; ++i) {
                    double d2 = step_d2[i];
                    if (d2 <= l_close_sq[i]) {
                        near_planet = 1;
                        if (d2 <= l_pr_sq[i]) {
                            crashed = 1;
                            break;
                        }
                        if (dt >= 0.2 && seg_sq > 0.0) {
                            double d_segment_sq = closest_segment_sq(x, y, sdx, sdy, seg_sq, l_px[i], l_py[i], NULL, NULL);
                            if (d_segment_sq <= l_pr_sq[i]) {
                                crashed = 1;
                                break;
                            }
                        }
                    }
                    if (min_slingshots > 0 && !(completed_mask & (1ULL << i)) && d2 <= l_fly_sq[i]) {
                        double dx = step_dx[i], dy = step_dy[i];
                        double rx = -dx, ry = -dy;
                        if (informed_update_slingshots(rx, ry, sdx, sdy, d2, dx, dy, l_pm[i], step_inv_d[i], vx, vy, dt, v_sq,
                                              &swept[i], &bent[i], &approached[i])) {
                            completed_mask |= (1ULL << i);
                            slingshots++;
                        }
                    }
                }
            }
            if (crashed) {
                double passed_dot = (nx - ex[best_target]) * vx + (ny - ey[best_target]) * vy;
                if (best_sq <= 16.0 && best_slingshots >= min_slingshots) break;
                if ((base_dt > 0.1 || use_grid != 0) && best_sq <= 225.0 && passed_dot > 0.0 && best_slingshots >= min_slingshots) break;
                best_sq = 1e30;
                break;
            }

            double nvx = vx + (ax + nax) * dt_half;
            double nvy = vy + (ay + nay) * dt_half;

            double src_d2 = (nx - ox)*(nx - ox) + (ny - oy)*(ny - oy);
            if (left_source && src_d2 <= 16.0) {
                if (best_sq > 16.0 || best_slingshots < min_slingshots) best_sq = 1e30;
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
                        d2 = closest_segment_sq(x, y, sdx, sdy, seg_sq, ex[e], ey[e], NULL, NULL);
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
                    double px_e = nx - ex[e], py_e = ny - ey[e];
                    double d2_end = px_e*px_e + py_e*py_e;
                    if (d2_end > best_sq + 3600.0) continue;
                    double d2 = d2_end;
                    if (dt >= 0.2 && seg_sq > 0.0 && d2_end < 3600.0) {
                        d2 = closest_segment_sq(x, y, sdx, sdy, seg_sq, ex[e], ey[e], &px_e, &py_e);
                    }
                    if (d2 < best_sq) {
                        best_sq = d2;
                        best_target = e;
                        best_frame = t_frame;
                        best_slingshots = slingshots;
                        best_signed_sq = d2;
                        best_signed_positive = (sdx * py_e - sdy * px_e) >= 0.0;
                        best_signed_valid = 1;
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
        if (!best_signed_valid) {
            results[a].signed_miss = 1e30;
        } else {
            double signed_distance = best_sq == best_signed_sq && best_sq < 1e29
                ? results[a].miss : sqrt(best_signed_sq);
            results[a].signed_miss = best_signed_positive ? signed_distance : -signed_distance;
        }
        results[a].confidence = 1.0;
        results[a].flight_frames = best_frame;
        results[a].target_index = best_target;
        results[a].slingshots = best_slingshots;
        results[a].max_slingshots = slingshots;
    }
}

static unsigned long long g_pair_eval_calls = 0;
static unsigned long long g_quad_eval_calls = 0;
static unsigned long long g_quad_refill_calls = 0;

void reset_pair_eval_calls(void) { g_pair_eval_calls = 0; }
unsigned long long get_pair_eval_calls(void) { return g_pair_eval_calls; }
void reset_quad_eval_calls(void) { g_quad_eval_calls = 0; }
unsigned long long get_quad_eval_calls(void) { return g_quad_eval_calls; }
void reset_quad_refill_calls(void) { g_quad_refill_calls = 0; }
unsigned long long get_quad_refill_calls(void) { return g_quad_refill_calls; }
int gravity_quad_uses_avx2(void) {
#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
#else
    return 0;
#endif
}

#if defined(__SSE2__)
static void eval_informed_pair(
    double ox, double oy, int n_planets, const double* px, const double* py,
    const double* pr, const double* pr_sq, const double* pm, int n_enemies, const double* ex,
    const double* ey, double speed, double base_dt, double max_frames,
    const double* angles, EvalResult* results
) {
    ++g_pair_eval_calls;
    if (n_planets > 64) n_planets = 64;
    double arena_xmin = -500.0, arena_ymin = -500.0;
    double arena_xmax = sqrt(2000000.0 * 16.0 / 9.0) + 500.0;
    double arena_ymax = sqrt(2000000.0 * 9.0 / 16.0) + 500.0;
    for (int i = 0; i < n_planets; ++i) {
        arena_xmin = fmin(arena_xmin, px[i] - 500.0);
        arena_xmax = fmax(arena_xmax, px[i] + 500.0);
        arena_ymin = fmin(arena_ymin, py[i] - 500.0);
        arena_ymax = fmax(arena_ymax, py[i] + 500.0);
    }
    for (int i = 0; i < n_enemies; ++i) {
        arena_xmin = fmin(arena_xmin, ex[i] - 500.0);
        arena_xmax = fmax(arena_xmax, ex[i] + 500.0);
        arena_ymin = fmin(arena_ymin, ey[i] - 500.0);
        arena_ymax = fmax(arena_ymax, ey[i] + 500.0);
    }
    double close_sq[64];
    for (int i = 0; i < n_planets; ++i) {
        double cr = pr[i] + 28.0;
        close_sq[i] = cr * cr;
    }
    double x_lane[2] = {ox, ox}, y_lane[2] = {oy, oy};
    double vx_lane[2], vy_lane[2], ax_lane[2], ay_lane[2];
    int active[2] = {max_frames > 0.0, max_frames > 0.0}, left_source[2] = {0, 0};
    double best_sq[2] = {1e30, 1e30}, best_signed_sq[2] = {0.0, 0.0};
    int best_signed_positive[2] = {1, 1}, best_signed_valid[2] = {0, 0};
    int best_target[2] = {0, 0}, best_slingshots[2] = {0, 0}, slingshots[2] = {0, 0};
    double best_frame[2] = {1.0, 1.0}, t_frame[2] = {0.0, 0.0};
    for (int lane = 0; lane < 2; ++lane) {
        double rad = angles[lane] * (3.14159265358979323846 / 180.0);
        vx_lane[lane] = speed * cos(rad);
        vy_lane[lane] = -speed * sin(rad);
    }
    gravity_pair_accel_impl(ox, oy, ox, oy, n_planets, px, py, pr_sq, pm, 0.0, 0, ax_lane, ay_lane);
    const __m128d dt_v = _mm_set1_pd(base_dt);
    const __m128d half_dt_sq_v = _mm_set1_pd(0.5 * base_dt * base_dt);
    while (active[0] || active[1]) {
        __m128d x = _mm_loadu_pd(x_lane), y = _mm_loadu_pd(y_lane);
        __m128d vx = _mm_loadu_pd(vx_lane), vy = _mm_loadu_pd(vy_lane);
        __m128d ax = _mm_loadu_pd(ax_lane), ay = _mm_loadu_pd(ay_lane);
        __m128d nx_v = _mm_add_pd(_mm_add_pd(x, _mm_mul_pd(vx, dt_v)), _mm_mul_pd(ax, half_dt_sq_v));
        __m128d ny_v = _mm_add_pd(_mm_add_pd(y, _mm_mul_pd(vy, dt_v)), _mm_mul_pd(ay, half_dt_sq_v));
        double nx_lane[2], ny_lane[2];
        _mm_storeu_pd(nx_lane, nx_v); _mm_storeu_pd(ny_lane, ny_v);
        double next_ax[2], next_ay[2];
        gravity_pair_accel_impl(nx_lane[0], ny_lane[0], nx_lane[1], ny_lane[1], n_planets,
                                px, py, pr_sq, pm, 0.0, 0, next_ax, next_ay);
        __m128d next_vx_v = _mm_add_pd(vx, _mm_mul_pd(_mm_add_pd(ax, _mm_loadu_pd(next_ax)), _mm_set1_pd(0.5 * base_dt)));
        __m128d next_vy_v = _mm_add_pd(vy, _mm_mul_pd(_mm_add_pd(ay, _mm_loadu_pd(next_ay)), _mm_set1_pd(0.5 * base_dt)));
        double next_vx[2], next_vy[2];
        _mm_storeu_pd(next_vx, next_vx_v); _mm_storeu_pd(next_vy, next_vy_v);
        for (int lane = 0; lane < 2; ++lane) {
            if (!active[lane]) continue;
            double nx = nx_lane[lane], ny = ny_lane[lane];
            double sdx = nx - x_lane[lane], sdy = ny - y_lane[lane];
            double v_sq = vx_lane[lane]*vx_lane[lane] + vy_lane[lane]*vy_lane[lane];
            if (v_sq < 1e-6) v_sq = 1e-6;
            t_frame[lane] += base_dt;
            if (nx < arena_xmin || nx > arena_xmax || ny < arena_ymin || ny > arena_ymax) { active[lane] = 0; continue; }
            int crashed = 0;
            for (int i = 0; i < n_planets; ++i) {
                double dx = px[i] - nx, dy = py[i] - ny;
                double d2 = dx*dx + dy*dy;
                if (d2 <= close_sq[i]) {
                    if (d2 <= pr_sq[i]) { crashed = 1; break; }
                }
            }
            if (crashed) {
                double passed_dot = (nx - ex[best_target[lane]]) * vx_lane[lane] + (ny - ey[best_target[lane]]) * vy_lane[lane];
                if (best_sq[lane] <= 16.0 && best_slingshots[lane] >= 0) { active[lane] = 0; continue; }
                if (base_dt > 0.1 && best_sq[lane] <= 225.0 && passed_dot > 0.0 && best_slingshots[lane] >= 0) { active[lane] = 0; continue; }
                best_sq[lane] = 1e30; active[lane] = 0; continue;
            }
            double src_d2 = (nx - ox)*(nx - ox) + (ny - oy)*(ny - oy);
            if (left_source[lane] && src_d2 <= 16.0) {
                if (best_sq[lane] > 16.0) best_sq[lane] = 1e30;
                active[lane] = 0; continue;
            }
            if (src_d2 > 25.0) left_source[lane] = 1;
            for (int e = 0; e < n_enemies; ++e) {
                double px_e = nx - ex[e], py_e = ny - ey[e];
                double d2_end = px_e*px_e + py_e*py_e;
                if (d2_end > best_sq[lane] + 3600.0) continue;
                double d2 = d2_end;
                if (d2 < best_sq[lane]) {
                    best_sq[lane] = d2; best_target[lane] = e; best_frame[lane] = t_frame[lane];
                    best_signed_sq[lane] = d2; best_signed_positive[lane] = (sdx * py_e - sdy * px_e) >= 0.0; best_signed_valid[lane] = 1;
                }
            }
            if (best_sq[lane] <= 16.0 && best_frame[lane] < t_frame[lane]) { active[lane] = 0; continue; }
            x_lane[lane] = nx; y_lane[lane] = ny; vx_lane[lane] = next_vx[lane]; vy_lane[lane] = next_vy[lane];
            ax_lane[lane] = next_ax[lane]; ay_lane[lane] = next_ay[lane];
            if (t_frame[lane] >= max_frames) active[lane] = 0;
        }
    }
    for (int lane = 0; lane < 2; ++lane) {
        results[lane].miss = best_sq[lane] < 1e29 ? sqrt(best_sq[lane]) : 1e30;
        if (!best_signed_valid[lane]) results[lane].signed_miss = 1e30;
        else {
            double signed_d = best_sq[lane] == best_signed_sq[lane] && best_sq[lane] < 1e29 ? results[lane].miss : sqrt(best_signed_sq[lane]);
            results[lane].signed_miss = best_signed_positive[lane] ? signed_d : -signed_d;
        }
        results[lane].confidence = 1.0; results[lane].flight_frames = best_frame[lane];
        results[lane].target_index = best_target[lane]; results[lane].slingshots = best_slingshots[lane];
        results[lane].max_slingshots = slingshots[lane];
    }
}
#endif

#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,no-fma")))
static inline void store_quad_lane_result(EvalResult* result, double best_sq,
                                          double best_signed_sq, int best_signed_positive,
                                          int best_signed_valid, int best_target,
                                          double best_frame, int best_slingshots,
                                          int slingshots) {
    result->miss = best_sq < 1e29 ? sqrt(best_sq) : 1e30;
    if (!best_signed_valid) result->signed_miss = 1e30;
    else {
        double signed_d = best_sq == best_signed_sq && best_sq < 1e29 ? result->miss : sqrt(best_signed_sq);
        result->signed_miss = best_signed_positive ? signed_d : -signed_d;
    }
    result->confidence = 1.0;
    result->flight_frames = best_frame;
    result->target_index = best_target;
    result->slingshots = best_slingshots;
    result->max_slingshots = slingshots;
}

__attribute__((target("avx2,no-fma")))
static void eval_informed_quad(
    double ox, double oy, int n_planets, const double* px, const double* py,
    const double* pr, const double* pr_sq, const double* pm, int n_enemies,
    const double* ex, const double* ey, int n_angles, const double* angles,
    double speed, double base_dt, double max_frames, EvalResult* results
) {
    ++g_quad_eval_calls;
    if (n_planets > 64) n_planets = 64;
    double arena_xmin = -500.0, arena_ymin = -500.0;
    double arena_xmax = sqrt(2000000.0 * 16.0 / 9.0) + 500.0;
    double arena_ymax = sqrt(2000000.0 * 9.0 / 16.0) + 500.0;
    for (int i = 0; i < n_planets; ++i) {
        arena_xmin = fmin(arena_xmin, px[i] - 500.0); arena_xmax = fmax(arena_xmax, px[i] + 500.0);
        arena_ymin = fmin(arena_ymin, py[i] - 500.0); arena_ymax = fmax(arena_ymax, py[i] + 500.0);
    }
    for (int i = 0; i < n_enemies; ++i) {
        arena_xmin = fmin(arena_xmin, ex[i] - 500.0); arena_xmax = fmax(arena_xmax, ex[i] + 500.0);
        arena_ymin = fmin(arena_ymin, ey[i] - 500.0); arena_ymax = fmax(arena_ymax, ey[i] + 500.0);
    }
    double close_sq[64];
    for (int i = 0; i < n_planets; ++i) { double cr = pr[i] + 28.0; close_sq[i] = cr * cr; }
    if (max_frames <= 0.0) {
        for (int a = 0; a < n_angles; ++a)
            store_quad_lane_result(&results[a], 1e30, 0.0, 1, 0, 0, 1.0, 0, 0);
        return;
    }
    __m256d initial_ax_v, initial_ay_v;
    gravity_quad_accel_impl(_mm256_set1_pd(ox), _mm256_set1_pd(oy), n_planets,
                            px, py, pr_sq, pm, 0.0, 0, NULL, NULL,
                            &initial_ax_v, &initial_ay_v);
    const double initial_ax = _mm256_cvtsd_f64(initial_ax_v);
    const double initial_ay = _mm256_cvtsd_f64(initial_ay_v);
    const __m256d dt_v = _mm256_set1_pd(base_dt);
    const __m256d dt_sq_half_v = _mm256_set1_pd(0.5 * base_dt * base_dt);
    const __m256d dt_half_v = _mm256_set1_pd(0.5 * base_dt);
    double x_lane[4] = {ox, ox, ox, ox}, y_lane[4] = {oy, oy, oy, oy};
    double vx_lane[4] = {0.0, 0.0, 0.0, 0.0}, vy_lane[4] = {0.0, 0.0, 0.0, 0.0};
    double ax_lane[4] = {initial_ax, initial_ax, initial_ax, initial_ax};
    double ay_lane[4] = {initial_ay, initial_ay, initial_ay, initial_ay};
    int active[4] = {0, 0, 0, 0};
    int lane_angle[4] = {-1, -1, -1, -1};
    double best_sq[4] = {1e30, 1e30, 1e30, 1e30};
    double best_signed_sq[4] = {0.0, 0.0, 0.0, 0.0};
    int best_signed_positive[4] = {1, 1, 1, 1}, best_signed_valid[4] = {0, 0, 0, 0};
    int best_target[4] = {0, 0, 0, 0}, best_slingshots[4] = {0, 0, 0, 0};
    int max_slingshots[4] = {0, 0, 0, 0};
    double best_frame[4] = {1.0, 1.0, 1.0, 1.0}, t_frame[4] = {0.0, 0.0, 0.0, 0.0};
    int next_angle = 0;
    for (int lane = 0; lane < 4 && next_angle < n_angles; ++lane) {
        int index = next_angle++;
        double rad = angles[index] * (3.14159265358979323846 / 180.0);
        vx_lane[lane] = speed * cos(rad);
        vy_lane[lane] = -speed * sin(rad);
        lane_angle[lane] = index;
        active[lane] = 1;
    }
    __m256d x_state = _mm256_loadu_pd(x_lane), y_state = _mm256_loadu_pd(y_lane);
    __m256d vx_state = _mm256_loadu_pd(vx_lane), vy_state = _mm256_loadu_pd(vy_lane);
    __m256d ax_state = _mm256_loadu_pd(ax_lane), ay_state = _mm256_loadu_pd(ay_lane);
    __m256d frame_state = _mm256_setzero_pd();
    __m256d signed_sq_state = _mm256_setzero_pd();
    __m256d left_source_state = _mm256_setzero_pd();
    const __m256d one_dt = _mm256_set1_pd(base_dt);
    const __m256d five_sq = _mm256_set1_pd(25.0);
    const __m256d sixteen_sq = _mm256_set1_pd(16.0);
    const __m256d zero_v = _mm256_setzero_pd();

    while (active[0] || active[1] || active[2] || active[3]) {
        const __m256d nx_v = _mm256_add_pd(_mm256_add_pd(x_state, _mm256_mul_pd(vx_state, dt_v)), _mm256_mul_pd(ax_state, dt_sq_half_v));
        const __m256d ny_v = _mm256_add_pd(_mm256_add_pd(y_state, _mm256_mul_pd(vy_state, dt_v)), _mm256_mul_pd(ay_state, dt_sq_half_v));
        int active_mask = (active[0] ? 1 : 0) | (active[1] ? 2 : 0) |
                          (active[2] ? 4 : 0) | (active[3] ? 8 : 0);
        const __m256d active_v = _mm256_castsi256_pd(_mm256_set_epi64x(
            (active_mask & 8) ? -1LL : 0LL, (active_mask & 4) ? -1LL : 0LL,
            (active_mask & 2) ? -1LL : 0LL, (active_mask & 1) ? -1LL : 0LL));
        frame_state = _mm256_add_pd(frame_state, _mm256_and_pd(one_dt, active_v));
        double frame_lane[4];
        _mm256_storeu_pd(frame_lane, frame_state);
        double x_old[4], y_old[4], vx_old[4], vy_old[4];
        double nx_lane[4], ny_lane[4];
        _mm256_storeu_pd(x_old, x_state); _mm256_storeu_pd(y_old, y_state);
        _mm256_storeu_pd(vx_old, vx_state); _mm256_storeu_pd(vy_old, vy_state);
        _mm256_storeu_pd(nx_lane, nx_v); _mm256_storeu_pd(ny_lane, ny_v);
        int planet_hits = 0;
        __m256d next_ax_v, next_ay_v;
        gravity_quad_accel_impl(nx_v, ny_v, n_planets, px, py, pr_sq, pm,
                                0.0, 0, close_sq, &planet_hits, &next_ax_v, &next_ay_v);
        const __m256d next_vx_v = _mm256_add_pd(vx_state, _mm256_mul_pd(_mm256_add_pd(ax_state, next_ax_v), dt_half_v));
        const __m256d next_vy_v = _mm256_add_pd(vy_state, _mm256_mul_pd(_mm256_add_pd(ay_state, next_ay_v), dt_half_v));
        int enemy_active[4] = {0, 0, 0, 0};
        int enemy_active_mask = 0;
        for (int lane = 0; lane < 4; ++lane) {
            if (!active[lane]) continue;
            double nx = nx_lane[lane], ny = ny_lane[lane];
            t_frame[lane] = frame_lane[lane];
            if (nx < arena_xmin || nx > arena_xmax || ny < arena_ymin || ny > arena_ymax) {
                active[lane] = 0;
                store_quad_lane_result(&results[lane_angle[lane]], best_sq[lane], best_signed_sq[lane],
                                       best_signed_positive[lane], best_signed_valid[lane], best_target[lane],
                                       best_frame[lane], best_slingshots[lane], max_slingshots[lane]);
                continue;
            }
            if (planet_hits & (1 << lane)) {
                double passed_dot = (nx - ex[best_target[lane]]) * vx_old[lane] + (ny - ey[best_target[lane]]) * vy_old[lane];
                if (best_sq[lane] <= 16.0 && best_slingshots[lane] >= 0) {
                    active[lane] = 0;
                } else if (base_dt > 0.1 && best_sq[lane] <= 225.0 && passed_dot > 0.0 && best_slingshots[lane] >= 0) {
                    active[lane] = 0;
                } else {
                    best_sq[lane] = 1e30;
                    active[lane] = 0;
                }
                store_quad_lane_result(&results[lane_angle[lane]], best_sq[lane], best_signed_sq[lane],
                                       best_signed_positive[lane], best_signed_valid[lane], best_target[lane],
                                       best_frame[lane], best_slingshots[lane], max_slingshots[lane]);
                continue;
            }
            const __m256d src_dx_v = _mm256_sub_pd(nx_v, _mm256_set1_pd(ox));
            const __m256d src_dy_v = _mm256_sub_pd(ny_v, _mm256_set1_pd(oy));
            const __m256d src_d2_v = _mm256_add_pd(_mm256_mul_pd(src_dx_v, src_dx_v), _mm256_mul_pd(src_dy_v, src_dy_v));
            const __m256d returned_v = _mm256_and_pd(_mm256_cmp_pd(left_source_state, zero_v, _CMP_GT_OQ),
                                                       _mm256_cmp_pd(src_d2_v, sixteen_sq, _CMP_LE_OQ));
            const int returned_mask = _mm256_movemask_pd(returned_v);
            if (returned_mask & (1 << lane)) {
                if (best_sq[lane] > 16.0) best_sq[lane] = 1e30;
                active[lane] = 0;
                store_quad_lane_result(&results[lane_angle[lane]], best_sq[lane], best_signed_sq[lane],
                                       best_signed_positive[lane], best_signed_valid[lane], best_target[lane],
                                       best_frame[lane], best_slingshots[lane], max_slingshots[lane]);
                continue;
            }
            enemy_active[lane] = 1;
            enemy_active_mask |= 1 << lane;
        }
        for (int enemy = 0; enemy < n_enemies; ++enemy) {
            const __m256d dx = _mm256_sub_pd(_mm256_loadu_pd(nx_lane), _mm256_set1_pd(ex[enemy]));
            const __m256d dy = _mm256_sub_pd(_mm256_loadu_pd(ny_lane), _mm256_set1_pd(ey[enemy]));
            const __m256d d2 = _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy));
            const __m256d best = _mm256_loadu_pd(best_sq);
            const __m256d eligible = _mm256_cmp_pd(d2, _mm256_add_pd(best, _mm256_set1_pd(3600.0)), _CMP_LE_OQ);
            const __m256d improves = _mm256_cmp_pd(d2, best, _CMP_LT_OQ);
            const __m256d update = _mm256_and_pd(eligible, improves);
            int update_mask = _mm256_movemask_pd(update);
            update_mask &= enemy_active_mask;
            if (update_mask == 0) continue;
            double d2_lane[4];
            _mm256_storeu_pd(d2_lane, d2);
            const __m256d lane_mask = _mm256_castsi256_pd(_mm256_set_epi64x(
                (update_mask & 8) ? -1LL : 0LL, (update_mask & 4) ? -1LL : 0LL,
                (update_mask & 2) ? -1LL : 0LL, (update_mask & 1) ? -1LL : 0LL));
            const __m256d best_frame_v = _mm256_loadu_pd(best_frame);
            _mm256_storeu_pd(best_sq, _mm256_blendv_pd(best, d2, lane_mask));
            _mm256_storeu_pd(best_frame, _mm256_blendv_pd(best_frame_v, _mm256_loadu_pd(t_frame), lane_mask));
            const __m256d signed_cross = _mm256_sub_pd(
                _mm256_mul_pd(_mm256_sub_pd(nx_v, _mm256_loadu_pd(x_old)), dy),
                _mm256_mul_pd(_mm256_sub_pd(ny_v, _mm256_loadu_pd(y_old)), dx));
            signed_sq_state = _mm256_blendv_pd(signed_sq_state, d2, lane_mask);
            const int positive_mask = _mm256_movemask_pd(_mm256_cmp_pd(signed_cross, zero_v, _CMP_GE_OQ));
            for (int lane = 0; lane < 4; ++lane) {
                if (!enemy_active[lane] || !(update_mask & (1 << lane))) continue;
                best_target[lane] = enemy;
                best_signed_sq[lane] = d2_lane[lane];
                best_signed_positive[lane] = (positive_mask & (1 << lane)) != 0;
                best_signed_valid[lane] = 1;
            }
        }
        int state_update_mask = 0;
        const __m256d hit_stop_v = _mm256_and_pd(
            _mm256_cmp_pd(_mm256_loadu_pd(best_sq), sixteen_sq, _CMP_LE_OQ),
            _mm256_cmp_pd(_mm256_loadu_pd(best_frame), frame_state, _CMP_LT_OQ));
        const __m256d horizon_stop_v = _mm256_cmp_pd(frame_state, _mm256_set1_pd(max_frames), _CMP_GE_OQ);
        const int terminal_mask = _mm256_movemask_pd(_mm256_or_pd(hit_stop_v, horizon_stop_v));
        for (int lane = 0; lane < 4; ++lane) {
            if (!enemy_active[lane]) continue;
            if (terminal_mask & (1 << lane)) {
                active[lane] = 0;
                store_quad_lane_result(&results[lane_angle[lane]], best_sq[lane], best_signed_sq[lane],
                                       best_signed_positive[lane], best_signed_valid[lane], best_target[lane],
                                       best_frame[lane], best_slingshots[lane], max_slingshots[lane]);
            } else {
                state_update_mask |= 1 << lane;
            }
        }
        const __m256i mask_bits = _mm256_set_epi64x(
            (state_update_mask & 8) ? -1LL : 0LL, (state_update_mask & 4) ? -1LL : 0LL,
            (state_update_mask & 2) ? -1LL : 0LL, (state_update_mask & 1) ? -1LL : 0LL);
        const __m256d update = _mm256_castsi256_pd(mask_bits);
        const __m256d source_far_v = _mm256_cmp_pd(
            _mm256_add_pd(_mm256_mul_pd(_mm256_sub_pd(nx_v, _mm256_set1_pd(ox)), _mm256_sub_pd(nx_v, _mm256_set1_pd(ox))),
                          _mm256_mul_pd(_mm256_sub_pd(ny_v, _mm256_set1_pd(oy)), _mm256_sub_pd(ny_v, _mm256_set1_pd(oy)))),
            five_sq, _CMP_GT_OQ);
        left_source_state = _mm256_blendv_pd(left_source_state, _mm256_set1_pd(1.0), _mm256_and_pd(update, source_far_v));
        x_state = _mm256_blendv_pd(x_state, nx_v, update);
        y_state = _mm256_blendv_pd(y_state, ny_v, update);
        vx_state = _mm256_blendv_pd(vx_state, next_vx_v, update);
        vy_state = _mm256_blendv_pd(vy_state, next_vy_v, update);
        ax_state = _mm256_blendv_pd(ax_state, next_ax_v, update);
        ay_state = _mm256_blendv_pd(ay_state, next_ay_v, update);

        int need_refill = 0;
        for (int lane = 0; lane < 4; ++lane)
            if (!active[lane] && next_angle < n_angles) need_refill = 1;
        if (need_refill) {
            double x_lane[4], y_lane[4], vx_lane[4], vy_lane[4], ax_lane[4], ay_lane[4];
            _mm256_storeu_pd(x_lane, x_state); _mm256_storeu_pd(y_lane, y_state);
            _mm256_storeu_pd(vx_lane, vx_state); _mm256_storeu_pd(vy_lane, vy_state);
            _mm256_storeu_pd(ax_lane, ax_state); _mm256_storeu_pd(ay_lane, ay_state);
            for (int lane = 0; lane < 4 && next_angle < n_angles; ++lane) {
                if (active[lane]) continue;
                const int index = next_angle++;
                const double rad = angles[index] * (3.14159265358979323846 / 180.0);
                x_lane[lane] = ox; y_lane[lane] = oy;
                vx_lane[lane] = speed * cos(rad); vy_lane[lane] = -speed * sin(rad);
                ax_lane[lane] = initial_ax; ay_lane[lane] = initial_ay;
                lane_angle[lane] = index;
                active[lane] = 1;
                best_sq[lane] = 1e30; best_signed_sq[lane] = 0.0;
                best_signed_positive[lane] = 1; best_signed_valid[lane] = 0;
                best_target[lane] = 0; best_slingshots[lane] = 0; max_slingshots[lane] = 0;
                best_frame[lane] = 1.0; t_frame[lane] = 0.0;
                signed_sq_state = _mm256_blendv_pd(signed_sq_state, zero_v,
                    _mm256_castsi256_pd(_mm256_set_epi64x(lane == 3 ? -1LL : 0LL, lane == 2 ? -1LL : 0LL,
                                                          lane == 1 ? -1LL : 0LL, lane == 0 ? -1LL : 0LL)));
                frame_state = _mm256_blendv_pd(frame_state, zero_v,
                    _mm256_castsi256_pd(_mm256_set_epi64x(lane == 3 ? -1LL : 0LL, lane == 2 ? -1LL : 0LL,
                                                          lane == 1 ? -1LL : 0LL, lane == 0 ? -1LL : 0LL)));
                left_source_state = _mm256_blendv_pd(left_source_state, zero_v,
                    _mm256_castsi256_pd(_mm256_set_epi64x(lane == 3 ? -1LL : 0LL, lane == 2 ? -1LL : 0LL,
                                                          lane == 1 ? -1LL : 0LL, lane == 0 ? -1LL : 0LL)));
                ++g_quad_refill_calls;
            }
            x_state = _mm256_loadu_pd(x_lane); y_state = _mm256_loadu_pd(y_lane);
            vx_state = _mm256_loadu_pd(vx_lane); vy_state = _mm256_loadu_pd(vy_lane);
            ax_state = _mm256_loadu_pd(ax_lane); ay_state = _mm256_loadu_pd(ay_lane);
        }
    }
}
#endif

static unsigned long long g_fused_single_eval_calls = 0;
void reset_fused_single_eval_calls(void) { g_fused_single_eval_calls = 0; }
unsigned long long get_fused_single_eval_calls(void) { return g_fused_single_eval_calls; }

static int fused_single_fp_supported(void) {
    if (fegetround() != FE_TONEAREST) return 0;
#if defined(__i386__) || defined(__x86_64__)
#if defined(__SSE2__)
    const unsigned int mxcsr = _mm_getcsr();
    if ((mxcsr & 0x6000U) != 0U || (mxcsr & 0x1f80U) != 0x1f80U ||
        (mxcsr & 0x8040U) != 0U) return 0;
#endif
#if defined(__GNUC__) || defined(__clang__)
    unsigned short x87_control;
    __asm__ volatile("fnstcw %0" : "=m"(x87_control));
    if ((x87_control & 0x0c00U) != 0U || (x87_control & 0x003fU) != 0x003fU) return 0;
#endif
    return 1;
#else
    return 0;
#endif
}

static int fused_single_scene_supported(
    double ox, double oy, int n_planets, const double* px, const double* py,
    const double* pr, const double* pr_sq, const double* pm,
    int n_enemies, const double* ex, const double* ey, const double* angle,
    double speed, double max_frames
) {
    if (n_planets < 0 || n_planets > 64 || n_enemies < 1 || n_enemies > 64 ||
        !px || !py || !pr || !pr_sq || !pm || !ex || !ey || !angle ||
        !isfinite(ox) || !isfinite(oy) || ox < -500.0 ||
        ox > IDENTICAL_REUSE_X_MAX || oy < -500.0 ||
        oy > IDENTICAL_REUSE_Y_MAX || !isfinite(angle[0]) ||
        angle[0] < -360.0 || angle[0] > 720.0 || !isfinite(speed) ||
        speed <= 0.0 || speed > 50.0 || !isfinite(max_frames) ||
        max_frames <= 0.0 || max_frames > 1998.0 || !fused_single_fp_supported())
        return 0;

    for (int i = 0; i < n_planets; ++i) {
        if (!isfinite(px[i]) || px[i] < -500.0 || px[i] > IDENTICAL_REUSE_X_MAX ||
            !isfinite(py[i]) || py[i] < -500.0 || py[i] > IDENTICAL_REUSE_Y_MAX ||
            !isfinite(pr[i]) || pr[i] <= 0.0 || pr[i] > 500.0 ||
            !isfinite(pr_sq[i]) || pr_sq[i] <= 0.0 || pr_sq[i] != pr[i] * pr[i] ||
            !isfinite(pm[i]) || pm[i] <= 0.0 || pm[i] > 1e12)
            return 0;
    }
    for (int i = 0; i < n_enemies; ++i) {
        if (!isfinite(ex[i]) || ex[i] < -500.0 || ex[i] > IDENTICAL_REUSE_X_MAX ||
            !isfinite(ey[i]) || ey[i] < -500.0 || ey[i] > IDENTICAL_REUSE_Y_MAX)
            return 0;
    }
    return 1;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#elif defined(__i386__) || defined(__x86_64__)
__attribute__((target("no-fma")))
#endif
static int fused_single_planet_accel(
    double x, double y, int n_planets, int n_pad,
    const double* px, const double* py, const double* pr_sq, const double* pm,
    int check_collision, double* out_ax, double* out_ay
) {
    *out_ax = 0.0;
    *out_ay = 0.0;
    int i = 0;
#if defined(__SSE2__)
    const __m128d x_v = _mm_set1_pd(x);
    const __m128d y_v = _mm_set1_pd(y);
    const __m128d floor_v = _mm_set1_pd(1e-6);
    __m128d accel_v = _mm_setzero_pd();
    for (; i + 1 < n_pad; i += 2) {
        const __m128d dx_v = _mm_sub_pd(_mm_loadu_pd(px + i), x_v);
        const __m128d dy_v = _mm_sub_pd(_mm_loadu_pd(py + i), y_v);
        const __m128d raw_d2_v = _mm_add_pd(_mm_mul_pd(dx_v, dx_v), _mm_mul_pd(dy_v, dy_v));
        if (check_collision) {
            const __m128i real_planet_bits = _mm_set_epi64x(
                i + 1 < n_planets ? -1LL : 0LL,
                i < n_planets ? -1LL : 0LL);
            const __m128d real_planet_mask = _mm_castsi128_pd(real_planet_bits);
            const __m128d collision_mask = _mm_and_pd(
                _mm_cmple_pd(raw_d2_v, _mm_loadu_pd(pr_sq + i)),
                real_planet_mask);
            if (_mm_movemask_pd(collision_mask) != 0) return 1;
        }
        const __m128d d2_v = _mm_max_pd(raw_d2_v, floor_v);
        const __m128d inv_v = _mm_div_pd(_mm_set1_pd(1.0), _mm_sqrt_pd(d2_v));
        __m128d f_v = _mm_mul_pd(_mm_loadu_pd(pm + i), inv_v);
        f_v = _mm_mul_pd(f_v, inv_v);
        f_v = _mm_mul_pd(f_v, inv_v);
        const __m128d ax_terms = _mm_mul_pd(dx_v, f_v);
        const __m128d ay_terms = _mm_mul_pd(dy_v, f_v);
        const __m128d planet0_v = _mm_unpacklo_pd(ax_terms, ay_terms);
        const __m128d planet1_v = _mm_unpackhi_pd(ax_terms, ay_terms);
        accel_v = _mm_add_pd(accel_v, planet0_v);
        accel_v = _mm_add_pd(accel_v, planet1_v);
    }
    *out_ax = _mm_cvtsd_f64(accel_v);
    *out_ay = _mm_cvtsd_f64(_mm_unpackhi_pd(accel_v, accel_v));
#endif
    for (; i < n_pad; ++i) {
        const double dx = px[i] - x, dy = py[i] - y;
        const double d2 = dx * dx + dy * dy;
        if (check_collision && i < n_planets && d2 <= pr_sq[i]) return 1;
        const double floor_d2 = d2 > 1e-6 ? d2 : 1e-6;
        const double inv_d = 1.0 / sqrt(floor_d2);
        double factor = pm[i] * inv_d;
        factor *= inv_d;
        factor *= inv_d;
        *out_ax += dx * factor;
        *out_ay += dy * factor;
    }
    return 0;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#elif defined(__i386__) || defined(__x86_64__)
__attribute__((target("no-fma")))
#endif
static void eval_informed_fused_single_dt004(
    double ox, double oy, int n_planets,
    const double* px, const double* py, const double* pr_sq,
    const double* pm, int n_enemies, const double* ex, const double* ey,
    double angle, double speed, double max_frames, EvalResult* result
) {
    ++g_fused_single_eval_calls;
    double arena_xmin = -500.0, arena_ymin = -500.0;
    double arena_xmax = sqrt(2000000.0 * 16.0 / 9.0) + 500.0;
    double arena_ymax = sqrt(2000000.0 * 9.0 / 16.0) + 500.0;
    for (int i = 0; i < n_planets; ++i) {
        arena_xmin = fmin(arena_xmin, px[i] - 500.0);
        arena_xmax = fmax(arena_xmax, px[i] + 500.0);
        arena_ymin = fmin(arena_ymin, py[i] - 500.0);
        arena_ymax = fmax(arena_ymax, py[i] + 500.0);
    }
    for (int i = 0; i < n_enemies; ++i) {
        arena_xmin = fmin(arena_xmin, ex[i] - 500.0);
        arena_xmax = fmax(arena_xmax, ex[i] + 500.0);
        arena_ymin = fmin(arena_ymin, ey[i] - 500.0);
        arena_ymax = fmax(arena_ymax, ey[i] + 500.0);
    }

    double l_px[64] = {0.0}, l_py[64] = {0.0}, l_pm[64] = {0.0};
    double l_pr_sq[64] = {0.0};
    const int n_pad = (n_planets + 3) & ~3;
    for (int i = 0; i < n_planets; ++i) {
        l_px[i] = px[i];
        l_py[i] = py[i];
        l_pr_sq[i] = pr_sq[i];
        l_pm[i] = pm[i];
    }

    const double rad = angle * (3.14159265358979323846 / 180.0);
    double vx = speed * cos(rad), vy = -speed * sin(rad);
    double x = ox, y = oy, ax, ay;
    (void)fused_single_planet_accel(x, y, n_planets, n_pad, l_px, l_py,
                                    l_pr_sq, l_pm, 0, &ax, &ay);

    double best_sq = 1e30, best_signed_sq = 0.0;
    int best_signed_positive = 1, best_signed_valid = 0, best_target = 0;
    double best_frame = 1.0;
    int left_source = 0;
    double t_frame = 0.0;
    while (t_frame < max_frames) {
        const double dt = 0.04;
        const double dt_half = 0.5 * dt;
        const double dt_sq_half = 0.5 * dt * dt;
        const double nx = x + vx * dt + ax * dt_sq_half;
        const double ny = y + vy * dt + ay * dt_sq_half;
        if (nx < arena_xmin || nx > arena_xmax || ny < arena_ymin || ny > arena_ymax) break;

        const double sdx = nx - x, sdy = ny - y;
        t_frame += dt;
        double nax = 0.0, nay = 0.0;
        if (fused_single_planet_accel(nx, ny, n_planets, n_pad, l_px, l_py,
                                      l_pr_sq, l_pm, 1, &nax, &nay)) {
            if (best_sq > 16.0) best_sq = 1e30;
            break;
        }

        const double src_dx = nx - ox, src_dy = ny - oy;
        const double src_d2 = src_dx * src_dx + src_dy * src_dy;
        if (left_source && src_d2 <= 16.0) {
            if (best_sq > 16.0) best_sq = 1e30;
            break;
        }
        if (src_d2 > 25.0) left_source = 1;

        for (int e = 0; e < n_enemies; ++e) {
            const double dx = nx - ex[e], dy = ny - ey[e];
            const double d2 = dx * dx + dy * dy;
            if (d2 > best_sq + 3600.0) continue;
            if (d2 < best_sq) {
                best_sq = d2;
                best_target = e;
                best_frame = t_frame;
                best_signed_sq = d2;
                best_signed_positive = (sdx * dy - sdy * dx) >= 0.0;
                best_signed_valid = 1;
            }
        }
        if (best_sq <= 16.0 && best_frame < t_frame) break;

        const double nvx = vx + (ax + nax) * dt_half;
        const double nvy = vy + (ay + nay) * dt_half;
        x = nx; y = ny;
        vx = nvx; vy = nvy;
        ax = nax; ay = nay;
    }

    result->miss = best_sq < 1e29 ? sqrt(best_sq) : 1e30;
    if (!best_signed_valid) result->signed_miss = 1e30;
    else {
        const double signed_distance = best_sq == best_signed_sq && best_sq < 1e29
            ? result->miss : sqrt(best_signed_sq);
        result->signed_miss = best_signed_positive ? signed_distance : -signed_distance;
    }
    result->confidence = 1.0;
    result->flight_frames = best_frame;
    result->target_index = best_target;
    result->slingshots = 0;
    result->max_slingshots = 0;
}

void eval_informed_batch(
    double ox, double oy, int n_planets, const double* px, const double* py,
    const double* pr, const double* pr_sq, const double* pm, int n_enemies,
    const double* ex, const double* ey, int focus_target, int n_angles,
    const double* angles, double speed, double base_dt, double max_frames,
    int min_slingshots, int use_grid, EvalResult* results
) {
    if (n_planets >= 0 && n_planets <= 64 && n_enemies >= 1 && n_enemies <= 64 &&
        px && py && pr && pr_sq && pm && ex && ey && angles && results &&
        n_angles == 2 && focus_target == -1 && min_slingshots == 0 && use_grid == 0 &&
        base_dt == 0.04 && isfinite(ox) && isfinite(oy) &&
        isfinite(speed) && speed > 0.0 && speed <= 50.0 &&
        isfinite(max_frames) && max_frames > 0.0 && max_frames <= 1998.0 &&
        ox >= -500.0 && ox <= IDENTICAL_REUSE_X_MAX && oy >= -500.0 && oy <= IDENTICAL_REUSE_Y_MAX &&
        memcmp(angles, angles + 1, sizeof(double)) == 0 &&
        isfinite(angles[0]) && isfinite(angles[1])) {
        int supported_scene = 1;
        for (int i = 0; i < n_planets; ++i) {
            supported_scene &= isfinite(px[i]) && px[i] >= -500.0 && px[i] <= IDENTICAL_REUSE_X_MAX &&
                               isfinite(py[i]) && py[i] >= -500.0 && py[i] <= IDENTICAL_REUSE_Y_MAX &&
                               isfinite(pr[i]) && pr[i] > 0.0 && pr[i] <= 500.0 &&
                               isfinite(pr_sq[i]) && pr_sq[i] == pr[i] * pr[i] &&
                               isfinite(pm[i]) && pm[i] > 0.0;
        }
        for (int i = 0; i < n_enemies; ++i) {
            supported_scene &= isfinite(ex[i]) && ex[i] >= -500.0 && ex[i] <= IDENTICAL_REUSE_X_MAX &&
                               isfinite(ey[i]) && ey[i] >= -500.0 && ey[i] <= IDENTICAL_REUSE_Y_MAX;
        }
        if (supported_scene) {
            EvalResult first;
            if (focus_target == -1 && fused_single_scene_supported(
                    ox, oy, n_planets, px, py, pr, pr_sq, pm,
                    n_enemies, ex, ey, angles, speed, max_frames)) {
                eval_informed_fused_single_dt004(
                    ox, oy, n_planets, px, py, pr_sq, pm, n_enemies,
                    ex, ey, angles[0], speed, max_frames, &first);
            } else {
                eval_informed_scalar(ox, oy, n_planets, px, py, pr, pr_sq, pm,
                                     n_enemies, ex, ey, focus_target, 1, angles,
                                     speed, base_dt, max_frames, min_slingshots,
                                     use_grid, &first);
            }
            memcpy(results, &first, sizeof(first));
            memcpy(results + 1, &first, sizeof(first));
            ++g_identical_angle_reuse_calls;
            return;
        }
    }
    if (n_angles == 1 && base_dt == 0.04 && min_slingshots == 0 &&
        use_grid == 0 && (focus_target == -1 || (focus_target >= 0 && focus_target < n_enemies)) && results &&
        fused_single_scene_supported(ox, oy, n_planets, px, py, pr, pr_sq, pm,
                                     n_enemies, ex, ey, angles, speed, max_frames)) {
        eval_informed_fused_single_dt004(ox, oy, n_planets, px, py, pr_sq,
                                         pm, n_enemies, ex, ey, angles[0], speed,
                                         max_frames, results);
        return;
    }
#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
    if (min_slingshots >= 0 && use_grid == 1 &&
        (base_dt == 0.25 || base_dt == 0.50 || base_dt == 1.0) && n_angles >= 8 &&
        informed_grid_avx512_supported()) {
        ensure_informed_grid(n_planets, px, py, pr, pm);
        eval_informed_grid_octet(ox, oy, n_planets, px, py, pr, pr_sq, pm,
                                 n_enemies, ex, ey, n_angles, angles, speed,
                                 base_dt, max_frames, min_slingshots, results);
        return;
    }
#endif
        if (min_slingshots == 0 && use_grid == 0 &&
            (base_dt < 0.2 || base_dt == 0.25)) {
        int i = 0;
#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
        if (gravity_octet_uses_avx512() && n_angles >= 5 && max_frames > 0.0) {
            if (base_dt == 0.04) {
                eval_informed_octet_dt004(ox, oy, n_planets, px, py, pr, pr_sq, pm,
                                          n_enemies, ex, ey, angles, speed,
                                          max_frames, n_angles, results);
            } else {
                eval_informed_octet(ox, oy, n_planets, px, py, pr, pr_sq, pm,
                                    n_enemies, ex, ey, angles, speed, base_dt,
                                    max_frames, n_angles, results);
            }
            return;
        }
        if (base_dt < 0.2 && gravity_quad_uses_avx2() && n_angles >= 4) {
            for (; i + 3 < n_angles; i += 4)
                eval_informed_quad(ox, oy, n_planets, px, py, pr, pr_sq, pm, n_enemies,
                                   ex, ey, 4, angles + i, speed, base_dt, max_frames, results + i);
        }
#endif
#if defined(__SSE2__)
        if (base_dt < 0.2 && gravity_pair_uses_sse2()) {
            for (; i + 1 < n_angles; i += 2)
                eval_informed_pair(ox, oy, n_planets, px, py, pr, pr_sq, pm, n_enemies, ex, ey, speed, base_dt, max_frames, angles + i, results + i);
        }
#endif
        if (i < n_angles)
            eval_informed_scalar(ox, oy, n_planets, px, py, pr, pr_sq, pm, n_enemies, ex, ey, focus_target, n_angles - i, angles + i, speed, base_dt, max_frames, min_slingshots, use_grid, results + i);
        return;
    }
    eval_informed_scalar(ox, oy, n_planets, px, py, pr, pr_sq, pm, n_enemies, ex, ey, focus_target, n_angles, angles, speed, base_dt, max_frames, min_slingshots, use_grid, results);
}

void eval_informed_multi_dt004(
    double ox, double oy, int n_planets, const double* px, const double* py,
    const double* pr, const double* pr_sq, const double* pm, int n_enemies,
    const double* ex, const double* ey, int n_items,
    const double* angles, const double* speeds, const double* horizons,
    int min_slingshots, EvalResult* results
) {
#if (defined(__i386__) || defined(__x86_64__)) && (defined(__GNUC__) || defined(__clang__))
    if (min_slingshots == 0 && n_items >= 4 && gravity_octet_uses_avx512()) {
        eval_informed_octet_core(ox, oy, n_planets, px, py, pr, pr_sq, pm,
                                 n_enemies, ex, ey, angles, speeds[0], speeds, 0.04,
                                 horizons[0], horizons, n_items, results);
        return;
    }
#endif
    for (int i = 0; i < n_items; ++i) {
        double a = angles[i];
        double s = speeds[i];
        double h = horizons[i];
        if (min_slingshots == 0 &&
            fused_single_scene_supported(ox, oy, n_planets, px, py, pr, pr_sq, pm,
                                         n_enemies, ex, ey, &a, s, h)) {
            eval_informed_fused_single_dt004(ox, oy, n_planets, px, py, pr_sq,
                                             pm, n_enemies, ex, ey, a, s, h, results + i);
        } else {
            eval_informed_scalar(ox, oy, n_planets, px, py, pr, pr_sq, pm,
                                 n_enemies, ex, ey, -1, 1, &a, s, 0.04, h,
                                 min_slingshots, 0, results + i);
        }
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

    /* Index 50x50 cells covering xi in [-12..51], yi in [-12..35] */
    int bucket_head[64 * 48];
    int bucket_next[2048];
    for (int i = 0; i < 64 * 48; ++i) bucket_head[i] = -1;
    int nc = n_cells > 2048 ? 2048 : n_cells;
    for (int i = 0; i < nc; ++i) {
        int bxi = cell_xi[i] + 12;
        int byi = cell_yi[i] + 12;
        if (bxi >= 0 && bxi < 64 && byi >= 0 && byi < 48) {
            int b = byi * 64 + bxi;
            bucket_next[i] = bucket_head[b];
            bucket_head[b] = i;
        }
    }

    double base_conf = 0.024 * n_planets;
    if (base_conf > 0.55) base_conf = 0.55;
    double conf_scale = 1.0 - base_conf;
    double inv_cell_sq = 1.0 / (85.0 * 85.0);

    for (int gy = 0; gy < HID_GH; ++gy) {
        double qy = HID_YMIN + (gy + 0.5) * 20.0;
        int cy_i = (int)floor(qy / 50.0);
        int row = gy * HID_GW;
        for (int gx = 0; gx < HID_GW; ++gx) {
            double qx = HID_XMIN + (gx + 0.5) * 20.0;
            int cx_i = (int)floor(qx / 50.0);
            double wx = 0.0, wy = 0.0, wt = 0.0, cov = 0.0;

            for (int xi = cx_i - 2; xi <= cx_i + 2; ++xi) {
                int bxi = xi + 12;
                if (bxi < 0 || bxi >= 64) continue;
                for (int yi = cy_i - 2; yi <= cy_i + 2; ++yi) {
                    int byi = yi + 12;
                    if (byi < 0 || byi >= 48) continue;
                    int idx = bucket_head[byi * 64 + bxi];
                    while (idx != -1) {
                        double d2 = (qx - cell_cx[idx])*(qx - cell_cx[idx]) + (qy - cell_cy[idx])*(qy - cell_cy[idx]);
                        double kernel = 1.0 / (1.0 + 2.0 * d2 * inv_cell_sq);
                        double w = kernel * cell_rel[idx];
                        wx += cell_rx[idx] * w;
                        wy += cell_ry[idx] * w;
                        wt += kernel;
                        double cnt_f = cell_cnt[idx] / 4.0;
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
            planet_accel_radii(qx, qy, n_pad, l_px, l_py, l_pr_sq, l_pm, &pax, &pay);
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

static inline void sample_hidden_grid(double x, double y, const double* base_conf,
                                      double* ax, double* ay, double* conf) {
    double ux = (x - HID_XMIN) * HID_INV - 0.5;
    double uy = (y - HID_YMIN) * HID_INV - 0.5;
    int gx = (int)floor(ux), gy = (int)floor(uy);
    if (gx < 0) { gx = 0; ux = 0.0; }
    if (gy < 0) { gy = 0; uy = 0.0; }
    if (gx >= HID_GW - 1) { gx = HID_GW - 2; ux = (double)gx; }
    if (gy >= HID_GH - 1) { gy = HID_GH - 2; uy = (double)gy; }
    double fx = ux - gx, fy = uy - gy;
    double weights[4] = {(1.0-fx)*(1.0-fy), fx*(1.0-fy), (1.0-fx)*fy, fx*fy};
    int indices[4] = {gy*HID_GW+gx, gy*HID_GW+gx+1, (gy+1)*HID_GW+gx, (gy+1)*HID_GW+gx+1};
    double total = 0.0, sx = 0.0, sy = 0.0, sc = 0.0;
    for (int k = 0; k < 4; ++k) {
        double coverage = g_hid_cov[indices[k]];
        if (coverage < 0.05) coverage = 0.05;
        double w = weights[k] * coverage;
        sx += w * g_hid_tax[indices[k]];
        sy += w * g_hid_tay[indices[k]];
        sc += weights[k] * g_hid_conf[indices[k]];
        total += w;
    }
    if (total > 1e-9) { *ax = sx / total; *ay = sy / total; }
    else { *ax = 0.0; *ay = 0.0; }
    *conf = sc;
    (void)base_conf;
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
    double arena_xmin = -500.0, arena_ymin = -500.0;
    double arena_xmax = sqrt(2000000.0 * 16.0 / 9.0) + 500.0;
    double arena_ymax = sqrt(2000000.0 * 9.0 / 16.0) + 500.0;
    for (int i = 0; i < n_planets; ++i) {
        arena_xmin = fmin(arena_xmin, px[i] - 500.0);
        arena_xmax = fmax(arena_xmax, px[i] + 500.0);
        arena_ymin = fmin(arena_ymin, py[i] - 500.0);
        arena_ymax = fmax(arena_ymax, py[i] + 500.0);
    }
    for (int i = 0; i < n_enemies; ++i) {
        arena_xmin = fmin(arena_xmin, ex[i] - 500.0);
        arena_xmax = fmax(arena_xmax, ex[i] + 500.0);
        arena_ymin = fmin(arena_ymin, ey[i] - 500.0);
        arena_ymax = fmax(arena_ymax, ey[i] + 500.0);
    }
    __attribute__((aligned(32))) double l_px[64] = {0};
    __attribute__((aligned(32))) double l_py[64] = {0};
    __attribute__((aligned(32))) double l_pr_sq[64] = {0};
    double l_pr[64] = {0};
    __attribute__((aligned(32))) double l_pm[64] = {0};
    __attribute__((aligned(32))) double flyby_r_sq[64] = {0};
    int n_pad = (n_planets + 3) & ~3;
    for (int i = 0; i < n_planets; ++i) {
        l_px[i] = px[i];
        l_py[i] = py[i];
        l_pr_sq[i] = pr_sq[i];
        l_pm[i] = pm[i];
        double pr_i = sqrt(pr_sq[i]);
        l_pr[i] = pr_i;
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

        double ax = 0.0, ay = 0.0, c = base_conf;
        if (x >= HID_XMIN && x < HID_XMIN + HID_GW * 20.0 && y >= HID_YMIN && y < HID_YMIN + HID_GH * 20.0) {
            int gx0 = (int)floor((x - HID_XMIN) * HID_INV);
            int gy0 = (int)floor((y - HID_YMIN) * HID_INV);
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
                    double pax = 0.0, pay = 0.0;
                    planet_accel_radii(x, y, n_pad, l_px, l_py, l_pr_sq, l_pm, &pax, &pay);
                    ax += pax; ay += pay;
                } else {
                    sample_hidden_grid(x, y, &base_conf, &ax, &ay, &c);
                }
            } else {
                sample_hidden_grid(x, y, &base_conf, &ax, &ay, &c);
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
        double min_planet_clearance = 1e30;
        double conf_total = 0.0;
        int best_target = 0;
        int best_step = 1;
        int best_slingshots = 0;

        for (int s = 0; s < max_steps; ++s) {
            conf_total += c;
            double nx = x + vx * dt + ax * dt_sq_half;
            double ny = y + vy * dt + ay * dt_sq_half;
            if (dt <= 0.1) for (int p = 0; p < n_planets; ++p) {
                double pdx = nx - l_px[p], pdy = ny - l_py[p];
                double clearance = sqrt(pdx*pdx + pdy*pdy) - l_pr[p];
                if (clearance < min_planet_clearance) min_planet_clearance = clearance;
            }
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
                    d_obs_sq = closest_segment_sq(x, y, sdx, sdy, seg_sq, obx[o], oby[o], NULL, NULL);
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
            if (!hit_obs) {
                for (int p = 0; p < n_planets; ++p) {
                    double d_planet_sq;
                    if (seg_sq == 0.0) {
                        d_planet_sq = (nx-l_px[p])*(nx-l_px[p]) + (ny-l_py[p])*(ny-l_py[p]);
                    } else {
                        d_planet_sq = closest_segment_sq(x, y, sdx, sdy, seg_sq, l_px[p], l_py[p], NULL, NULL);
                    }
                    if (d_planet_sq <= l_pr_sq[p]) {
                        double src_to_planet = (ox-l_px[p])*(ox-l_px[p]) + (oy-l_py[p])*(oy-l_py[p]);
                        if (src_to_planet > l_pr_sq[p] + 0.5 || d_planet_sq < src_to_planet - 4.0) {
                            hit_obs = 1;
                            break;
                        }
                    }
                }
            }
            if (hit_obs) {
                double passed_dot = (nx - ex[best_target]) * vx + (ny - ey[best_target]) * vy;
                if (best_sq <= 16.0 && best_slingshots >= min_slingshots) break;
                if (best_sq <= 225.0 && passed_dot > 0.0 && best_slingshots >= min_slingshots) {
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
                    double r0x = x - l_px[i], r0y = y - l_py[i];
                    double segment_sq = sdx*sdx + sdy*sdy;
                    double fraction = segment_sq > 0.0 ? -((x - l_px[i]) * sdx + (y - l_py[i]) * sdy) / segment_sq : 1.0;
                    fraction = fmin(1.0, fmax(0.0, fraction));
                    double rx = x + fraction * sdx - l_px[i], ry = y + fraction * sdy - l_py[i];
                    double closest_d2 = rx*rx + ry*ry;
                    if (closest_d2 <= flyby_r_sq[i] && closest_d2 > l_pr_sq[i]) {
                        if (update_slingshots(r0x, r0y, nx - l_px[i], ny - l_py[i], sdx, sdy,
                                              d2, dx, dy, l_pm[i], vx, vy, dt, v_sq,
                                              &swept[i], &bent[i], &approached[i])) {
                            completed[i] = 1;
                            slingshots++;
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
                        d2 = closest_segment_sq(x, y, sdx, sdy, seg_sq, ex[e], ey[e], NULL, NULL);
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
                    if ((exact && dt == 0.04) || abs_ex > 60.0 + abs_dx || abs_ey > 60.0 + abs_dy || seg_sq == 0.0) {
                        px_e = diff_x;
                        py_e = diff_y;
                        d2 = diff_x*diff_x + diff_y*diff_y;
                    } else {
                        d2 = closest_segment_sq(x, y, sdx, sdy, seg_sq, ex[e], ey[e], &px_e, &py_e);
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
            double nax = 0.0, nay = 0.0;
            if (nx >= HID_XMIN && nx < HID_XMIN + HID_GW * 20.0 && ny >= HID_YMIN && ny < HID_YMIN + HID_GH * 20.0) {
                int gxn = (int)floor((nx - HID_XMIN) * HID_INV);
                int gyn = (int)floor((ny - HID_YMIN) * HID_INV);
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
                        double pax = 0.0, pay = 0.0;
                        planet_accel_radii(nx, ny, n_pad, l_px, l_py, l_pr_sq, l_pm, &pax, &pay);
                        nax += pax; nay += pay;
                    } else {
                        sample_hidden_grid(nx, ny, &base_conf, &nax, &nay, &c);
                    }
                } else {
                    sample_hidden_grid(nx, ny, &base_conf, &nax, &nay, &c);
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
            if (x < arena_xmin || x > arena_xmax || y < arena_ymin || y > arena_ymax) break;
        }

        results[a].miss = best_sq < 1e29 ? sqrt(best_sq) : 1e30;
        results[a].signed_miss = best_signed;
        results[a].confidence = best_sq < 1e29 ? best_conf : 0.0;
        results[a].flight_frames = best_step * dt;
        results[a].min_planet_clearance = min_planet_clearance;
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
        ("min_planet_clearance", ctypes.c_double),
        ("target_index", ctypes.c_int),
        ("slingshots", ctypes.c_int),
        ("max_slingshots", ctypes.c_int),
    ]


def _load_fastsim() -> ctypes.CDLL | None:
    """Compile or load cached C batch trajectory library; return None if no C compiler is available."""
    compiler_flags = ("-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-lm")
    digest = hashlib.sha256((_C_SOURCE + "\0" + "\0".join(compiler_flags)).encode("utf-8")).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir())
    so_path = cache_dir / f"nwbot_fastsim_{digest}.so"
    if not so_path.is_file():
        lock_file = None
        try:
            import fcntl
            lock_path = cache_dir / f"nwbot_fastsim_{digest}.lock"
            lock_file = open(lock_path, "wb")
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        except Exception:
            lock_file = None
        try:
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
                        [compiler, "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(c_path), "-o", str(tmp_so), "-lm"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=30,
                    )
                    if res.returncode != 0:
                        subprocess.run(
                            [compiler, "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(c_path), "-o", str(tmp_so), "-lm"],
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
        finally:
            if lock_file is not None:
                lock_file.close()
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
        c_xi = I_NC(*(math.floor(c[0] / 50.0) for c in cell_list))
        c_yi = I_NC(*(math.floor(c[1] / 50.0) for c in cell_list))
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


def _wire_angle_4dp(angle: float) -> float:
    rounded = float(f"{angle % 360.0:.4f}")
    return 0.0 if rounded >= 360.0 else rounded


def _verify_hidden_wire_window(
    finalists: tuple[EvaluationInput, ...],
    evaluator: Callable[[EvaluationInput], EvaluationResult],
) -> tuple[EvaluationInput, EvaluationResult] | None:
    if any(candidate.min_slingshots > 0 for candidate in finalists):
        return None
    for candidate in finalists[:6]:
        wire_angle = _wire_angle_4dp(candidate.angle)
        wire_candidate = EvaluationInput(
            wire_angle, candidate.speed, candidate.target, candidate.min_slingshots,
            candidate.horizon_frames,
        )
        center = evaluator(wire_candidate)
        if not math.isfinite(center.miss) or center.miss > PLAYER_RADIUS or center.target != candidate.target:
            continue
        neighbors_hit = True
        for offset in (-0.004, 0.004):
            neighbor = EvaluationInput(
                (wire_angle + offset) % 360.0, candidate.speed, candidate.target,
                candidate.min_slingshots, candidate.horizon_frames,
            )
            result = evaluator(neighbor)
            if (
                not math.isfinite(result.miss)
                or result.miss > PLAYER_RADIUS + 0.25
                or result.target != candidate.target
            ):
                neighbors_hit = False
        if neighbors_hit:
            return wire_candidate, center
    return None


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
        n_sub = max(1, min(8, math.ceil(math.sqrt(v_sq) / 3.0)))
        dt_sub = 1.0 / n_sub
        for sub in range(n_sub):
          q0 = Point(p0.x + sdx * sub * dt_sub, p0.y + sdy * sub * dt_sub)
          q1 = Point(p0.x + sdx * (sub + 1) * dt_sub, p0.y + sdy * (sub + 1) * dt_sub)
          sub_dx, sub_dy = q1.x - q0.x, q1.y - q0.y
          v_sub_sq = sub_dx * sub_dx + sub_dy * sub_dy
          if v_sub_sq <= 1e-12:
              continue
          for i, (px, py, _, pr_sq, fly_sq, pm) in enumerate(pt_data):
            if completed[i]:
                continue
            dx = px - q1.x
            dy = py - q1.y
            d2 = dx * dx + dy * dy
            projection = ((px - q0.x) * sub_dx + (py - q0.y) * sub_dy) / v_sub_sq
            fraction = 0.0 if projection <= 0.0 else (1.0 if projection >= 1.0 else projection)
            rx = q0.x + fraction * sub_dx - px
            ry = q0.y + fraction * sub_dy - py
            closest_sq = rx * rx + ry * ry
            if pr_sq < closest_sq <= fly_sq:
                r0x, r0y = q0.x - px, q0.y - py
                radial_start = r0x * sub_dx + r0y * sub_dy
                radial_end = -dx * sub_dx - dy * sub_dy
                radial_dot = radial_end
                if radial_start < 0.0 or radial_end < 0.0:
                    approached[i] = True
                if approached[i]:
                    swept[i] += abs(math.atan2(r0x * (-dy) - r0y * (-dx), r0x * (-dx) + r0y * (-dy)))
                    inv_d = 1.0 / math.sqrt(d2)
                    f = pm * inv_d * inv_d * inv_d
                    pax, pay = dx * f * dt_sub, dy * f * dt_sub
                    d_psi = abs(sub_dx * pay - sub_dy * pax) / v_sub_sq
                    bent[i] += d_psi
                    if (swept[i] >= SLINGSHOT_MIN_SWEEP and bent[i] >= SLINGSHOT_MIN_BEND and radial_dot > 0.0) or (
                        swept[i] >= SLINGSHOT_DEEP_SWEEP and bent[i] >= SLINGSHOT_DEEP_BEND
                    ):
                        completed[i] = True
                        slingshots += 1
    return slingshots


def _direct_target(context: AimContext) -> tuple[Point, float]:
    target = min(context.enemies, key=lambda enemy: math.hypot(enemy.x - context.origin.x, enemy.y - context.origin.y))
    angle = math.degrees(math.atan2(context.origin.y - target.y, target.x - context.origin.x))
    return target, angle


def _available_speeds(energy: float) -> tuple[float, ...]:
    return tuple(speed for speed in (*SHOT_SPEEDS, 25.0) if speed + ENERGY_RESERVE <= energy)


_HIDDEN_RISK_CACHE: tuple[int, int, int, int, int, float, float, float] | None = None


def _hidden_physics_risk(gravity: GravityField, speed: float, confidence: float, flight_frames: float,
                         min_slingshots: int, energy: float) -> tuple[float, float, float]:
    global _HIDDEN_RISK_CACHE
    cache_key = (id(gravity), gravity.planet_version, gravity.paths_seen, gravity.samples, len(gravity.cells))
    if _HIDDEN_RISK_CACHE is not None and _HIDDEN_RISK_CACHE[:5] == cache_key:
        density, mean_r, mean_m = _HIDDEN_RISK_CACHE[5], _HIDDEN_RISK_CACHE[6], _HIDDEN_RISK_CACHE[7]
    else:
        regions = gravity.planet_regions()
        mapped = sum(min(1.0, 0.65*r.hits + 0.25*r.supporting_paths + 0.10*r.ray_intersections) for r in regions)
        density = max(0.0, 24.0-mapped) / (BATTLEFIELD_W*BATTLEFIELD_H)
        mean_r = (
            sum(r.radius for r in regions) / len(regions)
            if len(regions) >= 2
            else (30.0 + sum(r.radius for r in regions)) / (1.0 + len(regions))
        )
        mean_m = (
            sum(r.mass for r in regions) / len(regions)
            if len(regions) >= 2
            else (2700.0 + sum(r.mass for r in regions)) / (1.0 + len(regions))
        )
        _HIDDEN_RISK_CACHE = (*cache_key, density, mean_r, mean_m)
    r_cap = mean_r * math.sqrt(1.0 + 2.0*mean_m/(mean_r*speed*speed))
    hazard = 2.0*r_cap*(1.0-confidence)*speed*flight_frames*density
    survival = math.exp(-hazard)
    sigma = (1.0-confidence)*(16.0*(18.0/max(10.0,speed)) +
        (min(28.0,(flight_frames/25.0)**2)*(15.0/(speed+15.0)) if min_slingshots == 0 else 0.0))
    energy_risk = (speed/max(energy,speed))*(1.0-survival)*14.0 if min_slingshots == 0 else 0.0
    return hazard, survival, sigma + 14.0*hazard + energy_risk


def _filter_blocked_angles(
    angles: tuple[float, ...],
    speed: float,
    crashed_angles: tuple[tuple[float, float], ...],
) -> tuple[float, ...]:
    blocked = tuple(angle for crashed_speed, angle in crashed_angles if abs(crashed_speed - speed) < 0.1)
    return tuple(
        angle
        for angle in angles
        if not any(abs((angle - blocked_angle + 180.0) % 360.0 - 180.0) <= 1.4 + 1e-9 for blocked_angle in blocked)
    )


def _select_secant_bracket(
    samples: tuple[tuple[float, float | None], ...],
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Choose the adjacent eligible opposite-sign pair with the smallest total miss."""
    ordered = sorted(samples, key=lambda sample: sample[0])
    candidates = [
        (left, right)
        for left, right in zip(ordered, ordered[1:])
        if left[1] is not None
        and right[1] is not None
        and math.isfinite(left[0])
        and math.isfinite(left[1])
        and math.isfinite(right[0])
        and math.isfinite(right[1])
        and left[1] * right[1] < 0.0
    ]
    return min(candidates, key=lambda pair: abs(pair[0][1]) + abs(pair[1][1])) if candidates else None


def _secant_proposal(
    bracket: tuple[tuple[float, float], tuple[float, float]],
) -> float:
    """Return an interior false-position angle, falling back to the bracket midpoint."""
    (left_angle, left_miss), (right_angle, right_miss) = bracket
    secant = left_angle - left_miss * (right_angle - left_angle) / (right_miss - left_miss)
    return secant if left_angle < secant < right_angle else (left_angle + right_angle) * 0.5


def _secant_retry_angles(
    bracket: tuple[tuple[float, float], tuple[float, float]],
    evaluated_angles: tuple[float, ...],
) -> tuple[float, ...]:
    """Return distinct in-bracket secant and midpoint candidates in evaluation order."""
    midpoint = (bracket[0][0] + bracket[1][0]) * 0.5
    candidates = (_secant_proposal(bracket), midpoint)

    def same_angle(left: float, right: float) -> bool:
        return abs((left - right + 180.0) % 360.0 - 180.0) < 1e-8

    return tuple(
        angle
        for index, angle in enumerate(candidates)
        if not same_angle(angle, bracket[0][0])
        and not same_angle(angle, bracket[1][0])
        and not any(same_angle(angle, previous) for previous in evaluated_angles)
        and (index == 0 or not same_angle(angle, candidates[0]))
    )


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
        step_deg = 0.16 if min_slingshots >= 4 else (0.18 if min_slingshots == 3 else (0.22 if min_slingshots >= 2 else 0.35))
    else:
        step_deg = 1.5 if min_slingshots > 0 else 3.0

    angles: set[float] = set()
    n_base = round(360.0 / step_deg)
    for i in range(n_base):
        a = (i * step_deg) % 360.0
        angles.add(a)

    if min_slingshots == 0:
        for target in context.enemies:
            bearing = math.degrees(math.atan2(oy - target.y, target.x - ox)) % 360.0
            for offset in (-18, -15, -12.5, -10.2, -8.2, -6.5, -5.0, -3.8, -2.8, -2.0, -1.3, -0.7, 0.0, 0.7, 1.3, 2.0, 2.8, 3.8, 5.0, 6.5, 8.2, 10.2, 12.5, 15, 18):
                a = (bearing + offset) % 360.0
                angles.add(a)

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
                angles.add(a1)
                angles.add(a2)

    return preserve_seed_angles(angles)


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
    crashed_angles: tuple[tuple[float, float], ...] = (),
    recent_trajectories: tuple[tuple[float, float, float, float], ...] = (),
    rank_warm_probes: bool = False,
) -> ShotPlan:
    min_slingshots = context.min_slingshots
    ordered = sorted(context.enemies, key=lambda enemy: math.hypot(enemy.x - context.origin.x, enemy.y - context.origin.y))
    target_pool = ordered[:min(3, len(ordered))] if min_slingshots == 0 else ordered
    early_hidden_probe = min_slingshots == 0 and gravity is not None and gravity.paths_seen < 4
    if early_hidden_probe:
        cx, cy = BATTLEFIELD_W * 0.5 - context.origin.x, BATTLEFIELD_H * 0.5 - context.origin.y
        target_pool = tuple(sorted(target_pool, key=lambda enemy: -((enemy.x-context.origin.x)*cx + (enemy.y-context.origin.y)*cy)))
    enemy_index = (context.shot_number + (len(recent_trajectories) if rank_warm_probes else 0)) % len(target_pool)
    rotated_enemies = target_pool[enemy_index:] + target_pool[:enemy_index]
    target = rotated_enemies[0]
    origin_x, origin_y = context.origin.x, context.origin.y
    bearing = math.degrees(math.atan2(origin_y - target.y, target.x - origin_x))

    if min_slingshots > 0:
        offsets = (-14.0, 14.0, -9.0, 9.0, -6.0, 6.0, -4.0, 4.0, -18.0, 18.0, -24.0, 24.0, -32.0, 32.0)
        bot_seed = int(origin_x * 0.17 + origin_y * 0.31)
        offset_index = (context.shot_number * 3 + int(time.monotonic() * 5) + bot_seed) % len(offsets)
        rotated_offsets = offsets[offset_index:] + offsets[:offset_index]
        candidate_speeds = [s for s in (7.0, 8.0, 6.0, 10.0, 5.0, 12.0, 15.0) if s in speeds] or list(speeds)
    else:
        offsets = (0.0, -1.2, 1.2, -2.5, 2.5, -4.5, 4.5, -7.5, 7.5, -12.0, 12.0, -18.0, 18.0, -26.0, 26.0)
        offset_index = context.shot_number % len(offsets)
        rotated_offsets = offsets[offset_index:] + offsets[:offset_index]
        candidate_speeds = (
            [s for s in (8.0, 10.0, 7.0, 15.0, 20.0) if s in speeds]
            if early_hidden_probe
            else [s for s in (30.0, 20.0, 15.0, 10.0) if s in speeds]
        ) or [speeds[-1]]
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
                crashed = any(
                    abs(speed - crashed_speed) < 0.1
                    and abs((cand_angle - crashed_angle + 180.0) % 360.0 - 180.0) <= 1.4
                    for crashed_speed, crashed_angle in crashed_angles
                )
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
                    score = _trajectory_score(
                        ShotTrajectory(check_ctx, speed), cand_angle, gravity, sim_obstacles, enemy_coords, max_steps=200
                    )
                    miss0 = score[0]
                    if math.isinf(miss0):
                        clear = False
                        min_obstacle_clearance = min(min_obstacle_clearance, -10.0)
                    elif min_slingshots > 0 and miss0 <= 12.0:
                        # Avoid accidentally hitting an enemy with 0 slingshots during exploration!
                        clear = False
                        min_obstacle_clearance = min(min_obstacle_clearance, -25.0)
                recent = _is_recent_route(origin_x, origin_y, cand_angle, speed, recent_trajectories)
                if rank_warm_probes and recent_trajectories:
                    recent = recent or any(
                        math.hypot(origin_x-rx, origin_y-ry) <= 12.0
                        and abs((cand_angle-r_ang+180.0)%360.0-180.0) <= 5.0
                        for rx, ry, r_ang, _ in recent_trajectories
                    )
                if clear and not crashed and not recent and not (rank_warm_probes and early_hidden_probe):
                    return ShotPlan(cand_angle, speed, False, enemy, 0)
                if not crashed and not recent and (best_candidate is None or min_obstacle_clearance > best_candidate[0]):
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
    return constrained_horizon_frames(distance, trajectory.speed, min_slingshots=min_slingshots)


def _refine_horizon_frames(min_slingshots: int, estimated_frames: int, coarse_frames: float = 0.0) -> int:
    """Bound refinement cost while preserving long coarse corridors.

    Ordinary shots normally cap at 320 frames; a genuinely long corridor keeps
    the 600-frame cap so its route is not truncated. Constrained shots retain
    the full 1200-frame allowance.
    """
    if min_slingshots > 0:
        return min(1200, max(55, estimated_frames))
    cap = 600 if coarse_frames >= 250.0 else 320
    return min(cap, max(55, estimated_frames))


def _select_hidden_finalists(
    ranked: list[tuple[bool, float, float, float, int, float, float, int]],
    min_slingshots: int,
    enemies: tuple[Point, ...],
) -> list[tuple[bool, float, float, float, int, float, float, int]]:
    max_finalists = 4
    finalists: list[tuple[bool, float, float, float, int, float, float, int]] = []

    def distinct(choice: tuple[bool, float, float, float, int, float, float, int]) -> bool:
        for finalist in finalists:
            angle_delta = abs((choice[3] - finalist[3] + 180.0) % 360.0 - 180.0)
            same_target = math.hypot(
                enemies[choice[4]].x - enemies[finalist[4]].x,
                enemies[choice[4]].y - enemies[finalist[4]].y,
            ) <= PLAYER_RADIUS
            if min_slingshots > 0 and same_target and abs(choice[2] - finalist[2]) <= 0.5 and angle_delta < 3.0:
                return False
            if choice[2] == finalist[2] and angle_delta < 3.0:
                return False
        return True

    for choice in ranked:
        if all(choice[4] != other[4] for other in finalists) and distinct(choice):
            finalists.append(choice)
        if len(finalists) >= max_finalists:
            break
    for choice in ranked:
        if len(finalists) >= max_finalists:
            break
        if distinct(choice):
            finalists.append(choice)
    return finalists


def _select_mass_robust_plan(
    nominal: ShotPlan,
    alternatives: tuple[ShotPlan, ...],
    miss_scenarios: tuple[tuple[float, ...], ...],
) -> ShotPlan:
    plans = (nominal, *alternatives)
    nominal_hits = miss_scenarios[0][0] <= PLAYER_RADIUS
    eligible = tuple(
        (plan, misses)
        for plan, misses in zip(plans, miss_scenarios, strict=True)
        if not (nominal_hits and misses[0] > PLAYER_RADIUS)
    )
    selected, _ = min(
        eligible,
        key=lambda item: (max(item[1]), item[1][0]),
    )
    return selected


def _trajectory_score(
    trajectory: ShotTrajectory,
    angle: float,
    gravity: GravityField,
    obstacle_data: tuple[tuple[float, float, float, float], ...] = (),
    enemy_coords: tuple[tuple[float, float], ...] = (),
    max_steps: int | None = None,
    exact: bool = False,
) -> tuple[float, float, int, int, float]:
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
        return miss, r0.confidence, max(1, round(r0.flight_frames / dt)), r0.target_index, r0.min_planet_clearance

    # Pure-Python fallback
    rad = math.radians(angle)
    vx = speed * math.cos(rad)
    vy = -speed * math.sin(rad)
    best_sq = math.inf
    target_index = 0
    best_step = 1
    best_conf = 0.0
    min_planet_clearance = 1e30
    confidence_total = 0.0
    left_source = False
    x, y = origin_x, origin_y
    _sqrt = math.sqrt
    _floor = math.floor

    planets = gravity.planet_tuple()
    n_p = len(planets)
    scene_x = (0.0, BATTLEFIELD_W, *(p[0] for p in planets), *(e[0] for e in enemy_coords))
    scene_y = (0.0, BATTLEFIELD_H, *(p[1] for p in planets), *(e[1] for e in enemy_coords))
    arena_xmin, arena_xmax = min(scene_x) - ARENA_MARGIN, max(scene_x) + ARENA_MARGIN
    arena_ymin, arena_ymax = min(scene_y) - ARENA_MARGIN, max(scene_y) + ARENA_MARGIN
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
    sampled_hits = exact and dt == 0.04

    for step in range(max_steps):
        confidence_total += c
        nx = x + vx * dt + ax * dt_sq_half
        ny = y + vy * dt + ay * dt_sq_half
        for cx, cy, radius_sq, _ in planets:
            min_planet_clearance = min(min_planet_clearance, math.hypot(nx - cx, ny - cy) - _sqrt(radius_sq))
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
                ex, ey = enemy_coords[target_index]
                passed_dot = (nx - ex) * vx + (ny - ey) * vy
                if best_sq <= PLAYER_RADIUS_SQ and slingshots >= min_slingshots:
                    return _sqrt(best_sq), best_conf, best_step, target_index, min_planet_clearance
                if best_sq <= 225.0 and passed_dot > 0.0 and slingshots >= min_slingshots:
                    return _sqrt(best_sq), best_conf, best_step, target_index, min_planet_clearance
                return math.inf, 0.0, step + 1, target_index, min_planet_clearance
            if d_obs_sq <= (oradius + 3.0) ** 2:
                c *= 0.70

        for cx, cy, r_sq, _ in planets:
            if seg_len_sq == 0.0:
                d_planet_sq = (nx - cx) ** 2 + (ny - cy) ** 2
            else:
                u = ((cx - x) * dx + (cy - y) * dy) / seg_len_sq
                frac = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u)
                d_planet_sq = (x + frac * dx - cx) ** 2 + (y + frac * dy - cy) ** 2
            if d_planet_sq <= r_sq:
                src_to_planet = (origin_x - cx) ** 2 + (origin_y - cy) ** 2
                if src_to_planet > r_sq + 0.5 or d_planet_sq < src_to_planet - 4.0:
                    return math.inf, 0.0, step + 1, target_index, min_planet_clearance

        for i, (cx, cy, r_sq, m) in enumerate(planets):
            if completed[i]:
                continue
            pdx = cx - nx
            pdy = cy - ny
            d_sq = pdx * pdx + pdy * pdy
            if seg_len_sq == 0.0:
                frac = 1.0
            else:
                projection = ((cx - x) * dx + (cy - y) * dy) / seg_len_sq
                frac = 0.0 if projection <= 0.0 else (1.0 if projection >= 1.0 else projection)
            rx = x + frac * dx - cx
            ry = y + frac * dy - cy
            closest_sq = rx * rx + ry * ry
            if r_sq < closest_sq <= flyby_r_sq[i]:
                r0x, r0y = x - cx, y - cy
                radial_dot = -pdx * dx - pdy * dy
                if radial_dot < 0.0:
                    approached[i] = True
                if approached[i]:
                    swept[i] += abs(math.atan2(r0x * (-pdy) - r0y * (-pdx), r0x * (-pdx) + r0y * (-pdy)))
                    f = m / (d_sq * _sqrt(d_sq))
                    pax, pay = pdx * f, pdy * f
                    bent[i] += abs(vx * pay - vy * pax) * dt / v_sq
                    if (swept[i] >= SLINGSHOT_MIN_SWEEP and bent[i] >= SLINGSHOT_MIN_BEND and radial_dot > 0.0) or (
                        swept[i] >= SLINGSHOT_DEEP_SWEEP and bent[i] >= SLINGSHOT_DEEP_BEND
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
                    return math.inf, 0.0, step + 1, target_index, min_planet_clearance
        else:
            for idx, (ex, ey) in enumerate(enemy_coords):
                if step > max_enemy_steps[idx]:
                    continue
                diff_x = nx - ex
                abs_diff_x = -diff_x if diff_x < 0.0 else diff_x
                diff_y = ny - ey
                abs_diff_y = -diff_y if diff_y < 0.0 else diff_y
                if sampled_hits or abs_diff_x > 60.0 + abs_dx or abs_diff_y > 60.0 + abs_dy or seg_len_sq == 0.0:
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
                return _sqrt(best_sq), best_conf, best_step, target_index, min_planet_clearance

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
            return math.inf, 0.0, step + 1, target_index, min_planet_clearance
        left_source |= src_dist_sq > 25.0
        if x < arena_xmin or x > arena_xmax or y < arena_ymin or y > arena_ymax:
            break

    return _sqrt(best_sq), best_conf if best_sq < math.inf else 0.0, best_step, target_index, min_planet_clearance


def _single_target_eval_clearance(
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
) -> tuple[float, float, float, float, int, float]:
    """Evaluate exact trajectory with its sampled minimum planet clearance."""
    if _FASTSIM is not None:
        np, px, py, pr_sq, pm = _sync_hidden_grid_c(gravity)
        no = len(obstacle_data)
        D_NO = ctypes.c_double * max(1, no)
        obx = D_NO(*(o[0] for o in obstacle_data))
        oby = D_NO(*(o[1] for o in obstacle_data))
        obr = D_NO(*(o[2] for o in obstacle_data))
        obr_sq = D_NO(*(o[3] for o in obstacle_data))
        enemy_coords = all_enemies or ((ex, ey),)
        ne = len(enemy_coords)
        D_NE = ctypes.c_double * max(1, ne)
        ex_arr = D_NE(*(enemy[0] for enemy in enemy_coords))
        ey_arr = D_NE(*(enemy[1] for enemy in enemy_coords))
        max_ef = D_NE(*(max_steps * dt + 10.0 for _ in enemy_coords))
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
            return math.inf, math.inf, 0.0, r0.flight_frames, r0.target_index, r0.min_planet_clearance
        return r0.signed_miss, r0.miss, r0.confidence, r0.flight_frames, r0.target_index, r0.min_planet_clearance

    # Pure-Python fallback
    fallback_enemies = all_enemies or ((ex, ey),)
    ctx = AimContext(Point(origin_x, origin_y), tuple(Point(enemy[0], enemy[1]) for enemy in fallback_enemies), 0, min_slingshots)
    score = _trajectory_score(
        ShotTrajectory(ctx, speed, dt), angle, gravity, obstacle_data, fallback_enemies, max_steps=max_steps, exact=True
    )
    miss, conf, steps, target_index = score[:4]
    clearance = score[4] if len(score) > 4 else 1e30
    if math.isinf(miss):
        return math.inf, math.inf, 0.0, steps * dt, target_index, clearance
    bearing = math.degrees(math.atan2(origin_y - ey, ex - origin_x))
    sign = 1.0 if ((angle - bearing + 180.0) % 360.0 - 180.0) >= 0.0 else -1.0
    return sign * miss, miss, conf, steps * dt, target_index, clearance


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
) -> tuple[float, float, float, float, int]:
    """Evaluate a target while preserving the five-value compatibility result."""
    return _single_target_eval_clearance(
        origin_x, origin_y, ex, ey, speed, angle, dt, max_steps, gravity, obstacle_data, min_slingshots, all_enemies
    )[:5]


def _is_recent_route(
    origin_x: float,
    origin_y: float,
    angle: float,
    speed: float,
    recent_trajectories: tuple[tuple[float, float, float, float], ...],
) -> bool:
    return any(
        math.hypot(origin_x - recent_x, origin_y - recent_y) <= 12.0
        and abs(speed - recent_speed) <= 0.6
        and abs((angle - recent_angle + 180.0) % 360.0 - 180.0) <= 2.5
        for recent_x, recent_y, recent_angle, recent_speed in recent_trajectories
    )


def choose_hidden_shot(
    context: AimContext,
    gravity: GravityField,
    energy: float,
    obstacles: tuple[tuple[float, float, float], ...] = (),
    engaged_target: Point | None = None,
    exhausted_targets: set[tuple[Point, float]] | frozenset[tuple[Point, float]] = frozenset(),
    crashed_angles: tuple[tuple[float, float], ...] = (),
    recent_trajectories: tuple[tuple[float, float, float, float], ...] = (),
    *,
    alternate_plans: list[ShotPlan] | None = None,
) -> ShotPlan | None:
    """Choose a physics-simulated, obstacle-avoiding angle and speed (with min_slingshots constraint), or wait for energy."""
    collect_alternates = alternate_plans is not None
    if alternate_plans is not None:
        alternate_plans.clear()
    hit_robustness_enabled = os.environ.get("NW_HIDDEN_HIT_ROBUST") == "1"
    min_slingshots = context.min_slingshots
    speeds = (
        affordable_speed_tiers(energy, min_slingshots=min_slingshots)
        if min_slingshots > 0
        else _available_speeds(energy)
    )
    if not speeds:
        return None
    regions = gravity.planet_regions()
    detected_planets = tuple(Planet(r.x, r.y, r.radius, r.mass) for r in regions)
    high_support_planets = sum(r.hits >= 2 for r in regions)
    if high_support_planets >= 22:
        col_radii = (
            tuple(
                min(44.0, r.radius + (5.5 if r.hits <= 1 else (3.0 if r.hits == 2 else 1.8)))
                for r in regions
            )
            if regions
            else None
        )
        inf_plan = choose_informed_shot(
            context,
            detected_planets,
            energy,
            min_slingshots=min_slingshots,
            crashed_angles=crashed_angles,
            collision_radii=col_radii,
        )
        if inf_plan is not None:
            blocked_for_speed = tuple(ang for spd, ang in crashed_angles if abs(spd - inf_plan.speed) < 0.1)
            if not any(abs((inf_plan.angle - bang + 180.0) % 360.0 - 180.0) <= 1.4 for bang in blocked_for_speed):
                if os.environ.get("NW_HIDDEN_MASS_ROBUST") == "1":
                    model_variants = tuple(
                        tuple(
                            Planet(
                                planet.x,
                                planet.y,
                                planet.radius,
                                planet.mass * scale,
                            )
                            for planet in detected_planets
                        )
                        for scale in (0.9, 1.1)
                    )
                    mass_alternatives = tuple(
                        candidate
                        for model in model_variants
                        if (
                            candidate := choose_informed_shot(
                                context,
                                model,
                                energy,
                                min_slingshots=min_slingshots,
                                crashed_angles=crashed_angles,
                                collision_radii=col_radii,
                            )
                        ) is not None
                    )
                    model_scenarios = tuple(
                        tuple(
                            Planet(
                                planet.x,
                                planet.y,
                                col_radii[index] if col_radii is not None else planet.radius,
                                planet.mass * scale,
                            )
                            for index, planet in enumerate(detected_planets)
                        )
                        for scale in (1.0, 0.9, 1.1)
                    )
                    candidates = (inf_plan, *mass_alternatives)
                    miss_scenarios = tuple(
                        tuple(
                            _known_trajectory_score(
                                ShotTrajectory(
                                    AimContext(context.origin, (candidate.target,), context.shot_number, min_slingshots),
                                    candidate.speed,
                                    timestep=0.04,
                                ),
                                _wire_angle_4dp(candidate.angle),
                                model,
                            )[0]
                            for model in model_scenarios
                        )
                        for candidate in candidates
                    )
                    selected_plan = _select_mass_robust_plan(
                        inf_plan,
                        mass_alternatives,
                        miss_scenarios,
                    )
                else:
                    selected_plan = inf_plan
                return ShotPlan(
                    selected_plan.angle,
                    selected_plan.speed,
                    True,
                    selected_plan.target,
                    selected_plan.slingshots,
                    selected_plan.flight_frames,
                    detected_planets,
                    col_radii,
                )
    planets_tuple = gravity.planet_tuple()
    if gravity.paths_seen == 0 and not obstacles:
        return _exploration_shot(
            context, speeds, obstacles, exhausted_targets, gravity, crashed_angles, recent_trajectories,
            rank_warm_probes=collect_alternates,
        )

    try:
        default_clearance = "0" if min_slingshots > 0 else ("7" if high_support_planets < 12 else "4")
        clearance_extra = max(0.0, float(os.environ.get("NW_HIDDEN_CLEARANCE", default_clearance)))
    except ValueError:
        clearance_extra = 0.0
    obstacle_data = tuple(
        (ox, oy, radius, radius * radius)
        for ox, oy, oradius in obstacles
        for radius in (oradius + clearance_extra,)
    )
    active_enemy_count = len(context.enemies)
    all_enemies_list = (*context.enemies, *context.blocked_enemies) if min_slingshots > 0 and context.blocked_enemies else context.enemies
    enemy_coords = tuple((e.x, e.y) for e in all_enemies_list)
    enemy_weights = context.enemy_weights
    origin_x, origin_y = context.origin.x, context.origin.y
    distances = [math.hypot(e.x - origin_x, e.y - origin_y) for e in context.enemies]
    min_distance = min(distances) if distances else 0.0
    max_distance = max(distances) if distances else 0.0

    if min_slingshots > 0:
        tiers = affordable_speed_tiers(energy, min_slingshots=min_slingshots)
        mean_r = (
            sum(r.radius for r in regions) / len(regions)
            if len(regions) >= 2
            else (30.0 + sum(r.radius for r in regions)) / (1.0 + len(regions))
        )
        mean_m = (
            sum(r.mass for r in regions) / len(regions)
            if len(regions) >= 2
            else (2700.0 + sum(r.mass for r in regions)) / (1.0 + len(regions))
        )
        v_flyby = math.sqrt(mean_m / max(1.0, 1.25 * mean_r * SLINGSHOT_MIN_BEND * min_slingshots))
        min_t = min(tiers)
        ordered = tuple(sorted(tiers, key=lambda s: (
            abs(math.log(max(5.0, s) / max(5.0, v_flyby)))
            + (0.22 * max(0.0, 15.0 - s) / 5.0 if min_slingshots <= 2 and s <= 15.0 else 0.0)
            + (0.25 if s == 12.0 and min_slingshots <= 2 else 0.0)
            + (0.35 * (10.0 - s) if s < 10.0 else 0.0)
            + (0.45 if len(context.enemies) > 1 and energy - s < min_t else 0.0)
            + (0.65 if s >= 20.0 else 0.0)
        )))
        if energy >= 10.0:
            high_s = tuple(s for s in ordered if s >= 8.0)
            eval_speeds = high_s or ordered
        elif energy >= 7.0:
            high_s = tuple(s for s in ordered if s >= 7.0)
            eval_speeds = high_s or ordered
        else:
            eval_speeds = ordered
    else:
        med_dist = sorted(distances)[len(distances) // 2] if distances else 400.0
        est_conf = min(
            0.85,
            sum(min(1.0, 0.65 * r.hits + 0.25 * r.supporting_paths + 0.10 * r.ray_intersections) for r in regions) / 24.0,
        )
        ordered = tuple(
            sorted(
                speeds,
                key=lambda s: _hidden_physics_risk(
                    gravity, s, est_conf, med_dist / max(5.0, s), 0, energy
                )[2]
                + (med_dist / max(5.0, s)) * 0.07,
            )
        )
        if energy >= 10.0:
            high_s = tuple(s for s in ordered if s >= 10.0)
            eval_speeds = high_s or ordered
        else:
            eval_speeds = ordered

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
        best_hit_hazard = math.inf
        stage1_speeds = (
            ()
            if (min_slingshots > 0 and np < min_slingshots and type(_FASTSIM).__name__ == "CDLL")
            else eval_speeds
        )
        for s_idx, speed in enumerate(stage1_speeds):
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
                max_frames = min(600.0, max(120.0, 2.5 * max_distance / speed + 60.0))
                max_ef = D_NE(*(2.5 * math.hypot(e[0] - origin_x, e[1] - origin_y) / speed + 60.0 for e in enemy_coords))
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
                if r.miss >= 1e29 or r.target_index < 0 or r.target_index >= active_enemy_count:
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
                target_bonus = enemy_weights[r.target_index] if r.target_index < len(enemy_weights) else 0.0
                speed_scale = 18.0 / max(10.0, speed)
                hazard, _, physics_risk = _hidden_physics_risk(gravity, speed, r.confidence, r.flight_frames, min_slingshots, energy)
                uncertainty = physics_risk
                speed_penalty = 0.0
                ff_weight = 0.015 if min_slingshots > 0 else 0.07
                flight_penalty = r.flight_frames * ff_weight
                dist_to_target = math.hypot(target_pt.x - origin_x, target_pt.y - origin_y)
                dist_penalty = 0.0
                miss_pen = max(0.0, r.miss - PLAYER_RADIUS) + 0.35 * min(r.miss, PLAYER_RADIUS)
                cost = miss_pen + uncertainty + speed_penalty + flight_penalty + dist_penalty - engagement_bonus - target_bonus
                is_hit_cand = (r.miss <= PLAYER_RADIUS) and r.confidence >= 0.30
                if is_hit_cand:
                    direct_hit_count += 1
                    best_hit_hazard = min(best_hit_hazard, hazard)
                choices.append((not is_hit_cand, cost, speed, valid_angs[i], r.target_index, r.confidence, r.flight_frames, r.slingshots))
            if min_slingshots == 0 and direct_hit_count >= 2 and not collect_alternates and not (best_hit_hazard > 0.25 and any(v > speed for v in eval_speeds[s_idx + 1:])):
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
                score = _trajectory_score(
                    trajectory, angle, gravity, obstacle_data, enemy_coords, max_steps=max_steps, exact=False
                )
                miss, confidence, steps, target_index = score[:4]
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
                _, _, uncertainty = _hidden_physics_risk(gravity, speed, confidence, steps * coarse_dt, min_slingshots, energy)
                speed_penalty = 0.0
                ff_weight = 0.015 if min_slingshots > 0 else 0.07
                flight_penalty = flight_time * ff_weight
                miss_pen = max(0.0, miss - PLAYER_RADIUS) + 0.35 * min(miss, PLAYER_RADIUS)
                target_bonus = enemy_weights[target_index] if target_index < len(enemy_weights) else 0.0
                cost = miss_pen + uncertainty + speed_penalty + flight_penalty - engagement_bonus - target_bonus
                is_hit_cand = (miss <= PLAYER_RADIUS) and confidence >= 0.30
                choices.append((not is_hit_cand, cost, speed, angle, target_index, confidence, flight_time, min_slingshots))

    if not choices:
        if min_slingshots == 0 or (energy < 8.0 and (gravity.paths_seen == 0 or gravity.paths_seen >= 2)):
            return None
        return _exploration_shot(
            context, speeds, obstacles, exhausted_targets, gravity, crashed_angles, recent_trajectories,
            rank_warm_probes=collect_alternates,
        )

    ranked = sorted(choices)
    finalists = _select_hidden_finalists(ranked, min_slingshots, context.enemies)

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
        refine_frames = _refine_horizon_frames(min_slingshots, est_frames, coarse_flight)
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
            max_ef1 = D_NE(*(refine_frames + 10.0 for _ in enemy_coords))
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
                    ctypes.c_int(ne),
                    ex,
                    ey,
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
                    if rk.miss >= 1e29 or rk.target_index != index:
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
                s_miss, a_miss, certainty, flight, actual_index = _single_target_eval(
                    origin_x, origin_y, target_pt.x, target_pt.y, speed, candidate, s2_dt, refine_steps, gravity, obstacle_data, min_slingshots, enemy_coords
                )
                if 0 <= actual_index < len(context.enemies) and actual_index != index and a_miss <= PLAYER_RADIUS and alternate_plans is not None:
                    alternate_plans.append(ShotPlan(candidate, speed, True, context.enemies[actual_index], coarse_slingshots, flight))
                if math.isinf(a_miss):
                    continue
                samples_s2.append((cand_unwrapped, s_miss))
                if best_med is None or a_miss < best_med[0]:
                    best_med = (a_miss, certainty, flight, cand_unwrapped, coarse_slingshots)

        if best_med is not None:
            stage2_winners.append((best_med[0], best_med[1], best_med[2], speed, index, best_med[4], samples_s2))

    if not stage2_winners:
        best_choice = ranked[0]
        return ShotPlan(best_choice[3] % 360.0, best_choice[2], True, context.enemies[best_choice[4]], best_choice[7], best_choice[6])

    def _corridor_rank(item: tuple[float, float, float, float, int, int, list[tuple[float, float]]]) -> tuple[bool, float]:
        a_miss, cert, flight, spd, idx, _, _ = item
        t_pt = context.enemies[idx]
        eng = 8.0 if (engaged_target is not None and math.hypot(t_pt.x - engaged_target.x, t_pt.y - engaged_target.y) <= PLAYER_RADIUS) else 0.0
        spd_scale = 18.0 / max(10.0, spd)
        _, _, unc = _hidden_physics_risk(gravity, spd, cert, flight, min_slingshots, energy)
        spd_pen = (40.0 - spd) * 0.08 if min_slingshots > 0 else 0.0
        ff_weight = 0.015 if min_slingshots > 0 else 0.07
        is_hit = (a_miss <= PLAYER_RADIUS + 1.0) and cert >= 0.30
        miss_pen = max(0.0, a_miss - PLAYER_RADIUS) + 0.35 * min(a_miss, PLAYER_RADIUS)
        return (not is_hit, miss_pen + unc + spd_pen + flight * ff_weight - eng)

    stage2_winners.sort(key=_corridor_rank)

    # Stage 3: High-precision dt=0.08 (or 0.5) refinement + secant root-finding on top Stage-2 finalists
    fine_dt = 0.04 if _FASTSIM is not None else 0.5
    best_overall: tuple[bool, float, float, float, int, int, float] | None = None
    hidden_wire_finalists: list[tuple[float, EvaluationInput]] = []
    refined_alternates: list[tuple[tuple[bool, float, float, float, int, int, float], ShotPlan]] = []
    refined_robustness: dict[tuple[bool, float, float, float, int, int, float], tuple[bool, float]] = {}
    refined_stats: dict[tuple[float, float, int], tuple[float, float, float]] = {}
    for a_miss, best_cert, best_flight, speed, index, s2_slingshots, samples_s2 in stage2_winners[:6]:
        if best_overall is not None and not best_overall[0] and not collect_alternates:
            break
        blocked_for_speed = tuple(ang for spd, ang in crashed_angles if abs(spd - speed) < 0.1)
        target_pt = context.enemies[index]
        is_engaged = (
            engaged_target is not None
            and math.hypot(target_pt.x - engaged_target.x, target_pt.y - engaged_target.y) <= PLAYER_RADIUS
        )
        engagement_bonus = 12.0 if is_engaged else 0.0
        fine_steps = max(
            round(best_flight / fine_dt),
            min(round(1300.0 / fine_dt) if min_slingshots > 0 else round(600.0 / fine_dt), max(80, round((best_flight + 18.0) / fine_dt))),
        )

        samples_s2.sort(key=lambda pair: abs(pair[1]))
        center_ang = samples_s2[0][0]
        fine_samples: list[tuple[float, float, float, float, float]] = []
        fine_bracket_samples: list[tuple[float, float | None]] = []

        if _FASTSIM is not None:
            fine_offsets = (0.0, -0.012, 0.012, -0.025, 0.025, -0.045, 0.045, -0.075, 0.075, -0.12, 0.12, -0.18, 0.18, -0.26, 0.26)
            fine_bracket_samples.extend(
                (center_ang + off, None)
                for off in fine_offsets
                if any(abs(((center_ang + off) % 360.0 - bang + 180.0) % 360.0 - 180.0) <= 1.0 for bang in blocked_for_speed)
            )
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
                max_ef1 = D_NE(*(fine_steps * fine_dt + 10.0 for _ in enemy_coords))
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
                    ctypes.c_int(ne),
                    ex,
                    ey,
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
                    eligible = (
                        math.isfinite(rk.miss) and math.isfinite(rk.signed_miss)
                        and rk.miss < 1e29 and rk.target_index == index
                        and rk.slingshots >= min_slingshots
                    )
                    fine_bracket_samples.append((cand_u, rk.signed_miss if eligible else None))
                    if eligible:
                        fine_samples.append((cand_u, rk.signed_miss, rk.confidence, rk.flight_frames, rk.min_planet_clearance))
        else:
            for fine_off in (0.0, -0.12, 0.12, -0.25, 0.25):
                cand_unwrapped = center_ang + fine_off
                candidate = cand_unwrapped % 360.0
                if any(abs((candidate - bang + 180.0) % 360.0 - 180.0) <= 1.0 for bang in blocked_for_speed):
                    fine_bracket_samples.append((cand_unwrapped, None))
                    continue
                if os.environ.get("NW_HIDDEN_CLEARANCE_RANK") == "1":
                    s_m, a_m, cert, flight, actual_index, clearance = _single_target_eval_clearance(
                        origin_x, origin_y, target_pt.x, target_pt.y, speed, candidate, fine_dt, fine_steps, gravity, obstacle_data, min_slingshots, enemy_coords
                    )
                else:
                    s_m, a_m, cert, flight, actual_index = _single_target_eval(
                        origin_x, origin_y, target_pt.x, target_pt.y, speed, candidate, fine_dt, fine_steps, gravity, obstacle_data, min_slingshots, enemy_coords
                    )
                    clearance = 0.0
                if 0 <= actual_index < len(context.enemies) and actual_index != index and a_m <= PLAYER_RADIUS and alternate_plans is not None:
                    alternate_plans.append(ShotPlan(candidate, speed, True, context.enemies[actual_index], s2_slingshots, flight))
                if math.isfinite(s_m) and math.isfinite(a_m):
                    fine_bracket_samples.append((cand_unwrapped, s_m))
                    fine_samples.append((cand_unwrapped, s_m, cert, flight, clearance))
                else:
                    fine_bracket_samples.append((cand_unwrapped, None))

        evaluations = 0
        while evaluations < 4:
            if not fine_samples:
                break
            fine_samples.sort(key=lambda item: abs(item[1]))
            if abs(fine_samples[0][1]) <= 0.5:
                break
            bracket = _select_secant_bracket(tuple(fine_bracket_samples))
            if bracket is None:
                break
            tried = tuple(angle for angle, _ in fine_bracket_samples)
            retry_angles = _secant_retry_angles(bracket, tried)[: 4 - evaluations]
            if not retry_angles:
                break
            best_miss_before = min(abs(sample[1]) for sample in fine_samples)
            made_progress = False
            for next_ang in retry_angles:
                candidate = next_ang % 360.0
                blocked = any(abs((candidate - bang + 180.0) % 360.0 - 180.0) <= 1.0 for bang in blocked_for_speed)
                if blocked:
                    fine_bracket_samples.append((next_ang, None))
                    continue
                if os.environ.get("NW_HIDDEN_CLEARANCE_RANK") == "1":
                    s_m, a_m, cert, flight, actual_index, clearance = _single_target_eval_clearance(
                        origin_x, origin_y, target_pt.x, target_pt.y, speed, candidate, fine_dt, fine_steps, gravity, obstacle_data, min_slingshots, enemy_coords
                    )
                else:
                    s_m, a_m, cert, flight, actual_index = _single_target_eval(
                        origin_x, origin_y, target_pt.x, target_pt.y, speed, candidate, fine_dt, fine_steps, gravity, obstacle_data, min_slingshots, enemy_coords
                    )
                    clearance = 0.0
                if 0 <= actual_index < len(context.enemies) and actual_index != index and a_m <= PLAYER_RADIUS and alternate_plans is not None:
                    alternate_plans.append(ShotPlan(candidate, speed, True, context.enemies[actual_index], s2_slingshots, flight))
                evaluations += 1
                eligible = math.isfinite(s_m) and math.isfinite(a_m)
                fine_bracket_samples.append((next_ang, s_m if eligible else None))
                if eligible:
                    fine_samples.append((next_ang, s_m, cert, flight, clearance))
                    if abs(s_m) < best_miss_before:
                        made_progress = True
                        break
            if not made_progress:
                break

        if fine_samples:
            fine_samples.sort(key=lambda item: abs(item[1]))
            best_ang_u, best_sm, best_cert, best_flight, best_clearance = fine_samples[0]
            best_miss = abs(best_sm)
            best_ang = best_ang_u % 360.0
        else:
            best_miss = a_miss
            best_ang = center_ang % 360.0
            best_clearance = 0.0

        _, _, unc = _hidden_physics_risk(gravity, speed, best_cert, best_flight, min_slingshots, energy)
        spd_pen = (40.0 - speed) * 0.08 if min_slingshots > 0 else 0.0
        target_bonus = enemy_weights[index] if index < len(enemy_weights) else 0.0
        cost = (
            max(0.0, best_miss - PLAYER_RADIUS)
            + 0.35 * min(best_miss, PLAYER_RADIUS)
            + unc
            + spd_pen
            + best_flight * (0.015 if min_slingshots > 0 else 0.07)
            - engagement_bonus
            - target_bonus
        )
        cost = _clearance_adjusted_cost(cost, best_miss, best_cert, best_clearance)
        cand_tuple = (best_miss > PLAYER_RADIUS or best_cert < 0.30, cost, speed, best_ang, index, s2_slingshots, best_flight)
        neighbor_robust = False
        worst_neighbor_miss = math.inf
        if hit_robustness_enabled and math.isfinite(best_miss) and best_miss <= PLAYER_RADIUS:
            neighbor_results = tuple(
                _single_target_eval(
                    origin_x,
                    origin_y,
                    target_pt.x,
                    target_pt.y,
                    speed,
                    (best_ang + offset) % 360.0,
                    fine_dt,
                    fine_steps,
                    gravity,
                    obstacle_data,
                    min_slingshots,
                    enemy_coords,
                )
                for offset in (-0.05, 0.05)
            )
            neighbor_misses = tuple(result[1] for result in neighbor_results)
            neighbor_robust = all(
                math.isfinite(result[1]) and result[1] <= PLAYER_RADIUS and result[4] == index
                for result in neighbor_results
            )
            worst_neighbor_miss = max(neighbor_misses)
        refined_robustness[cand_tuple] = (neighbor_robust, worst_neighbor_miss)
        refined_stats[(speed, best_ang % 360.0, index)] = (best_miss, best_cert, best_flight)
        refined_alternates.append((cand_tuple, ShotPlan(
            best_ang, speed, True, target_pt, s2_slingshots, best_flight,
        )))
        if best_miss <= 12.0 and best_cert >= 0.20:
            hidden_wire_finalists.append((cost, EvaluationInput(
                best_ang,
                speed,
                (target_pt.x, target_pt.y),
                min_slingshots,
                max(120, _planning_frames(ShotTrajectory(context, speed)), math.ceil(best_flight + 30.0)),
            )))
        if best_overall is None:
            best_overall = cand_tuple
        else:
            current = refined_robustness[best_overall]
            selected, _, _ = _rank_hidden_hit_robustness((
                (best_overall, best_overall, current[1] if current[0] else None),
                (cand_tuple, cand_tuple, worst_neighbor_miss if neighbor_robust else None),
            ))[0]
            best_overall = selected

    if alternate_plans is not None:
        alternate_plans.extend(
            plan for _, plan in sorted(refined_alternates, key=lambda item: item[0])[:6]
        )

    if best_overall is None:
        best_choice = ranked[0]
        return ShotPlan(best_choice[3] % 360.0, best_choice[2], True, context.enemies[best_choice[4]], best_choice[7], best_choice[6])
    _, _, speed, angle, index, final_slingshots, final_flight = best_overall
    chosen_plan = ShotPlan(angle % 360.0, speed, True, context.enemies[index], final_slingshots, final_flight)
    chosen_miss, chosen_cert, chosen_flight = refined_stats.get((speed, angle % 360.0, index), (math.inf, 0.0, final_flight))
    mapped_planets = sum(min(1.0, 0.65 * r.hits + 0.25 * r.supporting_paths + 0.10 * r.ray_intersections) for r in regions)
    min_viable_speed = 8.0 if min_slingshots > 0 else 10.0
    if hidden_wire_finalists and (min_slingshots > 0 or high_support_planets >= 16 or (best_overall[0] is False and gravity.paths_seen >= 20)):
        finalists_wire = tuple(
            candidate for _, candidate in sorted(hidden_wire_finalists, key=lambda item: item[0])[:6]
        )

        def evaluate_hidden_wire(candidate: EvaluationInput) -> EvaluationResult:
            if candidate.speed < 5.0 or (energy >= min_viable_speed and candidate.speed < min_viable_speed):
                return EvaluationResult(math.inf, math.inf, 0.0, 0.0, candidate.target, min_slingshots)
            target = Point(*candidate.target)
            signed_miss, miss, confidence, flight, _ = _single_target_eval(
                origin_x,
                origin_y,
                target.x,
                target.y,
                candidate.speed,
                candidate.angle,
                0.04,
                round(candidate.horizon_frames / 0.04),
                gravity,
                obstacle_data,
                min_slingshots,
                enemy_coords,
            )
            return EvaluationResult(signed_miss, miss, confidence, flight, candidate.target, min_slingshots)

        refined_hidden = refine_wire_speed(
            RefinementRequest(finalists_wire, energy, min_slingshots, crashed_angles, max_distance),
            evaluate_hidden_wire,
        )
        refined_plan = refined_hidden.plan
        if refined_plan is not None and min_slingshots == 0:
            verification_candidates = (refined_plan, *(candidate for candidate in finalists_wire if candidate != refined_plan))
            verified_window = _verify_hidden_wire_window(verification_candidates, evaluate_hidden_wire)
            if verified_window is not None:
                verified_candidate, center_result = verified_window
                chosen_plan = ShotPlan(
                    verified_candidate.angle,
                    verified_candidate.speed,
                    True,
                    Point(*verified_candidate.target),
                    min_slingshots,
                    center_result.flight_frames,
                )
                chosen_miss = center_result.miss
                chosen_cert = center_result.confidence
                chosen_flight = center_result.flight_frames
        elif refined_plan is not None:
            refined_eval = refined_hidden.evaluation
            refined_target = Point(*refined_plan.target)
            refined_flight = final_flight if refined_eval is None else refined_eval.flight_frames
            chosen_plan = ShotPlan(
                refined_plan.angle,
                refined_plan.speed,
                True,
                refined_target,
                min_slingshots,
                refined_flight,
            )
            if refined_eval is not None:
                chosen_miss = refined_eval.miss
                chosen_cert = refined_eval.confidence
                chosen_flight = refined_eval.flight_frames
    if gravity.paths_seen > 0 and energy < min_viable_speed and chosen_plan.speed < min_viable_speed:
        hazard, survival, total_risk = _hidden_physics_risk(
            gravity, chosen_plan.speed, chosen_cert, chosen_flight, min_slingshots, energy
        )
        u_eff = max(1.0 - chosen_cert, 0.65 * max(0.0, 1.0 - mapped_planets / 18.0))
        sigma_lat = max(0.0, total_risk - 14.0 * hazard) + u_eff * (chosen_flight * 0.35) * (15.0 / (chosen_plan.speed + 10.0))
        eff_spread = math.hypot(PLAYER_RADIUS, sigma_lat)
        p_hit = (
            survival
            * (PLAYER_RADIUS / eff_spread)
            * math.exp(-max(0.0, chosen_miss - PLAYER_RADIUS) ** 2 / (2.0 * eff_spread ** 2))
        )
        if min_slingshots == 0:
            if p_hit < chosen_plan.speed / (chosen_plan.speed + 18.0) or hazard > 0.38:
                return None
        elif (
            chosen_miss > PLAYER_RADIUS + 0.8
            or hazard > 0.35
            or p_hit < chosen_plan.speed / (chosen_plan.speed + 18.0)
        ):
            return None
    return chosen_plan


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
    max_frames = trajectory.max_frames if trajectory.max_frames is not None else float(_planning_frames(trajectory))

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
                ex, ey = enemy_coords[target_index]
                if dt > 0.1 and best_sq <= 225.0 and (nx - ex) * vx + (ny - ey) * vy > 0.0 and slingshots >= min_slingshots:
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
        if x < -ARENA_MARGIN or x > BATTLEFIELD_W + ARENA_MARGIN or y < -ARENA_MARGIN or y > BATTLEFIELD_H + ARENA_MARGIN:
            break
    return _sqrt(best_sq), best_step * dt, target_index


def simulate_live_shot(
    ox: float,
    oy: float,
    angle: float,
    speed: float,
    planets: tuple[Planet, ...],
    enemies: tuple[Point, ...],
    collision_radii: tuple[float, ...] | None = None,
) -> tuple[int, float, float]:
    """Predict one server-step shot, returning target index, miss distance and flight frames."""
    if not enemies:
        return -1, math.inf, 0.0
    collision = collision_radii if collision_radii is not None and len(collision_radii) == len(planets) else tuple(p.radius for p in planets)
    if _FASTSIM is not None:
        np, ne = len(planets), len(enemies)
        D_NP, D_NE = ctypes.c_double * max(1, len(planets)), ctypes.c_double * len(enemies)
        px, py = D_NP(*(p.x for p in planets)), D_NP(*(p.y for p in planets))
        pr, pr_sq = D_NP(*collision), D_NP(*(r * r for r in collision))
        pm = D_NP(*(p.mass for p in planets))
        ex, ey = D_NE(*(e.x for e in enemies)), D_NE(*(e.y for e in enemies))
        result = (_CEvalResult * 1)()
        _FASTSIM.eval_informed_batch(
            ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm,
            ctypes.c_int(ne), ex, ey, ctypes.c_int(-1), ctypes.c_int(1),
            (ctypes.c_double * 1)(angle % 360.0), ctypes.c_double(speed), ctypes.c_double(0.04),
            ctypes.c_double(1999.0), ctypes.c_int(0), ctypes.c_int(0), result,
        )
        r = result[0]
        if r.miss >= 1e20 or r.target_index < 0 or r.target_index >= ne or r.miss > PLAYER_RADIUS:
            return -1, math.inf, 0.0
        return r.target_index, r.miss, r.flight_frames
    context = AimContext(Point(ox, oy), enemies, 0, 0)
    collision_model = tuple(
        Planet(planet.x, planet.y, radius, planet.mass)
        for planet, radius in zip(planets, collision, strict=True)
    )
    miss, flight, target = _known_trajectory_score(ShotTrajectory(context, speed, 0.04, 1999.0), angle, collision_model)
    if miss >= 1e20 or miss > PLAYER_RADIUS or target < 0 or target >= len(enemies):
        return -1, math.inf, 0.0
    return target, miss, flight


def _focused_direct_angles(context: AimContext, planets: tuple[Planet, ...]) -> tuple[float, ...]:
    """Return a compact, deduplicated set of direct-fire angles around enemies."""
    ox, oy = context.origin.x, context.origin.y
    bins: dict[int, float] = {}
    finest_step = min(
        [
            max(0.05, min(0.35, math.degrees(math.atan2(PLAYER_RADIUS, max(math.hypot(e.x - ox, e.y - oy), PLAYER_RADIUS))) * 0.45))
            for e in context.enemies
        ]
        or [0.25]
    )
    bin_size = min(0.04, finest_step * 0.5)
    for enemy in context.enemies:
        dx, dy = enemy.x - ox, enemy.y - oy
        distance = math.hypot(dx, dy)
        base = (-math.degrees(math.atan2(dy, dx))) % 360.0
        alpha = math.degrees(math.atan2(PLAYER_RADIUS, max(distance, PLAYER_RADIUS)))
        step = max(0.05, min(0.35, alpha * 0.45))
        core = max(1.2, alpha)
        offsets = tuple(i * step for i in range(-math.ceil(core / step), math.ceil(core / step) + 1))
        for offset in offsets:
            angle = (base + offset) % 360.0
            bins[round(angle / bin_size)] = angle
        bearing = base
        base_deg = max(0.8, min(3.2, math.degrees(math.atan2(PLAYER_RADIUS * 2.5, max(1.0, distance)))))
        for multiplier in (-6.0, -4.0, -2.5, -1.5, 1.5, 2.5, 4.0, 6.0):
            offset = multiplier * base_deg
            angle = (bearing + offset) % 360.0
            bins[round(angle / bin_size)] = angle
        for planet in planets:
            px, py = planet.x - ox, planet.y - oy
            pd = math.hypot(px, py)
            if pd <= 0.0 or pd > distance + planet.radius + 120.0:
                continue
            bearing = (-math.degrees(math.atan2(py, px))) % 360.0
            if abs((bearing - base + 180.0) % 360.0 - 180.0) > 45.0 or pd <= planet.radius:
                continue
            limb = math.degrees(math.asin(min(0.999, planet.radius / pd)))
            for angle in (bearing - limb - 0.3, bearing - limb + 0.3, bearing + limb - 0.3, bearing + limb + 0.3):
                normalized = angle % 360.0
                bins[round(normalized / bin_size)] = normalized
    return tuple(sorted(bins.values()))


def _search_informed_speed_phase(
    context: AimContext,
    planets: tuple[Planet, ...],
    phase_angles: tuple[float, ...],
    phase_speeds: tuple[float, ...],
    is_focused: bool,
    energy: float,
    crashed_angles: tuple[tuple[float, float], ...],
    collision_radii: tuple[float, ...] | None,
) -> ShotPlan | None:
    """Search each speed for robust same-target hit windows and wire-verify finalists."""
    if _FASTSIM is None:
        return None
    ox, oy = context.origin.x, context.origin.y
    np = len(planets)
    D_NP = ctypes.c_double * max(1, np)
    col_r = collision_radii if collision_radii is not None and len(collision_radii) == np else tuple(p.radius for p in planets)
    px, py = D_NP(*(p.x for p in planets)), D_NP(*(p.y for p in planets))
    pr, pr_sq, pm = D_NP(*col_r), D_NP(*(r * r for r in col_r)), D_NP(*(p.mass for p in planets))
    ne = len(context.enemies)
    D_NE = ctypes.c_double * max(1, ne)
    ex, ey = D_NE(*(e.x for e in context.enemies)), D_NE(*(e.y for e in context.enemies))
    enemy_weights = context.enemy_weights
    n_ang = len(phase_angles)
    ang_arr = (ctypes.c_double * n_ang)(*phase_angles)
    best_verified: tuple[float, float, float, bool, ShotPlan, float] | None = None
    verified_finalists: list[tuple[float, ShotPlan]] = []
    stage1_dt, stage1_grid = (0.25, 1) if n_ang <= 96 else (0.50, 1)
    max_enemy_dist = max(math.hypot(e.x - ox, e.y - oy) for e in context.enemies)
    checked_speeds = 0
    found_valid = False

    for speed in phase_speeds:
        checked_speeds += 1
        max_f = min(1998.0, max_enemy_dist / speed * (1.65 if is_focused else 2.2) + (25.0 if is_focused else 80.0))
        res_arr = (_CEvalResult * n_ang)()
        _FASTSIM.eval_informed_batch(
            ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm,
            ctypes.c_int(ne), ex, ey, ctypes.c_int(-1), ctypes.c_int(n_ang), ang_arr,
            ctypes.c_double(speed), ctypes.c_double(stage1_dt), ctypes.c_double(max_f), ctypes.c_int(0),
            ctypes.c_int(stage1_grid), res_arr,
        )
        speed_corridors: list[tuple[float, float, int, int, float, float]] = []
        blocked = tuple(angle for blocked_speed, angle in crashed_angles if abs(blocked_speed - speed) < 0.1)
        for i, angle in enumerate(phase_angles):
            if any(abs((angle - blocked_angle + 180.0) % 360.0 - 180.0) <= 1.4 for blocked_angle in blocked):
                continue
            result = res_arr[i]
            if 0 <= result.target_index < ne and result.miss < 200.0 and result.slingshots >= context.min_slingshots:
                target = context.enemies[result.target_index]
                distance = math.hypot(target.x - ox, target.y - oy)
                t_bonus = enemy_weights[result.target_index] if result.target_index < len(enemy_weights) else 0.0
                speed_corridors.append((max(0.0, result.miss - PLAYER_RADIUS) + speed * 0.5 + result.flight_frames * 0.045 + (distance * 0.02 if np < 20 else 0.0) - t_bonus, angle, result.target_index, result.slingshots, result.flight_frames, result.miss))
        speed_corridors.sort()
        finalists: list[tuple[float, float, int, int, float, float]] = []
        qualifying_corridors = [candidate for candidate in speed_corridors if candidate[5] < 42.0]
        for candidate in qualifying_corridors:
            separated = all(abs((candidate[1] - finalist[1] + 180.0) % 360.0 - 180.0) > 1.2 for finalist in finalists)
            distinct_target = all(candidate[2] != finalist[2] for finalist in finalists)
            if len(finalists) < 10 and (separated or distinct_target):
                finalists.append(candidate)
        speed_best: tuple[float, float, float, bool, ShotPlan, float] | None = None
        for _, base_ang, tidx, coarse_s, coarse_f, _ in finalists:
            target_dist = math.hypot(context.enemies[tidx].x - ox, context.enemies[tidx].y - oy)
            stage2_step = max(0.01, min(0.08, math.degrees(math.atan2(PLAYER_RADIUS, max(target_dist, PLAYER_RADIUS))) * 0.5))
            stage2_offsets = tuple(k * stage2_step * 1.5 for k in range(-4, 5))
            med_unwrapped = [base_ang + offset for offset in stage2_offsets]
            med_arr = (ctypes.c_double * len(stage2_offsets))(*(angle % 360.0 for angle in med_unwrapped))
            med_results = (_CEvalResult * len(stage2_offsets))()
            max_f_exact = min(1998.0, coarse_f + 45.0)
            _FASTSIM.eval_informed_batch(ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm, ctypes.c_int(ne), ex, ey, ctypes.c_int(-1), ctypes.c_int(len(stage2_offsets)), med_arr, ctypes.c_double(speed), ctypes.c_double(0.25), ctypes.c_double(max_f_exact), ctypes.c_int(context.min_slingshots), ctypes.c_int(0), med_results)
            valid = [(med_results[k].miss, med_unwrapped[k], med_results[k].flight_frames, med_results[k].slingshots, med_results[k].target_index) for k in range(len(stage2_offsets)) if med_results[k].miss < 1e20 and med_results[k].target_index == tidx and med_results[k].slingshots >= context.min_slingshots]
            if not valid:
                continue
            _, center_ang, win_f, _, _ = min(valid)
            if is_focused and min(valid)[0] > 18.0:
                continue
            step_span = stage2_step * 1.1
            fine_offsets = (-step_span, -step_span * 0.25, 0.0, step_span * 0.25, step_span)
            max_f_fine = min(1998.0, min(valid)[2] + 10.0)
            fine_results = (_CEvalResult * len(fine_offsets))()
            _FASTSIM.eval_informed_batch(
                ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm,
                ctypes.c_int(ne), ex, ey, ctypes.c_int(tidx), ctypes.c_int(len(fine_offsets)),
                (ctypes.c_double * len(fine_offsets))(*((center_ang + offset) % 360.0 for offset in fine_offsets)),
                ctypes.c_double(speed), ctypes.c_double(0.04), ctypes.c_double(max_f_fine), ctypes.c_int(context.min_slingshots), ctypes.c_int(0), fine_results,
            )
            samples = [
                (center_ang + offset, fine_results[k].signed_miss, fine_results[k].miss,
                 fine_results[k].slingshots, fine_results[k].flight_frames, fine_results[k].target_index)
                for k, offset in enumerate(fine_offsets)
                if math.isfinite(fine_results[k].miss)
                and math.isfinite(fine_results[k].signed_miss)
                and fine_results[k].miss < 1e20
                and fine_results[k].target_index == tidx
                and fine_results[k].slingshots >= context.min_slingshots
                and not any(abs(((center_ang + offset - bad + 180.0) % 360.0) - 180.0) <= 1.4 for bad in blocked)
            ]
            bracket_samples = [
                (
                    center_ang + offset,
                    fine_results[k].signed_miss
                    if math.isfinite(fine_results[k].miss)
                    and math.isfinite(fine_results[k].signed_miss)
                    and fine_results[k].miss < 1e20
                    and fine_results[k].target_index == tidx
                    and fine_results[k].slingshots >= context.min_slingshots
                    and not any(abs(((center_ang + offset - bad + 180.0) % 360.0) - 180.0) <= 1.4 for bad in blocked)
                    else None,
                )
                for k, offset in enumerate(fine_offsets)
            ]
            evaluations = 0
            while evaluations < 6:
                if not samples:
                    break
                samples.sort(key=lambda sample: sample[2])
                if samples[0][2] <= 0.03:
                    break
                bracket = _select_secant_bracket(tuple(bracket_samples))
                if bracket is None:
                    break
                best_miss_before = samples[0][2]
                tried = tuple(angle for angle, _ in bracket_samples)
                retry_angles = _secant_retry_angles(bracket, tried)[: 6 - evaluations]
                if not retry_angles:
                    break
                made_progress = False
                for next_angle in retry_angles:
                    if any(abs((next_angle - bad + 180.0) % 360.0 - 180.0) <= 1.4 for bad in blocked):
                        bracket_samples.append((next_angle, None))
                        continue
                    next_result = (_CEvalResult * 1)()
                    _FASTSIM.eval_informed_batch(
                        ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm,
                        ctypes.c_int(ne), ex, ey, ctypes.c_int(tidx), ctypes.c_int(1),
                        (ctypes.c_double * 1)(next_angle % 360.0), ctypes.c_double(speed), ctypes.c_double(0.04),
                        ctypes.c_double(max_f_fine), ctypes.c_int(context.min_slingshots), ctypes.c_int(0), next_result,
                    )
                    evaluations += 1
                    r = next_result[0]
                    eligible = (
                        math.isfinite(r.miss)
                        and math.isfinite(r.signed_miss)
                        and r.miss < 1e20
                        and r.target_index == tidx
                        and r.slingshots >= context.min_slingshots
                    )
                    bracket_samples.append((next_angle, r.signed_miss if eligible else None))
                    if eligible:
                        samples.append((next_angle, r.signed_miss, r.miss, r.slingshots, r.flight_frames, r.target_index))
                        if r.miss < best_miss_before:
                            made_progress = True
                            break
                if not made_progress:
                    break
            if not samples:
                continue
            samples.sort(key=lambda sample: sample[2])
            win_ang, _, win_miss, win_s, win_f, win_tidx = samples[0]
            if win_tidx != tidx or win_miss > PLAYER_RADIUS or win_s < context.min_slingshots:
                continue

            bracket_angles = tuple(win_ang + offset for offset in _WINDOW_BRACKET_OFFSETS)
            bracket_results = (_CEvalResult * len(_WINDOW_BRACKET_OFFSETS))()
            max_f_fine = min(1998.0, win_f + 10.0)
            _FASTSIM.eval_informed_batch(ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm, ctypes.c_int(ne), ex, ey, ctypes.c_int(-1), ctypes.c_int(len(_WINDOW_BRACKET_OFFSETS)), (ctypes.c_double * len(_WINDOW_BRACKET_OFFSETS))(*(angle % 360.0 for angle in bracket_angles)), ctypes.c_double(speed), ctypes.c_double(0.04), ctypes.c_double(max_f_fine), ctypes.c_int(context.min_slingshots), ctypes.c_int(0), bracket_results)
            ordered = sorted(
                [(angle, result) for angle, result in zip(bracket_angles, bracket_results, strict=True)]
                + [(win_ang, None)], key=lambda pair: pair[0],
            )
            center_index = next(i for i, (angle, _) in enumerate(ordered) if angle == win_ang)
            left = right = center_index
            def valid_window_sample(item: tuple[float, _CEvalResult | None]) -> bool:
                result = item[1]
                return result is not None and result.target_index == win_tidx and result.miss <= PLAYER_RADIUS and result.slingshots >= context.min_slingshots
            while left > 0 and valid_window_sample(ordered[left - 1]):
                left -= 1
            while right + 1 < len(ordered) and valid_window_sample(ordered[right + 1]):
                right += 1
            lo_off, hi_off = ordered[left][0] - win_ang, ordered[right][0] - win_ang
            width = hi_off - lo_off
            clearance = min(-lo_off, hi_off)
            wire_mid = round((win_ang + 0.5 * (lo_off + hi_off)) % 360.0, 4) % 360.0
            wire_orig = round(win_ang % 360.0, 4) % 360.0
            wire_angles = (wire_mid, wire_orig)
            wire = (_CEvalResult * 2)()
            _FASTSIM.eval_informed_batch(ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm, ctypes.c_int(ne), ex, ey, ctypes.c_int(-1), ctypes.c_int(2), (ctypes.c_double * 2)(*wire_angles), ctypes.c_double(speed), ctypes.c_double(0.04), ctypes.c_double(min(1998.0, win_f + 10.0)), ctypes.c_int(context.min_slingshots), ctypes.c_int(0), wire)
            if width <= 0.0:
                jitter = math.degrees(math.atan2(1.5e-4, max(PLAYER_RADIUS, win_f * speed)))
                neighbor = (_CEvalResult * 2)()
                neighbors = (win_ang - jitter, win_ang + jitter)
                _FASTSIM.eval_informed_batch(ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm, ctypes.c_int(ne), ex, ey, ctypes.c_int(-1), ctypes.c_int(2), (ctypes.c_double * 2)(*(a % 360.0 for a in neighbors)), ctypes.c_double(speed), ctypes.c_double(0.04), ctypes.c_double(min(1998.0, win_f + 10.0)), ctypes.c_int(context.min_slingshots), ctypes.c_int(0), neighbor)
                neighbor_worst_miss = max((r.miss if r.target_index == tidx and r.miss < 1e20 else math.inf for r in neighbor), default=math.inf)
                if neighbor_worst_miss >= PLAYER_RADIUS:
                    continue
            verified_index = next((i for i in range(2) if wire[i].miss <= PLAYER_RADIUS and wire[i].target_index == tidx and wire[i].slingshots >= context.min_slingshots), None)
            if verified_index is None:
                continue
            verified_angle, verified = wire_angles[verified_index], wire[verified_index]
            plan = ShotPlan(verified_angle % 360.0, speed, False, context.enemies[verified.target_index], verified.slingshots, verified.flight_frames)
            any_slow = (
                speed in (6.0, 7.0) and verified.flight_frames > 36.0 and energy >= 10.0
                or speed == 8.0 and verified.flight_frames > 54.0 and energy >= 14.0
                or speed == 10.0 and verified.flight_frames > 72.0 and energy >= 22.0
                or speed <= 12.0 and verified.flight_frames > 60.0 and energy >= 45.0
            )
            t_bonus = enemy_weights[verified.target_index] if verified.target_index < len(enemy_weights) else 0.0
            cost = 14.0 / max(0.04, width + 0.03) + max(0.0, verified.miss - 1.2) * 1.5 + speed * (0.65 if any_slow else 0.42) + verified.flight_frames * (0.095 if any_slow else 0.05) - t_bonus
            found_valid = True
            verified_candidate = (cost, width, clearance, any_slow, plan, verified.miss)
            verified_finalists.append((cost, plan))
            if speed_best is None or cost < speed_best[0]:
                speed_best = verified_candidate
            if best_verified is None or cost < best_verified[0]:
                best_verified = verified_candidate
        if best_verified is not None:
            _, width, clearance, any_slow, plan, miss = best_verified
            if width >= 0.32 and clearance >= 0.16 and miss <= 1.5 and not any_slow:
                break
        if found_valid and checked_speeds >= 3:
            break
    if verified_finalists:
        wire_seeds: list[EvaluationInput] = []
        for _, plan in sorted(verified_finalists, key=lambda item: item[0]):
            target_key = (plan.target.x, plan.target.y)
            if any(
                seed.speed == plan.speed and seed.angle == plan.angle and seed.target == target_key
                for seed in wire_seeds
            ):
                continue
            wire_seeds.append(EvaluationInput(
                plan.angle,
                plan.speed,
                target_key,
                context.min_slingshots,
                min(1998, max(24, math.ceil(plan.flight_frames + 15.0))),
            ))
            if len(wire_seeds) == 2:
                break

        def evaluate_focused_wire(candidate: EvaluationInput) -> EvaluationResult:
            if candidate.speed < 5.0:
                return EvaluationResult(math.inf, math.inf, 0.0, 0.0, candidate.target, context.min_slingshots)
            target_index = next(
                index for index, enemy in enumerate(context.enemies)
                if (enemy.x, enemy.y) == candidate.target
            )
            result = (_CEvalResult * 1)()
            _FASTSIM.eval_informed_batch(
                ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm,
                ctypes.c_int(ne), ex, ey, ctypes.c_int(target_index), ctypes.c_int(1),
                (ctypes.c_double * 1)(candidate.angle), ctypes.c_double(candidate.speed),
                ctypes.c_double(0.04), ctypes.c_double(candidate.horizon_frames),
                ctypes.c_int(context.min_slingshots), ctypes.c_int(0), result,
            )
            evaluated = result[0]
            actual_target = context.enemies[evaluated.target_index] if 0 <= evaluated.target_index < ne else Point(math.inf, math.inf)
            return EvaluationResult(
                evaluated.signed_miss,
                evaluated.miss if evaluated.miss < 1e20 else math.inf,
                evaluated.confidence,
                evaluated.flight_frames,
                (actual_target.x, actual_target.y),
                evaluated.slingshots,
            )

        def evaluate_focused_wire_batch(batch_candidates: tuple[EvaluationInput, ...]) -> tuple[EvaluationResult, ...]:
            if not hasattr(_FASTSIM, "eval_informed_multi_dt004"):
                return tuple(evaluate_focused_wire(candidate) for candidate in batch_candidates)
            n_items = len(batch_candidates)
            ang_a = (ctypes.c_double * n_items)(*(c.angle for c in batch_candidates))
            spd_a = (ctypes.c_double * n_items)(*(max(5.0, c.speed) for c in batch_candidates))
            hor_a = (ctypes.c_double * n_items)(*(float(c.horizon_frames) for c in batch_candidates))
            res_a = (_CEvalResult * n_items)()
            _FASTSIM.eval_informed_multi_dt004(
                ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm,
                ctypes.c_int(ne), ex, ey, ctypes.c_int(n_items), ang_a, spd_a, hor_a,
                ctypes.c_int(context.min_slingshots), res_a,
            )
            out: list[EvaluationResult] = []
            for idx in range(n_items):
                if batch_candidates[idx].speed < 5.0:
                    out.append(EvaluationResult(math.inf, math.inf, 0.0, 0.0, batch_candidates[idx].target, context.min_slingshots))
                    continue
                ev = res_a[idx]
                actual_target = context.enemies[ev.target_index] if 0 <= ev.target_index < ne else Point(math.inf, math.inf)
                out.append(EvaluationResult(
                    ev.signed_miss,
                    ev.miss if ev.miss < 1e20 else math.inf,
                    ev.confidence,
                    ev.flight_frames,
                    (actual_target.x, actual_target.y),
                    ev.slingshots,
                ))
            return tuple(out)

        evaluate_focused_wire.batch = evaluate_focused_wire_batch  # type: ignore[attr-defined]
        refined = refine_wire_speed(
            RefinementRequest(
                tuple(wire_seeds), energy, context.min_slingshots, crashed_angles, max_enemy_dist
            ),
            evaluate_focused_wire,
        )
        if refined.plan is not None:
            target = Point(*refined.plan.target)
            source_plan = next((
                plan for _, plan in verified_finalists
                if plan.speed == refined.plan.speed
                and (plan.target.x, plan.target.y) == refined.plan.target
            ), None)
            flight = (
                source_plan.flight_frames if source_plan is not None else 0.0
            ) if refined.evaluation is None else refined.evaluation.flight_frames
            slingshots = (
                source_plan.slingshots if source_plan is not None else context.min_slingshots
            ) if refined.evaluation is None else refined.evaluation.slingshots
            return ShotPlan(refined.plan.angle, refined.plan.speed, False, target, slingshots, flight)
    return None if best_verified is None else best_verified[4]


def choose_informed_shot(
    context: AimContext,
    planets: tuple[Planet, ...],
    energy: float,
    min_slingshots: int | None = None,
    crashed_angles: tuple[tuple[float, float], ...] = (),
    collision_radii: tuple[float, ...] | None = None,
) -> ShotPlan | None:
    """Choose an exact-physics trajectory that slingshots around at least min_slingshots planets before hitting."""
    if not context.enemies:
        return None
    req_slingshots = context.min_slingshots if min_slingshots is None else min_slingshots
    if req_slingshots != context.min_slingshots:
        context = AimContext(context.origin, context.enemies, context.shot_number, req_slingshots)

    speeds = (
        affordable_speed_tiers(energy, min_slingshots=req_slingshots)
        if req_slingshots > 0
        else _available_speeds(energy)
    )
    if not speeds:
        return None

    if req_slingshots > 0:
        mean_radius = sum(p.radius for p in planets) / len(planets) if planets else 30.0
        mean_mass = sum(p.mass for p in planets) / len(planets) if planets else 2700.0
        v_flyby = math.sqrt(mean_mass / max(1.0, 1.25 * mean_radius * SLINGSHOT_MIN_BEND * req_slingshots))
        min_speed = min(speeds)
        ordered_speeds = tuple(sorted(speeds, key=lambda s:
            abs(math.log(max(5.0, s) / max(5.0, v_flyby)))
            + (0.22 * max(0.0, 15.0 - s) / 5.0 if req_slingshots <= 2 and s <= 15.0 else 0.0)
            + (0.25 if s == 12.0 and req_slingshots <= 2 else 0.0)
            + (0.35 * (10.0 - s) if s < 10.0 else 0.0)
            + (0.45 if len(context.enemies) > 1 and energy - s < min_speed else 0.0)
            + (0.65 if s >= 20.0 else 0.0)
        ))
    else:
        min_enemy_dist = min(math.hypot(e.x - context.origin.x, e.y - context.origin.y) for e in context.enemies)
        low_first = energy < 10.0 or min_enemy_dist <= 320.0
        speed_order = (
            (6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 40.0, 50.0, 5.0, 25.0)
            if low_first
            else (8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 40.0, 50.0, 5.0, 25.0)
        )
        ordered_speeds = tuple(s for s in speed_order if s <= energy) or speeds

    if req_slingshots == 0 and _FASTSIM is not None:
        focused_angles = _focused_direct_angles(context, planets)
        focused_plan = _search_informed_speed_phase(context, planets, focused_angles, ordered_speeds, True, energy, crashed_angles, collision_radii)
        if focused_plan is not None:
            return focused_plan
        full_angles = _candidate_angles(context, planets, 0)
        full_plan = _search_informed_speed_phase(context, planets, full_angles, ordered_speeds, False, energy, crashed_angles, collision_radii)
        if full_plan is not None:
            return full_plan
        if not low_first and energy >= 8.0:
            return _search_informed_speed_phase(context, planets, focused_angles, tuple(s for s in (6.0, 7.0) if s <= energy), True, energy, crashed_angles, collision_radii) or _search_informed_speed_phase(context, planets, full_angles, tuple(s for s in (6.0, 7.0) if s <= energy), False, energy, crashed_angles, collision_radii)
        return None

    candidates = (
        _focused_direct_angles(context, planets)
        if req_slingshots == 0 and _FASTSIM is not None
        else _candidate_angles(context, planets, req_slingshots)
    )
    ox, oy = context.origin.x, context.origin.y

    if _FASTSIM is not None:
        np = len(planets)
        D_NP = ctypes.c_double * max(1, np)
        col_r = collision_radii if collision_radii is not None and len(collision_radii) == np else tuple(p.radius for p in planets)
        px = D_NP(*(p.x for p in planets))
        py = D_NP(*(p.y for p in planets))
        pr = D_NP(*col_r)
        pr_sq = D_NP(*(r * r for r in col_r))
        pm = D_NP(*(p.mass for p in planets))
        active_ne = len(context.enemies)
        all_enemies = (*context.enemies, *context.blocked_enemies) if req_slingshots > 0 and context.blocked_enemies else context.enemies
        ne = len(all_enemies)
        D_NE = ctypes.c_double * max(1, ne)
        ex = D_NE(*(e.x for e in all_enemies))
        ey = D_NE(*(e.y for e in all_enemies))
        enemy_weights = context.enemy_weights

        if req_slingshots > 0 and len(candidates) > 1400:
            stride = 3 if req_slingshots <= 2 else 2
            tier1_candidates = candidates[::stride]
            tier1_set = set(tier1_candidates)
            tier2_candidates = tuple(a for a in candidates if a not in tier1_set)
            angle_tiers = (tier1_candidates, tier2_candidates) if tier2_candidates else (tier1_candidates,)
        else:
            angle_tiers = (candidates,)

        corridors: list[tuple[bool, float, float, float, int, int, float]] = []
        best_exact: tuple[bool, float, float, float, int, int, float, float] | None = None
        exact_finalists: list[tuple[bool, float, float, float, int, int, float, float]] = []
        ff_weight = 0.05 if req_slingshots > 0 else 0.045
        exact_horizon_cap = 1998.0 if req_slingshots > 0 else 1500.0
        s2_dense_offs = (
            tuple(k * 0.02 for k in range(-20, 21))
            + tuple(k * 0.08 for k in range(-18, -5))
            + tuple(k * 0.08 for k in range(6, 19))
            + (-3.5, -3.0, -2.5, -2.0, -1.7, 1.7, 2.0, 2.5, 3.0, 3.5)
        )
        fine_offs = (
            tuple(k * 0.001 for k in range(-5, 6))
            + (-0.015, -0.010, -0.007, 0.007, 0.010, 0.015, -0.03, 0.03, -0.06, 0.06, -0.10, 0.10, -0.15, 0.15)
        )

        def _refine_corridor_list(speed_finalists: list[tuple[bool, float, float, float, int, int, float]]) -> None:
            nonlocal best_exact
            for _, _, spd, base_ang, tidx, coarse_s, coarse_f in speed_finalists:
                if len(exact_finalists) >= 2:
                    break
                # Stage 2: dense sweep at dt=0.25 with exact planet gravity
                med_unwrapped = list(_filter_blocked_angles(
                    tuple(base_ang + off for off in s2_dense_offs), spd, crashed_angles
                ))
                if not med_unwrapped:
                    continue
                nm = len(med_unwrapped)
                med_arr = (ctypes.c_double * nm)(*(u % 360.0 for u in med_unwrapped))
                m_res = (_CEvalResult * nm)()
                max_f_exact = min(exact_horizon_cap, coarse_f + 45.0)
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
                s2_ordered: list[tuple[float, float, float, float, int]] = []
                for k in range(nm):
                    if (
                        math.isfinite(m_res[k].miss)
                        and m_res[k].miss < 1e20
                        and m_res[k].target_index == tidx
                        and m_res[k].slingshots >= req_slingshots
                    ):
                        if math.isfinite(m_res[k].signed_miss):
                            s2_ordered.append((med_unwrapped[k], m_res[k].signed_miss, m_res[k].miss, m_res[k].flight_frames, m_res[k].slingshots))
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
                center_flight = best_m[4]
                # Sign-crossing detection catches narrow multi-slingshot hit windows between Stage-2 samples.
                if req_slingshots >= 2 and best_m[2] > PLAYER_RADIUS and len(s2_ordered) >= 2:
                    s2_ordered.sort(key=lambda item: item[0])
                    best_cross: tuple[float, float, float] | None = None
                    for left_s, right_s in zip(s2_ordered, s2_ordered[1:]):
                        if left_s[1] * right_s[1] < 0.0 and (right_s[0] - left_s[0]) <= 0.25:
                            span_miss = abs(left_s[1]) + abs(right_s[1])
                            t_interp = abs(left_s[1]) / max(1e-9, span_miss)
                            cross_ang = left_s[0] + t_interp * (right_s[0] - left_s[0])
                            cross_f = max(left_s[3], right_s[3])
                            if best_cross is None or span_miss < best_cross[0]:
                                best_cross = (span_miss, cross_ang, cross_f)
                    if best_cross is not None:
                        center_ang = best_cross[1]
                        center_flight = best_cross[2]

                max_f_fine = min(exact_horizon_cap, center_flight + 30.0)
                focus_tidx = best_m[6]
                # Stage 3: micro-bracket + secant root-finding at exact server substep dt=0.04!
                fine_pairs = tuple(
                    (offset, center_ang + offset)
                    for offset in fine_offs
                    if _filter_blocked_angles((center_ang + offset,), spd, crashed_angles)
                )
                if not fine_pairs:
                    continue
                nf = len(fine_pairs)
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
                    (ctypes.c_double * nf)(*(angle % 360.0 for _, angle in fine_pairs)),
                    ctypes.c_double(spd),
                    ctypes.c_double(0.04),
                    ctypes.c_double(max_f_fine),
                    ctypes.c_int(req_slingshots),
                    ctypes.c_int(0),
                    f_res,
                )
                samples: list[tuple[float, float, float, int, float, int]] = []
                bracket_samples: list[tuple[float, float | None]] = []
                fine_result_index = 0
                for o in fine_offs:
                    absolute_angle = center_ang + o
                    if not _filter_blocked_angles((absolute_angle,), spd, crashed_angles):
                        bracket_samples.append((absolute_angle, None))
                        continue
                    k = fine_result_index
                    fine_result_index += 1
                    eligible = (
                        math.isfinite(f_res[k].miss)
                        and math.isfinite(f_res[k].signed_miss)
                        and f_res[k].miss < 1e20
                        and f_res[k].target_index == tidx
                        and f_res[k].slingshots >= req_slingshots
                    )
                    bracket_samples.append((center_ang + o, f_res[k].signed_miss if eligible else None))
                    if eligible:
                        samples.append((center_ang + o, f_res[k].signed_miss, f_res[k].miss, f_res[k].slingshots, f_res[k].flight_frames, f_res[k].target_index))

                evaluations = 0
                while evaluations < 5:
                    if not samples:
                        break
                    samples.sort(key=lambda s: s[2])
                    if samples[0][2] <= 0.04:
                        break
                    bracket = _select_secant_bracket(tuple(bracket_samples))
                    if bracket is None:
                        break
                    proposals = _secant_retry_angles(bracket, tuple(angle for angle, _ in bracket_samples))
                    retry_angles = _filter_blocked_angles(proposals, spd, crashed_angles)[: 5 - evaluations]
                    for blocked_angle in proposals:
                        if not _filter_blocked_angles((blocked_angle,), spd, crashed_angles):
                            bracket_samples.append((blocked_angle, None))
                    if not retry_angles:
                        break
                    best_miss_before = samples[0][2]
                    made_progress = False
                    for nxt in retry_angles:
                        r1 = (_CEvalResult * 1)()
                        a1 = (ctypes.c_double * 1)(nxt % 360.0)
                        _FASTSIM.eval_informed_batch(
                            ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm,
                            ctypes.c_int(ne), ex, ey, ctypes.c_int(focus_tidx), ctypes.c_int(1), a1,
                            ctypes.c_double(spd), ctypes.c_double(0.04), ctypes.c_double(max_f_fine),
                            ctypes.c_int(req_slingshots), ctypes.c_int(0), r1,
                        )
                        evaluations += 1
                        eligible = (
                            math.isfinite(r1[0].miss)
                            and math.isfinite(r1[0].signed_miss)
                            and r1[0].miss < 1e20
                            and r1[0].target_index == focus_tidx
                            and r1[0].slingshots >= req_slingshots
                        )
                        bracket_samples.append((nxt, r1[0].signed_miss if eligible else None))
                        if eligible:
                            samples.append((nxt, r1[0].signed_miss, r1[0].miss, r1[0].slingshots, r1[0].flight_frames, r1[0].target_index))
                            if r1[0].miss < best_miss_before:
                                made_progress = True
                                break
                    if not made_progress:
                        break

                if samples:
                    samples.sort(key=lambda s: s[2])
                    win_ang, _, win_miss, win_s, win_f, win_tidx = samples[0]
                    neighbor_worst_miss = 0.0
                    if req_slingshots == 0:
                        neighbor_angles = (win_ang - 0.004, win_ang + 0.004)
                        neighbor_results = (_CEvalResult * 2)()
                        _FASTSIM.eval_informed_batch(
                            ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm,
                            ctypes.c_int(ne), ex, ey, ctypes.c_int(win_tidx), ctypes.c_int(2),
                            (ctypes.c_double * 2)(*(a % 360.0 for a in neighbor_angles)), ctypes.c_double(spd),
                            ctypes.c_double(0.04), ctypes.c_double(max_f_fine), ctypes.c_int(0), ctypes.c_int(0), neighbor_results,
                        )
                        neighbor_worst_miss = max(
                            (r.miss if r.miss < 1e20 else math.inf for r in neighbor_results), default=math.inf
                        )
                        if win_miss > PLAYER_RADIUS - 0.15 or neighbor_worst_miss > 4.0:
                            continue
                    speed_cost = spd * (0.50 if req_slingshots == 0 else 0.10)
                    t_bonus = enemy_weights[win_tidx] if win_tidx < len(enemy_weights) else 0.0
                    cost = max(0.0, win_miss - PLAYER_RADIUS) + speed_cost + win_f * ff_weight - t_bonus
                    cand_e = (win_miss > PLAYER_RADIUS, cost, spd, win_ang % 360.0, win_tidx, win_s, win_f, win_miss)
                    if (req_slingshots > 0 and win_miss <= PLAYER_RADIUS) or (
                        req_slingshots == 0 and win_miss <= PLAYER_RADIUS - 0.15
                    ):
                        exact_finalists.append(cand_e)
                    if best_exact is None or cand_e < best_exact:
                        best_exact = cand_e
                    if win_miss <= 0.8 and win_f <= 300.0 and (req_slingshots > 0 or neighbor_worst_miss <= 3.85):
                        break

        cache_enabled = bool(planets) and type(_FASTSIM).__name__ == "CDLL"
        cache_hit_sufficient = False
        if req_slingshots > 0 and cache_enabled:
            cached_finalists: list[tuple[bool, float, float, float, int, int, float]] = []
            for tidx, enemy_pt in enumerate(context.enemies):
                t_bonus = enemy_weights[tidx] if tidx < len(enemy_weights) else 0.0
                entries = _SLINGSHOT_CORRIDOR_CACHE.get((context.origin, planets, req_slingshots, enemy_pt), ())
                for base_cost, speed, angle, sling_count, flight in entries:
                    if speed not in ordered_speeds or any(abs((angle-bang+180.0)%360.0-180.0) <= 1.4 for crash_speed, bang in crashed_angles if abs(crash_speed-speed)<0.1):
                        continue
                    cached_finalists.append((False, base_cost - t_bonus, speed, angle, tidx, sling_count, flight))
            if cached_finalists:
                cached_finalists.sort()
                diverse_cached: list[tuple[bool, float, float, float, int, int, float]] = []
                for c in cached_finalists:
                    if all(c[4] != f[4] for f in diverse_cached):
                        diverse_cached.append(c)
                    if len(diverse_cached) >= 6:
                        break
                for c in cached_finalists:
                    if len(diverse_cached) >= 6:
                        break
                    if all(c[4] != f[4] or c[2] != f[2] or abs((c[3] - f[3] + 180.0) % 360.0 - 180.0) >= 2.0 for f in diverse_cached):
                        diverse_cached.append(c)
                _refine_corridor_list(diverse_cached)
                if exact_finalists:
                    best_f = min(exact_finalists)
                    target_pt = context.enemies[best_f[4]]
                    l_planet = math.sqrt(BATTLEFIELD_W * BATTLEFIELD_H / max(1, len(planets)))
                    orbital_detour = req_slingshots * (l_planet + math.pi * ((mean_radius if req_slingshots > 0 else 30.0) + SLINGSHOT_FLYBY_MARGIN))
                    expected_ff = (math.hypot(target_pt.x - ox, target_pt.y - oy) + orbital_detour) / max(5.0, best_f[2])
                    if best_f[7] <= 0.65 * PLAYER_RADIUS and best_f[6] <= max(260.0, 1.45 * expected_ff):
                        cache_hit_sufficient = True
        speeds_since_hit = 0
        for tier_idx, tier_angles in enumerate(angle_tiers):
            if cache_hit_sufficient or (tier_idx > 0 and exact_finalists):
                break
            n_ang = len(tier_angles)
            ang_arr = (ctypes.c_double * n_ang)(*tier_angles)
            tier_speeds = ordered_speeds if tier_idx == 0 else ordered_speeds[:6]
            for speed in tier_speeds:
                max_f = (
                    min(220.0, max(math.hypot(e.x - ox, e.y - oy) for e in context.enemies) / speed * 2.2 + 75.0)
                    if req_slingshots == 0
                    else float(_planning_frames(ShotTrajectory(context, speed)))
                )
                res_arr = (_CEvalResult * n_ang)()
                stage1_dt = 0.50 if req_slingshots == 0 or req_slingshots >= 4 else 1.0
                stage1_grid = 0 if req_slingshots == 0 else 1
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
                miss_cap = 280.0 if req_slingshots > 0 else 200.0
                blocked_for_speed = tuple(ang for spd, ang in crashed_angles if abs(spd - speed) < 0.1)
                speed_corridors: list[tuple[bool, float, float, float, int, int, float]] = []
                for i in range(n_ang):
                    ang = tier_angles[i]
                    if any(abs((ang - bang + 180.0) % 360.0 - 180.0) <= 1.4 for bang in blocked_for_speed):
                        continue
                    r = res_arr[i]
                    if r.miss < miss_cap and 0 <= r.target_index < active_ne and r.slingshots >= req_slingshots:
                        t_pt = context.enemies[r.target_index]
                        dist_to_t = math.hypot(t_pt.x - ox, t_pt.y - oy)
                        dist_pen = dist_to_t * 0.02 if np < 20 else 0.0
                        extra_s_pen = max(0, r.slingshots - req_slingshots) * 16.0 if req_slingshots > 0 else 0.0
                        speed_cost = speed * (0.50 if req_slingshots == 0 else 0.10)
                        t_bonus = enemy_weights[r.target_index] if r.target_index < len(enemy_weights) else 0.0
                        cost = max(0.0, r.miss - PLAYER_RADIUS) + speed_cost + r.flight_frames * ff_weight + dist_pen + extra_s_pen - t_bonus
                        entry = (r.miss > PLAYER_RADIUS, cost, speed, ang, r.target_index, r.slingshots, r.flight_frames)
                        corridors.append(entry)
                        if r.miss <= 65.0:
                            speed_corridors.append(entry)

                if speed_corridors:
                    speed_corridors.sort()
                    speed_finalists: list[tuple[bool, float, float, float, int, int, float]] = []
                    for c in speed_corridors:
                        if all(c[4] != f[4] for f in speed_finalists):
                            speed_finalists.append(c)
                        if len(speed_finalists) >= 4:
                            break
                    if cache_enabled and req_slingshots > 0:
                        for tidx, enemy_pt in enumerate(context.enemies):
                            top_enemy = [c for c in speed_corridors if c[4] == tidx][:3]
                            if top_enemy:
                                t_bonus_store = enemy_weights[tidx] if tidx < len(enemy_weights) else 0.0
                                cache_key = (context.origin, planets, req_slingshots, enemy_pt)
                                _SLINGSHOT_CORRIDOR_CACHE[cache_key] = [(c[1] + t_bonus_store, c[2], c[3], c[5], c[6]) for c in top_enemy]
                                _SLINGSHOT_CORRIDOR_CACHE.move_to_end(cache_key)
                                while len(_SLINGSHOT_CORRIDOR_CACHE) > 256:
                                    _SLINGSHOT_CORRIDOR_CACHE.popitem(last=False)
                    for c in speed_corridors:
                        if len(speed_finalists) >= 4:
                            break
                        if all(abs((c[3] - f[3] + 180.0) % 360.0 - 180.0) >= 2.0 for f in speed_finalists):
                            speed_finalists.append(c)
                    _refine_corridor_list(speed_finalists)

                if exact_finalists:
                    best_f = min(exact_finalists)
                    target_pt = context.enemies[best_f[4]]
                    l_planet = math.sqrt(BATTLEFIELD_W * BATTLEFIELD_H / max(1, len(planets)))
                    orbital_detour = req_slingshots * (l_planet + math.pi * ((mean_radius if req_slingshots > 0 else 30.0) + SLINGSHOT_FLYBY_MARGIN))
                    expected_ff = (math.hypot(target_pt.x - ox, target_pt.y - oy) + orbital_detour) / max(5.0, best_f[2])
                    if best_f[7] <= 0.65 * PLAYER_RADIUS and best_f[6] <= max(260.0, 1.45 * expected_ff):
                        break
                    speeds_since_hit += 1
                    if (speeds_since_hit >= 1 and best_f[7] <= 0.8 * PLAYER_RADIUS) or speeds_since_hit >= 2:
                        break

        if not exact_finalists and corridors:
            corridors.sort()
            max_finalists = 6 if req_slingshots > 0 else 4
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
            _refine_corridor_list(finalists)

        if not corridors and not exact_finalists:
            return None

        if exact_finalists:
            wire_seeds: list[EvaluationInput] = []
            for finalist in sorted(exact_finalists):
                _is_miss, _cost_value, finalist_speed, finalist_angle, target_index, _s_count, flight, _miss_value = finalist
                if any(
                    seed.target == (context.enemies[target_index].x, context.enemies[target_index].y)
                    and seed.speed == finalist_speed
                    and seed.angle == finalist_angle
                    for seed in wire_seeds
                ):
                    continue
                horizon = (
                    constrained_horizon_frames(
                        max(math.hypot(enemy.x - ox, enemy.y - oy) for enemy in context.enemies),
                        finalist_speed,
                        min_slingshots=req_slingshots,
                    )
                    if req_slingshots > 0
                    else min(1500, max(120, math.ceil(flight + 30.0)))
                )
                wire_seeds.append(EvaluationInput(
                    finalist_angle,
                    finalist_speed,
                    (context.enemies[target_index].x, context.enemies[target_index].y),
                    req_slingshots,
                    horizon,
                ))
                if len(wire_seeds) == 2:
                    break

            def evaluate_wire(candidate: EvaluationInput) -> EvaluationResult:
                if candidate.speed < 5.0:
                    return EvaluationResult(math.inf, math.inf, 0.0, 0.0, candidate.target, req_slingshots)
                candidate_target = next(
                    index for index, enemy in enumerate(context.enemies)
                    if (enemy.x, enemy.y) == candidate.target
                )
                result = (_CEvalResult * 1)()
                _FASTSIM.eval_informed_batch(
                    ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm,
                    ctypes.c_int(ne), ex, ey, ctypes.c_int(candidate_target), ctypes.c_int(1),
                    (ctypes.c_double * 1)(candidate.angle), ctypes.c_double(candidate.speed),
                    ctypes.c_double(0.04), ctypes.c_double(candidate.horizon_frames),
                    ctypes.c_int(req_slingshots), ctypes.c_int(0), result,
                )
                outcome = result[0]
                actual_target = context.enemies[outcome.target_index] if 0 <= outcome.target_index < active_ne else Point(math.inf, math.inf)
                miss = outcome.miss if outcome.miss < 1e20 else math.inf
                return EvaluationResult(
                    outcome.signed_miss,
                    miss,
                    outcome.confidence,
                    outcome.flight_frames,
                    (actual_target.x, actual_target.y),
                    outcome.slingshots,
                )

            def evaluate_wire_batch(batch_candidates: tuple[EvaluationInput, ...]) -> tuple[EvaluationResult, ...]:
                if not hasattr(_FASTSIM, "eval_informed_multi_dt004"):
                    return tuple(evaluate_wire(candidate) for candidate in batch_candidates)
                n_items = len(batch_candidates)
                ang_a = (ctypes.c_double * n_items)(*(c.angle for c in batch_candidates))
                spd_a = (ctypes.c_double * n_items)(*(max(5.0, c.speed) for c in batch_candidates))
                hor_a = (ctypes.c_double * n_items)(*(float(c.horizon_frames) for c in batch_candidates))
                res_a = (_CEvalResult * n_items)()
                _FASTSIM.eval_informed_multi_dt004(
                    ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm,
                    ctypes.c_int(ne), ex, ey, ctypes.c_int(n_items), ang_a, spd_a, hor_a,
                    ctypes.c_int(req_slingshots), res_a,
                )
                out: list[EvaluationResult] = []
                for idx in range(n_items):
                    if batch_candidates[idx].speed < 5.0:
                        out.append(EvaluationResult(math.inf, math.inf, 0.0, 0.0, batch_candidates[idx].target, req_slingshots))
                        continue
                    outcome = res_a[idx]
                    actual_target = context.enemies[outcome.target_index] if 0 <= outcome.target_index < active_ne else Point(math.inf, math.inf)
                    miss = outcome.miss if outcome.miss < 1e20 else math.inf
                    out.append(EvaluationResult(
                        outcome.signed_miss,
                        miss,
                        outcome.confidence,
                        outcome.flight_frames,
                        (actual_target.x, actual_target.y),
                        outcome.slingshots,
                    ))
                return tuple(out)

            evaluate_wire.batch = evaluate_wire_batch  # type: ignore[attr-defined]
            refined = refine_wire_speed(
                RefinementRequest(
                    tuple(wire_seeds), energy, req_slingshots, crashed_angles,
                    max(math.hypot(enemy.x - ox, enemy.y - oy) for enemy in context.enemies),
                ),
                evaluate_wire,
            )
            if refined.plan is None:
                if req_slingshots > 0:
                    return None
            else:
                target = Point(*refined.plan.target)
                flight = 0.0 if refined.evaluation is None else refined.evaluation.flight_frames
                slingshots = req_slingshots if refined.evaluation is None else refined.evaluation.slingshots
                return ShotPlan(refined.plan.angle, refined.plan.speed, False, target, slingshots, flight)

        if best_exact is not None:
            is_miss, cost, spd, ang, tidx, s_cnt, f_f, best_miss = best_exact
            if not _filter_blocked_angles((ang,), spd, crashed_angles):
                return None
            if req_slingshots == 0 and best_miss > PLAYER_RADIUS - 0.15:
                return None
            if not (req_slingshots > 0 and is_miss and best_miss > PLAYER_RADIUS):
                return ShotPlan(ang % 360.0, spd, False, context.enemies[tidx], s_cnt, f_f)
        if req_slingshots > 0:
            if corridors and best_exact is not None and best_exact[7] <= PLAYER_RADIUS:
                top_c = corridors[0]
                if _filter_blocked_angles((top_c[3],), top_c[2], crashed_angles):
                    return ShotPlan(top_c[3] % 360.0, top_c[2], False, context.enemies[top_c[4]], top_c[5], top_c[6])
            return None
        return None

    # Pure-Python fallback
    python_planets = (
        tuple(Planet(planet.x, planet.y, radius, planet.mass) for planet, radius in zip(planets, collision_radii, strict=True))
        if collision_radii is not None and len(collision_radii) == len(planets)
        else planets
    )
    choices = [
        (miss > PLAYER_RADIUS, max(0.0, miss - PLAYER_RADIUS) + speed * 0.1 + steps * 0.005, speed, angle, index)
        for speed in ordered_speeds
        for angle in candidates
        for miss, steps, index in (_known_trajectory_score(ShotTrajectory(context, speed), angle, python_planets),)
        if _filter_blocked_angles((angle,), speed, crashed_angles)
        if not math.isinf(miss) and (req_slingshots > 0 or miss <= PLAYER_RADIUS - 0.15)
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
    wire_seeds: list[tuple[float, EvaluationInput]] = []
    for offset in (0.0, -0.5, 0.5, -1.0, 1.0, -2.0, 2.0, -3.0, 3.0):
        for _, _, speed, angle, index in finalists_py:
            target_context = AimContext(context.origin, (context.enemies[index],), context.shot_number, req_slingshots)
            candidate = angle + offset
            if not _filter_blocked_angles((candidate,), speed, crashed_angles):
                continue
            miss, duration, _ = _known_trajectory_score(ShotTrajectory(target_context, speed, 0.04), candidate, python_planets)
            if miss <= (PLAYER_RADIUS - 0.15 if req_slingshots == 0 else PLAYER_RADIUS):
                horizon = (
                    constrained_horizon_frames(
                        max(math.hypot(enemy.x - context.origin.x, enemy.y - context.origin.y)
                            for enemy in context.enemies),
                        speed,
                        min_slingshots=req_slingshots,
                    )
                    if req_slingshots > 0
                    else _planning_frames(ShotTrajectory(target_context, speed))
                )
                wire_seeds.append((
                    miss + speed * 0.1 + duration * 0.005,
                    EvaluationInput(candidate, speed, (context.enemies[index].x, context.enemies[index].y),
                                    req_slingshots, horizon),
                ))
            if not math.isinf(miss):
                refined.append((miss + speed * 0.1 + duration * 0.005, speed, candidate, index))
    if wire_seeds:
        candidate_contexts = {
            (context.enemies[index].x, context.enemies[index].y): AimContext(
                context.origin, (context.enemies[index],), context.shot_number, req_slingshots
            )
            for _, _, _, _, index in finalists_py
        }

        def evaluate_known_wire(candidate: EvaluationInput) -> EvaluationResult:
            if candidate.speed < 5.0:
                return EvaluationResult(math.inf, math.inf, 0.0, 0.0, candidate.target, req_slingshots)
            target_context = candidate_contexts[candidate.target]
            miss, flight, target_index = _known_trajectory_score(
                ShotTrajectory(target_context, candidate.speed, 0.04, float(candidate.horizon_frames)),
                candidate.angle,
                python_planets,
            )
            target = target_context.enemies[target_index]
            valid = math.isfinite(miss)
            return EvaluationResult(
                0.0 if valid else math.inf,
                miss,
                1.0 if valid else 0.0,
                flight,
                (target.x, target.y),
                req_slingshots if valid else 0,
            )

        refined_wire = refine_wire_speed(
            RefinementRequest(
                tuple(candidate for _, candidate in sorted(wire_seeds, key=lambda item: item[0])[:2]),
                energy,
                req_slingshots,
                crashed_angles,
                max(math.hypot(enemy.x - context.origin.x, enemy.y - context.origin.y)
                    for enemy in context.enemies),
            ),
            evaluate_known_wire,
        )
        if refined_wire.plan is not None:
            target = Point(*refined_wire.plan.target)
            flight = 0.0 if refined_wire.evaluation is None else refined_wire.evaluation.flight_frames
            return ShotPlan(refined_wire.plan.angle, refined_wire.plan.speed, False, target, req_slingshots, flight)
        if req_slingshots > 0:
            return None
    if not refined:
        return None
    best_refined = min(refined)
    if req_slingshots > 0 and best_refined[0] > PLAYER_RADIUS + 2.0:
        return None
    _, speed, angle, index = best_refined
    return ShotPlan(angle % 360.0, speed, False, context.enemies[index], req_slingshots)
