"""Online gravity-field learning from publicly visible shot paths."""

from __future__ import annotations

import math
import ctypes
import glob
import hashlib
import os
import shutil
import subprocess
import tempfile
from array import array
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Protocol

if TYPE_CHECKING:
    from trajectory_fit import TrajectoryObservation

ARENA_AREA = 2_000_000.0
ARENA_ASPECT = 16.0 / 9.0
BATTLEFIELD_W = math.sqrt(ARENA_AREA * ARENA_ASPECT)
BATTLEFIELD_H = math.sqrt(ARENA_AREA / ARENA_ASPECT)

CELL_SIZE = 100.0
VOTE_BIN_SIZE = 60.0
FREE_SPACE_BIN = 20.0
MAX_ACCELERATION = 8.0
MIN_SOURCE_ACCELERATION = 0.12
PLANET_PLAYER_CLEARANCE = 4.0
SPAWN_POTENTIAL_EPSILON: Final[float] = 1e-6
SPAWN_POTENTIAL_BAND: Final[float] = 40.0
RAW_SAMPLES_PER_CELL = 96
RESIDUAL_GRID = 20.0
"""Residual (unexplained) acceleration is smooth, so it is cached on a 20-unit grid."""


_RESIDUAL_C_SOURCE = r"""
#include <math.h>
#include <stddef.h>
void batch_cell_residuals(const double *samples, const size_t *offsets,
                          const double *planets, size_t planet_count,
                          size_t cell_count, const double *consistency,
                          double *results) {
    for (size_t c = 0; c < cell_count; ++c) {
        double sx = 0.0, sy = 0.0;
        size_t valid = 0;
        for (size_t i = offsets[c]; i < offsets[c + 1]; ++i) {
            const double px = samples[4*i], py = samples[4*i+1];
            double pax = 0.0, pay = 0.0;
            int overlaps = 0;
            for (size_t p = 0; p < planet_count; ++p) {
                const double dx = planets[4*p] - px;
                const double dy = planets[4*p+1] - py;
                double d2 = dx*dx + dy*dy;
                const double r2 = planets[4*p+2];
                if (d2 < r2 * 0.90) { overlaps = 1; break; }
                if (d2 < r2) d2 = r2;
                const double f = planets[4*p+3] / (d2 * sqrt(d2));
                pax += dx*f; pay += dy*f;
            }
            if (overlaps) continue;
            sx += samples[4*i+2] - pax;
            sy += samples[4*i+3] - pay;
            ++valid;
        }
        if (valid == 0) {
            results[3*c] = results[3*c+1] = results[3*c+2] = 0.0;
        } else {
            results[3*c] = sx / (double)valid;
            results[3*c+1] = sy / (double)valid;
            results[3*c+2] = fmin(1.0, (double)valid / 6.0) * consistency[c];
        }
    }
}

static int solve_3x3(const double A[9], const double b[3], double x[3]) {
    double M[3][4];
    for (int r = 0; r < 3; ++r) {
        M[r][0] = A[3*r]; M[r][1] = A[3*r+1]; M[r][2] = A[3*r+2]; M[r][3] = b[r];
    }
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double best = fabs(M[col][col]);
        for (int r = col + 1; r < 3; ++r) {
            double v = fabs(M[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-12) return 0;
        if (piv != col) {
            for (int c = col; c < 4; ++c) {
                double t = M[col][c]; M[col][c] = M[piv][c]; M[piv][c] = t;
            }
        }
        double inv = 1.0 / M[col][col];
        for (int r = col + 1; r < 3; ++r) {
            double f = M[r][col] * inv;
            for (int c = col + 1; c < 4; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (int r = 2; r >= 0; --r) {
        double sum = M[r][3];
        for (int c = r + 1; c < 3; ++c) sum -= M[r][c] * x[c];
        x[r] = sum / M[r][r];
    }
    return isfinite(x[0]) && isfinite(x[1]) && isfinite(x[2]);
}

static double eval_planet_obj(
    size_t idx, double cx, double cy, double r,
    size_t n_planets, const double *px, const double *py, const double *pr,
    const double *samples, const double *other_ax, const double *other_ay, size_t n_samples,
    const double *contacts, const double *pre_pts, size_t c_start, size_t c_end,
    const double *free_pts, size_t n_free,
    const double *excl_pts, size_t n_excl,
    double bw, double bh
) {
    if (r < 20.0 || r > 40.0) return 1e30;
    if (cx < r - 1.0 || cx > bw - r + 1.0 || cy < r - 1.0 || cy > bh - r + 1.0) return 1e30;
    for (size_t j = 0; j < n_planets; ++j) {
        if (j == idx) continue;
        double dx = cx - px[j], dy = cy - py[j];
        double min_d = r + pr[j] - 0.5;
        if (dx*dx + dy*dy < min_d * min_d) return 1e30;
    }
    for (size_t e = 0; e < n_excl; ++e) {
        double dx = cx - excl_pts[2*e], dy = cy - excl_pts[2*e+1];
        double min_d = r + 4.0;
        if (dx*dx + dy*dy < min_d * min_d) return 1e30;
    }
    double loss = 0.0;
    double m = (r * r * r) * 0.1;
    double r_in_sq = (r - 1.0) * (r - 1.0);
    size_t n_c = c_end - c_start;
    if (n_c > 0) {
        double cw = 3.5 / (double)n_c;
        for (size_t k = c_start; k < c_end; ++k) {
            double dx = contacts[2*k] - cx, dy = contacts[2*k+1] - cy;
            double d = sqrt(dx*dx + dy*dy);
            double err = d - r;
            loss += cw * err * err;
            double pdx = pre_pts[2*k] - cx, pdy = pre_pts[2*k+1] - cy;
            double dq = sqrt(pdx*pdx + pdy*pdy);
            if (dq <= r + 0.3) {
                double pen = (r + 0.8 - dq);
                loss += (50.0 / (double)n_c) * pen * pen;
            }
        }
    }
    double min_free_sq = (r + 1.0) * (r + 1.0);
    for (size_t f = 0; f < n_free; ++f) {
        double dx = free_pts[2*f] - cx;
        if (dx < -42.0 || dx > 42.0) continue;
        double dy = free_pts[2*f+1] - cy;
        if (dy < -42.0 || dy > 42.0) continue;
        double d2 = dx*dx + dy*dy;
        if (d2 < min_free_sq) min_free_sq = d2;
    }
    double clear_r = sqrt(min_free_sq);
    double clear_margin = n_c >= 3 ? (r - 1.2) : (r - 0.6);
    if (clear_r < clear_margin) {
        double pen = clear_margin - clear_r;
        loss += 70.0 * pen * pen;
    }
    double g_sum = 0.0;
    size_t g_cnt = 0;
    for (size_t s = 0; s < n_samples; ++s) {
        double sx = samples[4*s], sy = samples[4*s+1];
        double dx = cx - sx, dy = cy - sy;
        double d2 = dx*dx + dy*dy;
        if (d2 > 210.0 * 210.0) continue;
        if (d2 < r_in_sq) {
            g_sum += 0.45;
            g_cnt++;
            continue;
        }
        double d = sqrt(d2);
        double f = m / (d2 * d);
        double rx = (samples[4*s+2] - other_ax[s]) - dx * f;
        double ry = (samples[4*s+3] - other_ay[s]) - dy * f;
        double rax = samples[4*s+2] - other_ax[s];
        double ray = samples[4*s+3] - other_ay[s];
        double norm = 0.06 + rax*rax + ray*ray;
        double ratio = (rx*rx + ry*ry) / norm;
        /* Cauchy robust loss: log(1 + ratio / 0.25) * 0.25 */
        g_sum += 0.25 * log1p(ratio * 4.0);
        g_cnt++;
    }
    if (g_cnt > 0) {
        double gw = g_cnt >= 6 ? 16.0 : 10.0;
        loss += gw * (g_sum / (double)g_cnt);
    }
    return loss;
}

void joint_fit_planets(
    size_t n_planets, double *px, double *py, double *pr,
    const double *samples, size_t n_samples,
    const double *contacts, const double *pre_pts, const size_t *c_offsets,
    const double *free_pts, size_t n_free,
    const double *excl_pts, size_t n_excl,
    double bw, double bh, int n_sweeps
) {
    if (n_planets == 0 || n_samples == 0) return;
    if (n_samples > 2048) n_samples = 2048;
    double tot_ax[2048], tot_ay[2048];
    double other_ax[2048], other_ay[2048];

    for (size_t s = 0; s < n_samples; ++s) {
        double sx = samples[4*s], sy = samples[4*s+1];
        double ax = 0.0, ay = 0.0;
        for (size_t p = 0; p < n_planets; ++p) {
            double dx = px[p] - sx, dy = py[p] - sy;
            double d2 = dx*dx + dy*dy;
            double r2 = pr[p] * pr[p];
            if (d2 < r2) d2 = r2;
            double f = (pr[p]*pr[p]*pr[p]*0.1) / (d2 * sqrt(d2));
            ax += dx * f; ay += dy * f;
        }
        tot_ax[s] = ax; tot_ay[s] = ay;
    }

    for (int sweep = 0; sweep < n_sweeps; ++sweep) {
        for (size_t p = 0; p < n_planets; ++p) {
            double cx = px[p], cy = py[p], r = pr[p];
            double m = r * r * r * 0.1;
            double r2 = r * r;
            for (size_t s = 0; s < n_samples; ++s) {
                double sx = samples[4*s], sy = samples[4*s+1];
                double dx = cx - sx, dy = cy - sy;
                double d2 = dx*dx + dy*dy;
                if (d2 < r2) d2 = r2;
                double f = m / (d2 * sqrt(d2));
                other_ax[s] = tot_ax[s] - dx * f;
                other_ay[s] = tot_ay[s] - dy * f;
            }

            size_t c_start = c_offsets[p], c_end = c_offsets[p + 1];
            double cur_obj = eval_planet_obj(
                p, cx, cy, r, n_planets, px, py, pr,
                samples, other_ax, other_ay, n_samples,
                contacts, pre_pts, c_start, c_end,
                free_pts, n_free, excl_pts, n_excl, bw, bh
            );
            if (cur_obj >= 1e29) continue;

            for (int iter = 0; iter < 3; ++iter) {
                double H[9] = {0.0}, g[3] = {0.0};
                double m_cur = r * r * r * 0.1;
                size_t g_cnt = 0;
                for (size_t s = 0; s < n_samples; ++s) {
                    double sx = samples[4*s], sy = samples[4*s+1];
                    double dx = cx - sx, dy = cy - sy;
                    double d2 = dx*dx + dy*dy;
                    if (d2 > 210.0 * 210.0 || d2 < (r - 0.5) * (r - 0.5)) continue;
                    g_cnt++;
                }
                double gw = g_cnt > 0 ? ((g_cnt >= 6 ? 16.0 : 10.0) / (double)g_cnt) : 0.0;
                for (size_t s = 0; s < n_samples; ++s) {
                    double sx = samples[4*s], sy = samples[4*s+1];
                    double dx = cx - sx, dy = cy - sy;
                    double d2 = dx*dx + dy*dy;
                    if (d2 > 210.0 * 210.0 || d2 < (r - 0.5) * (r - 0.5)) continue;
                    double d = sqrt(d2);
                    double inv_d3 = 1.0 / (d2 * d);
                    double inv_d5 = inv_d3 / d2;
                    double ax_p = m_cur * dx * inv_d3;
                    double ay_p = m_cur * dy * inv_d3;
                    double rax = samples[4*s+2] - other_ax[s];
                    double ray = samples[4*s+3] - other_ay[s];
                    double ex = ax_p - rax;
                    double ey = ay_p - ray;
                    double norm = 0.06 + rax*rax + ray*ray;
                    double ratio = (ex*ex + ey*ey) / norm;
                    double w = gw / (norm * (1.0 + 4.0 * ratio));

                    double jx0 = m_cur * (inv_d3 - 3.0 * dx * dx * inv_d5);
                    double jx1 = -3.0 * m_cur * dx * dy * inv_d5;
                    double jx2 = (3.0 / r) * ax_p;
                    double jy0 = jx1;
                    double jy1 = m_cur * (inv_d3 - 3.0 * dy * dy * inv_d5);
                    double jy2 = (3.0 / r) * ay_p;

                    double Jx[3] = {jx0, jx1, jx2};
                    double Jy[3] = {jy0, jy1, jy2};
                    for (int a = 0; a < 3; ++a) {
                        g[a] -= w * (Jx[a] * ex + Jy[a] * ey);
                        for (int b = 0; b < 3; ++b) {
                            H[3*a + b] += w * (Jx[a] * Jx[b] + Jy[a] * Jy[b]);
                        }
                    }
                }
                size_t n_c = c_end - c_start;
                if (n_c > 0) {
                    double cw = 3.5 / (double)n_c;
                    for (size_t k = c_start; k < c_end; ++k) {
                        double dx = cx - contacts[2*k], dy = cy - contacts[2*k+1];
                        double d = sqrt(dx*dx + dy*dy);
                        if (d < 1e-6) continue;
                        double err = d - r;
                        double J[3] = {dx / d, dy / d, -1.0};
                        for (int a = 0; a < 3; ++a) {
                            g[a] -= cw * J[a] * err;
                            for (int b = 0; b < 3; ++b) H[3*a + b] += cw * J[a] * J[b];
                        }
                    }
                }
                /* Levenberg-Marquardt damping */
                H[0] += 0.25; H[4] += 0.25; H[8] += 0.50;
                double delta[3];
                if (!solve_3x3(H, g, delta)) break;
                double step_pos = sqrt(delta[0]*delta[0] + delta[1]*delta[1]);
                if (step_pos > 4.0) {
                    double sc = 4.0 / step_pos;
                    delta[0] *= sc; delta[1] *= sc;
                }
                if (delta[2] > 2.5) delta[2] = 2.5;
                if (delta[2] < -2.5) delta[2] = -2.5;

                int accepted = 0;
                for (double alpha = 1.0; alpha >= 0.125; alpha *= 0.5) {
                    double ncx = cx + alpha * delta[0];
                    double ncy = cy + alpha * delta[1];
                    double nr = fmax(20.0, fmin(40.0, r + alpha * delta[2]));
                    double nobj = eval_planet_obj(
                        p, ncx, ncy, nr, n_planets, px, py, pr,
                        samples, other_ax, other_ay, n_samples,
                        contacts, pre_pts, c_start, c_end,
                        free_pts, n_free, excl_pts, n_excl, bw, bh
                    );
                    if (nobj + 1e-5 < cur_obj) {
                        cx = ncx; cy = ncy; r = nr; cur_obj = nobj;
                        accepted = 1;
                        break;
                    }
                }
                if (!accepted) break;
            }

            px[p] = cx; py[p] = cy; pr[p] = r;
            double nm = r * r * r * 0.1;
            double nr2 = r * r;
            for (size_t s = 0; s < n_samples; ++s) {
                double sx = samples[4*s], sy = samples[4*s+1];
                double dx = cx - sx, dy = cy - sy;
                double d2 = dx*dx + dy*dy;
                if (d2 < nr2) d2 = nr2;
                double f = nm / (d2 * sqrt(d2));
                tot_ax[s] = other_ax[s] + dx * f;
                tot_ay[s] = other_ay[s] + dy * f;
            }
        }
    }
}

size_t scan_residual_planets(
    const double *res_samples, size_t n_res,
    const double *known_px, const double *known_py, const double *known_pr, size_t n_known,
    const double *free_pts, size_t n_free,
    const double *excl_pts, size_t n_excl,
    double bw, double bh,
    double *out_candidates, size_t max_out
) {
    if (n_res < 4 || max_out == 0) return 0;
    size_t found = 0;
    double best_scores[8];
    double best_cx[8], best_cy[8], best_r[8];
    for (size_t i = 0; i < 8; ++i) best_scores[i] = 0.0;
    size_t cap = max_out < 8 ? max_out : 8;

    for (double cy = 30.0; cy <= bh - 30.0; cy += 28.0) {
        for (double cx = 30.0; cx <= bw - 30.0; cx += 28.0) {
            int blocked = 0;
            for (size_t k = 0; k < n_known; ++k) {
                double dx = cx - known_px[k], dy = cy - known_py[k];
                double md = known_pr[k] + 24.0;
                if (dx*dx + dy*dy < md * md) { blocked = 1; break; }
            }
            if (blocked) continue;
            for (size_t e = 0; e < n_excl; ++e) {
                double dx = cx - excl_pts[2*e], dy = cy - excl_pts[2*e+1];
                if (dx*dx + dy*dy < 25.0 * 25.0) { blocked = 1; break; }
            }
            if (blocked) continue;

            double num = 0.0, den = 0.0, null_e = 0.0;
            int inward = 0, outward = 0;
            for (size_t s = 0; s < n_res; ++s) {
                double dx = cx - res_samples[4*s];
                if (dx < -145.0 || dx > 145.0) continue;
                double dy = cy - res_samples[4*s+1];
                if (dy < -145.0 || dy > 145.0) continue;
                double d2 = dx*dx + dy*dy;
                if (d2 > 145.0 * 145.0 || d2 < 21.0 * 21.0) continue;
                double d = sqrt(d2);
                double ax = res_samples[4*s+2], ay = res_samples[4*s+3];
                double a2 = ax*ax + ay*ay;
                double amag = sqrt(a2);
                double dot = ax * dx + ay * dy;
                double cos_a = amag > 1e-6 ? dot / (amag * d) : 0.0;
                if (amag >= 0.10) {
                    if (cos_a >= 0.68) inward++;
                    else if (cos_a <= -0.20) outward++;
                }
                double inv_d3 = 1.0 / (d2 * d);
                num += dot * inv_d3;
                den += 1.0 / (d2 * d2);
                null_e += a2;
            }
            if (inward < 4 || inward <= outward * 2 || den <= 1e-12 || null_e < 0.08) continue;
            double m_est = num / den;
            if (m_est < 720.0 || m_est > 6700.0) continue;
            double r_est = cbrt(10.0 * m_est);
            if (r_est < 20.0) r_est = 20.0;
            if (r_est > 40.0) r_est = 40.0;
            double clear_sq = 42.0 * 42.0;
            for (size_t f = 0; f < n_free; ++f) {
                double dx = cx - free_pts[2*f];
                if (dx < -42.0 || dx > 42.0) continue;
                double dy = cy - free_pts[2*f+1];
                if (dy < -42.0 || dy > 42.0) continue;
                double d2 = dx*dx + dy*dy;
                if (d2 < clear_sq) clear_sq = d2;
            }
            if (clear_sq < (r_est - 0.5) * (r_est - 0.5)) continue;
            for (size_t e = 0; e < n_excl; ++e) {
                double dx = cx - excl_pts[2*e], dy = cy - excl_pts[2*e+1];
                double md = r_est + 4.0;
                if (dx*dx + dy*dy < md * md) { blocked = 1; break; }
            }
            if (blocked) continue;
            double m_fit = (r_est * r_est * r_est) * 0.1;
            double fit_e = 0.0;
            for (size_t s = 0; s < n_res; ++s) {
                double dx = cx - res_samples[4*s];
                if (dx < -145.0 || dx > 145.0) continue;
                double dy = cy - res_samples[4*s+1];
                if (dy < -145.0 || dy > 145.0) continue;
                double d2 = dx*dx + dy*dy;
                if (d2 > 145.0 * 145.0 || d2 < 21.0 * 21.0) continue;
                double f = m_fit / (d2 * sqrt(d2));
                double ex = res_samples[4*s+2] - dx * f;
                double ey = res_samples[4*s+3] - dy * f;
                fit_e += ex*ex + ey*ey;
            }
            double reduction = (null_e - fit_e) / null_e;
            if (reduction < 0.58 || (null_e - fit_e) < 0.08) continue;
            double score = (null_e - fit_e) * reduction;

            int replaced = 0;
            for (size_t i = 0; i < found; ++i) {
                double dx = cx - best_cx[i], dy = cy - best_cy[i];
                if (dx*dx + dy*dy < 75.0 * 75.0) {
                    if (score > best_scores[i]) {
                        best_scores[i] = score; best_cx[i] = cx; best_cy[i] = cy; best_r[i] = r_est;
                    }
                    replaced = 1;
                    break;
                }
            }
            if (!replaced) {
                if (found < cap) {
                    best_scores[found] = score; best_cx[found] = cx; best_cy[found] = cy; best_r[found] = r_est;
                    found++;
                } else {
                    size_t worst = 0;
                    for (size_t i = 1; i < cap; ++i) if (best_scores[i] < best_scores[worst]) worst = i;
                    if (score > best_scores[worst]) {
                        best_scores[worst] = score; best_cx[worst] = cx; best_cy[worst] = cy; best_r[worst] = r_est;
                    }
                }
            }
        }
    }
    for (size_t i = 0; i < found; ++i) {
        out_candidates[3*i] = best_cx[i];
        out_candidates[3*i + 1] = best_cy[i];
        out_candidates[3*i + 2] = best_r[i];
    }
    return found;
}
"""


def _load_residual_accelerator() -> ctypes.CDLL | None:
    """Compile and load the exact residual batch kernel, or fall back without gcc."""
    digest = hashlib.sha256(_RESIDUAL_C_SOURCE.encode()).hexdigest()[:16]
    library = os.path.join(tempfile.gettempdir(), f"nw_residual_{digest}.so")
    if not os.path.exists(library):
        source = os.path.join(tempfile.gettempdir(), f"nw_residual_{digest}.c")
        with open(source, "w", encoding="utf-8") as handle:
            handle.write(_RESIDUAL_C_SOURCE)
        try:
            compiler = shutil.which("gcc")
            if compiler is None:
                nix_compilers = sorted(glob.glob("/nix/store/*-gcc-wrapper-*/bin/gcc"))
                compiler = (
                    "/nix/store/vdaz6sk455r8sbpi7wzaf9vlz5i9yyvx-gcc-wrapper-15.2.0/bin/gcc"
                    if os.path.isfile("/nix/store/vdaz6sk455r8sbpi7wzaf9vlz5i9yyvx-gcc-wrapper-15.2.0/bin/gcc")
                    else nix_compilers[-1] if nix_compilers else None
                )
            if compiler is None:
                return None
            subprocess.run(
                [compiler, "-O3", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", source, "-o", library, "-lm"],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
    try:
        return ctypes.CDLL(library)
    except OSError:
        return None


_RESIDUAL_ACCELERATOR = _load_residual_accelerator()


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float


def spawn_potential(
    planets: tuple[tuple[float, float, float, float], ...],
    point: Point,
) -> float:
    """Return NewtonWars spawn potential, or zero when the point is on a planet."""
    potential = 0.0
    for x, y, radius, mass in planets:
        distance = math.hypot(point.x - x, point.y - y)
        if distance <= radius:
            return 0.0
        potential += mass / max(distance, SPAWN_POTENTIAL_EPSILON)
    return potential


def spawn_band_ok(
    planets: tuple[tuple[float, float, float, float], ...],
    spawns: tuple[Point, ...],
    tolerance: float = 1.0,
) -> bool:
    """Return whether spawns meet the planet-clearance and potential-band constraints."""
    if len(spawns) <= 1:
        return True
    potentials: list[float] = []
    for spawn in spawns:
        if any(
            math.hypot(spawn.x - x, spawn.y - y) < radius + PLANET_PLAYER_CLEARANCE
            for x, y, radius, _ in planets
        ):
            return False
        potentials.append(spawn_potential(planets, spawn))
    return max(potentials) - min(potentials) <= SPAWN_POTENTIAL_BAND + tolerance


def _handout_spawn_filter_enabled() -> bool:
    """Parse the two opt-in environment settings for spawn-based region filtering."""
    return os.environ.get("NW_HANDOUT_MODE") in ("handout", "combined") and os.environ.get("NW_HANDOUT_SPAWN") == "1"


class _KnownPlanet(Protocol):
    x: float
    y: float
    radius: float
    mass: float


@dataclass(frozen=True, slots=True)
class PlanetRegion:
    x: float
    y: float
    supporting_paths: int
    ray_intersections: int
    near_spawn: bool
    mass: float = 2000.0
    radius: float = 30.0
    contacts: tuple[Point, ...] = ()
    hits: int = 0


@dataclass(slots=True)
class ImpactCluster:
    center_x: float
    center_y: float
    radius: float
    mass: float
    contacts: list[Point] = field(default_factory=list)
    pre_points: list[Point] = field(default_factory=list)
    normals: list[tuple[float, float]] = field(default_factory=list)
    hits: int = 0


@dataclass(slots=True)
class AccelerationCell:
    """Mutable running average for noisy path-curvature samples."""

    count: int = 0
    x_total: float = 0.0
    y_total: float = 0.0
    path_ids: set[int] = field(default_factory=set)
    position_x_total: float = 0.0
    position_y_total: float = 0.0
    squared_acceleration_total: float = 0.0
    mean_ax: float = 0.0
    mean_ay: float = 0.0
    center_x: float = 0.0
    center_y: float = 0.0
    cached_consistency: float = 1.0
    raw: list[tuple[float, float, float, float]] = field(default_factory=list)
    """Bounded raw (x, y, ax, ay) samples used to fit the residual field against known planets."""

    def add(self, position: Point, acceleration: Point) -> None:
        self.count += 1
        if len(self.raw) < RAW_SAMPLES_PER_CELL:
            self.raw.append((position.x, position.y, acceleration.x, acceleration.y))
        else:
            idx = self.count % RAW_SAMPLES_PER_CELL
            new_sq = acceleration.x * acceleration.x + acceleration.y * acceleration.y
            old = self.raw[idx]
            if new_sq >= old[2] * old[2] + old[3] * old[3] or new_sq >= 0.04:
                self.raw[idx] = (position.x, position.y, acceleration.x, acceleration.y)
            else:
                alt = (self.count * 7 + 3) % RAW_SAMPLES_PER_CELL
                aold = self.raw[alt]
                if aold[2] * aold[2] + aold[3] * aold[3] < 0.04:
                    self.raw[alt] = (position.x, position.y, acceleration.x, acceleration.y)
        self.x_total += acceleration.x
        self.y_total += acceleration.y
        self.position_x_total += position.x
        self.position_y_total += position.y
        self.squared_acceleration_total += acceleration.x ** 2 + acceleration.y ** 2
        inv_count = 1.0 / self.count
        self.mean_ax = self.x_total * inv_count
        self.mean_ay = self.y_total * inv_count
        self.center_x = self.position_x_total * inv_count
        self.center_y = self.position_y_total * inv_count
        magnitude_squared = self.mean_ax ** 2 + self.mean_ay ** 2
        variance = max(0.0, self.squared_acceleration_total * inv_count - magnitude_squared)
        self.cached_consistency = 1.0 / (1.0 + variance / (magnitude_squared + 0.01))

    @property
    def position(self) -> Point:
        return Point(self.center_x, self.center_y)

    @property
    def consistency(self) -> float:
        return self.cached_consistency


@dataclass(slots=True)
class GravityField:
    """A bounded-resolution local force map learned from completed shots."""

    cells: dict[tuple[int, int], AccelerationCell] = field(default_factory=dict)
    samples: int = 0
    paths_seen: int = 0
    dropped: int = 0
    acceleration_cache: dict[tuple[int, int], tuple[float, float, float]] = field(default_factory=dict)
    impact_clusters: list[ImpactCluster] = field(default_factory=list)
    free_space: dict[tuple[int, int], list[tuple[float, float]]] = field(default_factory=dict)
    _cached_planets: tuple[PlanetRegion, ...] | None = None
    planet_version: int = 0
    _planet_tuple: tuple[tuple[float, float, float, float], ...] | None = None
    _planet_tuple_version: int = -1
    residual_cache: dict[tuple[int, int], tuple[float, float, float]] = field(default_factory=dict)
    _residual_cells: dict[tuple[int, int], tuple[float, float, float, int]] = field(default_factory=dict)
    _residual_version: int = -1
    _cached_residuals_list: list[tuple[float, float, float, float, float, int]] | None = None
    _cached_residuals_samples: int = -1
    _cached_residuals_version: int = -1
    _trajectory_observations: list[TrajectoryObservation] = field(default_factory=list)

    @property
    def trajectory_observations(self) -> tuple[TrajectoryObservation, ...]:
        return tuple(self._trajectory_observations)

    # ── Physical planet model ────────────────────────────────────────────────
    def planet_tuple(self) -> tuple[tuple[float, float, float, float], ...]:
        """Return planet gravity tuples, optionally scaling inferred mass by independent support."""
        if self._planet_tuple is None or self._planet_tuple_version != self.planet_version:
            regions = self.planet_regions()
            new_tuple = tuple(
                (
                    r.x,
                    r.y,
                    r.radius * r.radius,
                    (
                        r.mass * min(1.0, r.supporting_paths / 4.0, r.ray_intersections / 6.0)
                        if os.environ.get("NW_HIDDEN_ACCURACY", "1") != "0" and not r.hits
                        else r.mass
                    ),
                )
                for r in regions
            )
            if new_tuple != self._planet_tuple:
                self._planet_tuple = new_tuple
                self._residual_cells.clear()
            self._planet_tuple_version = self.planet_version
        return self._planet_tuple

    def cell_residuals_list(self) -> list[tuple[float, float, float, float, float, int]]:
        """Return (center_x, center_y, rx, ry, reliability, count) on 50x50 sub-cells for sharp residual interpolation."""
        if (
            self._cached_residuals_list is not None
            and self._cached_residuals_samples == self.samples
            and self._cached_residuals_version == self.planet_version
        ):
            return self._cached_residuals_list
        planets = self.planet_tuple()
        sub_buckets: list[tuple[float, float, list[tuple[float, float, float, float]], float]] = []
        for sample in self.cells.values():
            if not sample.raw:
                continue
            quads: dict[tuple[int, int], list[tuple[float, float, float, float]]] = {}
            for raw in sample.raw:
                qkey = (math.floor(raw[0] / 50.0), math.floor(raw[1] / 50.0))
                quads.setdefault(qkey, []).append(raw)
            for q_raw in quads.values():
                cx = sum(r[0] for r in q_raw) / len(q_raw)
                cy = sum(r[1] for r in q_raw) / len(q_raw)
                sub_buckets.append((cx, cy, q_raw, sample.cached_consistency))

        out: list[tuple[float, float, float, float, float, int]] = []
        accelerator = _RESIDUAL_ACCELERATOR
        if sub_buckets and accelerator is not None:
            flat_samples = array("d")
            offsets = array("Q", [0])
            for _, _, q_raw, _ in sub_buckets:
                for raw in q_raw:
                    flat_samples.extend(raw)
                offsets.append(offsets[-1] + len(q_raw))
            flat_planets = array("d", (value for planet in planets for value in planet))
            consistency = array("d", (c for _, _, _, c in sub_buckets))
            sample_array = (ctypes.c_double * len(flat_samples)).from_buffer(flat_samples)
            offset_array = (ctypes.c_size_t * len(offsets)).from_buffer(offsets)
            planet_array = (ctypes.c_double * len(flat_planets)).from_buffer(flat_planets) if flat_planets else (ctypes.c_double * 4)()
            consistency_array = (ctypes.c_double * len(consistency)).from_buffer(consistency)
            results = (ctypes.c_double * (3 * len(sub_buckets)))()
            kernel = accelerator.batch_cell_residuals
            double_ptr = ctypes.POINTER(ctypes.c_double)
            size_ptr = ctypes.POINTER(ctypes.c_size_t)
            kernel.argtypes = [double_ptr, size_ptr, double_ptr, ctypes.c_size_t,
                               ctypes.c_size_t, double_ptr, double_ptr]
            kernel.restype = None
            kernel(sample_array, offset_array, planet_array, len(planets), len(sub_buckets), consistency_array, results)
            for index, (cx, cy, q_raw, _) in enumerate(sub_buckets):
                rel = results[3 * index + 2]
                if rel > 0.0:
                    out.append((cx, cy, results[3 * index], results[3 * index + 1], rel, len(q_raw)))
        else:
            for key, sample in self.cells.items():
                if sample.count > 0:
                    rx, ry, rel = self._cell_residual(key, sample)
                    if rel > 0.0:
                        out.append((sample.center_x, sample.center_y, rx, ry, rel, sample.count))
        self._cached_residuals_list = out
        self._cached_residuals_samples = self.samples
        self._cached_residuals_version = self.planet_version
        return out

    def _bump_planets(self) -> None:
        self.planet_version += 1
        self.acceleration_cache.clear()
        self.residual_cache.clear()

    def analytic_at_xy(self, px: float, py: float) -> tuple[float, float]:
        ax = ay = 0.0
        for cx, cy, r_sq, m in self.planet_tuple():
            dx, dy = cx - px, cy - py
            d_sq = dx * dx + dy * dy
            if d_sq < r_sq:
                d_sq = r_sq
            f = m / (d_sq * math.sqrt(d_sq))
            ax += dx * f
            ay += dy * f
        return ax, ay

    def _cell_residual(self, key: tuple[int, int], sample: AccelerationCell) -> tuple[float, float, float]:
        """Mean acceleration NOT explained by confirmed planets, with a 0..1 reliability weight."""
        planets = self.planet_tuple()
        if self._residual_version != self.planet_version:
            self._residual_version = self.planet_version
        cached = self._residual_cells.get(key)
        if cached is not None and cached[3] == sample.count:
            return cached[0], cached[1], cached[2]
        residual_x = residual_y = 0.0
        residual_count = 0
        far_planets: list[tuple[float, float, float, float]] = []
        near_planets: list[tuple[float, float, float, float]] = []
        for cx, cy, r_sq, mass in planets:
            dx, dy = cx - sample.center_x, cy - sample.center_y
            (far_planets if dx * dx + dy * dy > 440.0 * 440.0 else near_planets).append((cx, cy, r_sq, mass))
        far_ax = far_ay = 0.0
        for cx, cy, r_sq, mass in far_planets:
            dx, dy = cx - sample.center_x, cy - sample.center_y
            d_sq = max(dx * dx + dy * dy, r_sq)
            factor = mass / (d_sq * math.sqrt(d_sq))
            far_ax += dx * factor
            far_ay += dy * factor
        for px, py, ax, ay in sample.raw:
            pax, pay = far_ax, far_ay
            overlaps = False
            for cx, cy, r_sq, mass in near_planets:
                dx, dy = cx - px, cy - py
                d_sq = dx * dx + dy * dy
                if d_sq < r_sq * 0.90:
                    overlaps = True
                    break
                d_sq = max(d_sq, r_sq)
                factor = mass / (d_sq * math.sqrt(d_sq))
                pax += dx * factor
                pay += dy * factor
            if overlaps:
                continue
            residual_x += ax - pax
            residual_y += ay - pay
            residual_count += 1
        if not residual_count:
            self._residual_cells[key] = (0.0, 0.0, 0.0, sample.count)
            return 0.0, 0.0, 0.0
        rx = residual_x / residual_count
        ry = residual_y / residual_count
        weight = min(1.0, residual_count / 6.0) * sample.cached_consistency
        self._residual_cells[key] = (rx, ry, weight, sample.count)
        return rx, ry, weight

    def residual_at_xy(self, px: float, py: float) -> tuple[float, float, float]:
        """Smoothed residual acceleration and data coverage (0..1) cached on a 20-unit grid."""
        key = (math.floor(px / RESIDUAL_GRID), math.floor(py / RESIDUAL_GRID))
        cached = self.residual_cache.get(key)
        if cached is not None:
            return cached
        qx, qy = (key[0] + 0.5) * RESIDUAL_GRID, (key[1] + 0.5) * RESIDUAL_GRID
        cell_x = math.floor(qx / CELL_SIZE)
        cell_y = math.floor(qy / CELL_SIZE)
        inv_cell_sq = 1.0 / (CELL_SIZE * CELL_SIZE)
        wx = wy = wt = cov = 0.0
        for xi in range(cell_x - 2, cell_x + 3):
            for yi in range(cell_y - 2, cell_y + 3):
                sample = self.cells.get((xi, yi))
                if sample is None:
                    continue
                rx, ry, rel = self._cell_residual((xi, yi), sample)
                d_sq = (qx - sample.center_x) ** 2 + (qy - sample.center_y) ** 2
                kernel = 1.0 / (1.0 + 2.0 * d_sq * inv_cell_sq)
                w = kernel * rel
                wx += rx * w
                wy += ry * w
                wt += kernel
                cov += kernel * min(1.0, sample.count / 8.0)
        if wt > 0.0:
            # Shrink towards zero where data is thin: unexplained pull must be supported by samples.
            shrink = wt + 0.6
            result = (wx / shrink, wy / shrink, min(1.0, cov * 0.6))
        else:
            result = (0.0, 0.0, 0.0)
        self.residual_cache[key] = result
        return result

    @property
    def coverage(self) -> int:
        return len(self.cells)

    @property
    def impact_points(self) -> list[Point]:
        return [Point(c.center_x, c.center_y) for c in self.impact_clusters]

    def _record_free_point(self, px: float, py: float) -> None:
        if px < -20.0 or px > 1905.0 or py < -20.0 or py > 1080.0:
            return
        bkey = (math.floor(px / FREE_SPACE_BIN), math.floor(py / FREE_SPACE_BIN))
        bucket = self.free_space.get(bkey)
        if bucket is None:
            self.free_space[bkey] = [(px, py)]
            return
        for ex, ey in bucket:
            if (px - ex) ** 2 + (py - ey) ** 2 <= 16.0:
                return
        if len(bucket) < 24:
            bucket.append((px, py))

    def max_clear_radius(self, x: float, y: float) -> float:
        """Return maximum planet radius at (x, y) that does not intersect any non-colliding flight path."""
        bx = math.floor(x / FREE_SPACE_BIN)
        by = math.floor(y / FREE_SPACE_BIN)
        min_d_sq = 1681.0  # 41.0 ** 2
        for ix in range(bx - 2, bx + 3):
            for iy in range(by - 2, by + 3):
                bucket = self.free_space.get((ix, iy))
                if not bucket:
                    continue
                for fx, fy in bucket:
                    d_sq = (x - fx) ** 2 + (y - fy) ** 2
                    if d_sq < min_d_sq:
                        min_d_sq = d_sq
        return math.sqrt(min_d_sq)

    def _invalidate_cache_around(self, x: float, y: float) -> None:
        if not self.acceleration_cache and not self.residual_cache:
            return
        cx = math.floor(x / CELL_SIZE)
        cy = math.floor(y / CELL_SIZE)
        ratio = CELL_SIZE / RESIDUAL_GRID
        min_kx = math.floor((cx - 2) * ratio)
        max_kx = math.ceil((cx + 3) * ratio)
        min_ky = math.floor((cy - 2) * ratio)
        max_ky = math.ceil((cy + 3) * ratio)
        for kx in range(min_kx, max_kx + 1):
            for ky in range(min_ky, max_ky + 1):
                self.acceleration_cache.pop((kx, ky), None)
                self.residual_cache.pop((kx, ky), None)

    def observe_drop_acceleration(self, origin: Point, acceleration: Point) -> None:
        """Record a single acceleration measurement without treating it as a shot path."""
        cell_key = (math.floor(origin.x / CELL_SIZE), math.floor(origin.y / CELL_SIZE))
        self.cells.setdefault(cell_key, AccelerationCell()).add(origin, acceleration)
        self.samples += 1
        self._residual_cells.pop(cell_key, None)
        self._invalidate_cache_around(origin.x, origin.y)

    def _local_residual_samples(
        self,
        cx: float,
        cy: float,
        exclude: ImpactCluster | tuple[ImpactCluster, ...] | None = None,
        max_dist: float = 155.0,
    ) -> list[tuple[float, float, float, float]]:
        """Collect nearby raw (x, y, rax, ray) samples after subtracting other known clusters."""
        cell_x = math.floor(cx / CELL_SIZE)
        cell_y = math.floor(cy / CELL_SIZE)
        max_d_sq = max_dist * max_dist
        excluded = (
            set() if exclude is None else ({id(exclude)} if isinstance(exclude, ImpactCluster) else {id(e) for e in exclude})
        )
        limit_other_sq = (max_dist + 180.0) ** 2
        others = [
            o for o in self.impact_clusters
            if id(o) not in excluded and 144.0 < (o.center_x - cx) ** 2 + (o.center_y - cy) ** 2 <= limit_other_sq
        ]
        candidates: list[tuple[float, float, float, float, float]] = []
        cell_span = max(1, math.ceil(max_dist / CELL_SIZE))
        for xi in range(cell_x - cell_span, cell_x + cell_span + 1):
            for yi in range(cell_y - cell_span, cell_y + cell_span + 1):
                cell = self.cells.get((xi, yi))
                if cell is None:
                    continue
                for px, py, ax, ay in cell.raw:
                    d_sq = (cx - px) ** 2 + (cy - py) ** 2
                    if d_sq > max_d_sq or d_sq < 324.0:
                        continue
                    rax, ray = ax, ay
                    skip = False
                    for o in others:
                        odx = o.center_x - px
                        ody = o.center_y - py
                        od_sq = odx * odx + ody * ody
                        if od_sq <= o.radius * o.radius * 0.90:
                            skip = True
                            break
                        od = math.sqrt(od_sq)
                        oa = o.mass / (od_sq * od)
                        rax -= odx * oa
                        ray -= ody * oa
                    if skip:
                        continue
                    rmag_sq = rax * rax + ray * ray
                    if rmag_sq < 0.0049:
                        continue
                    candidates.append((d_sq / (rmag_sq + 0.05), px, py, rax, ray))
        candidates.sort()
        return [(px, py, rax, ray) for _, px, py, rax, ray in candidates[:18]]

    def _gravity_fit_loss(
        self,
        cx: float,
        cy: float,
        r: float,
        samples: list[tuple[float, float, float, float]],
    ) -> float:
        """Robust normalized acceleration error for planet (cx, cy, r) against local residual samples."""
        if not samples:
            return 0.0
        m = (r ** 3) / 10.0
        r_in_sq = (r - 1.2) ** 2
        total = 0.0
        for px, py, rax, ray in samples:
            dx = cx - px
            dy = cy - py
            d_sq = dx * dx + dy * dy
            if d_sq < r_in_sq:
                total += 0.40
                continue
            d = math.sqrt(d_sq)
            f = m / (d_sq * d)
            err_sq = (rax - dx * f) ** 2 + (ray - dy * f) ** 2
            norm = 0.08 + rax * rax + ray * ray
            total += min(0.35, err_sq / norm)
        return total / len(samples)

    def _gravity_radius_estimates(
        self,
        cx: float,
        cy: float,
        samples: list[tuple[float, float, float, float]],
    ) -> list[float]:
        """Compute direct radius estimates R = (10 * d * (a · r_hat))^(1/3) from aligned samples."""
        ests: list[float] = []
        for px, py, rax, ray in samples:
            dx = cx - px
            dy = cy - py
            d_sq = dx * dx + dy * dy
            d = math.sqrt(d_sq)
            if d < 19.0 or d > 145.0:
                continue
            amag = math.hypot(rax, ray)
            if amag < 0.08:
                continue
            dot = rax * dx + ray * dy
            if dot / (amag * d) >= 0.72:
                m_est = dot * d
                if 650.0 <= m_est <= 7000.0:
                    r_est = max(20.0, min(40.0, (10.0 * m_est) ** (1.0 / 3.0)))
                    ests.append(r_est)
        ests.sort()
        return ests

    def _local_free_points(self, cx: float, cy: float, radius: float = 65.0) -> list[tuple[float, float]]:
        bx = math.floor(cx / FREE_SPACE_BIN)
        by = math.floor(cy / FREE_SPACE_BIN)
        span = int(math.ceil(radius / FREE_SPACE_BIN))
        r_sq = radius * radius
        pts: list[tuple[float, float]] = []
        for ix in range(bx - span, bx + span + 1):
            for iy in range(by - span, by + span + 1):
                bucket = self.free_space.get((ix, iy))
                if bucket:
                    for fx, fy in bucket:
                        if (fx - cx) ** 2 + (fy - cy) ** 2 <= r_sq:
                            pts.append((fx, fy))
        return pts

    def _refit_cluster(
        self,
        cluster: ImpactCluster,
        exclude: ImpactCluster | tuple[ImpactCluster, ...] | None = None,
        use_gravity: bool = True,
    ) -> None:
        """Fit planet center and radius to surface contacts, gravity acceleration samples, normals, and free space."""
        contacts = cluster.contacts[-24:]
        pre_points = cluster.pre_points[-24:]
        normals = cluster.normals[-24:]
        k = len(contacts)
        local_raw = (
            self._local_residual_samples(cluster.center_x, cluster.center_y, exclude=exclude or cluster)
            if use_gravity
            else []
        )
        grav_weight = 0.0 if not local_raw else (14.0 if len(local_raw) >= 4 else 8.0)
        local_free = self._local_free_points(cluster.center_x, cluster.center_y)

        def fast_clear_r(cx: float, cy: float) -> float:
            min_sq = 1681.0
            for fx, fy in local_free:
                dx = cx - fx
                if -41.0 < dx < 41.0:
                    dy = cy - fy
                    if -41.0 < dy < 41.0:
                        d_sq = dx * dx + dy * dy
                        if d_sq < min_sq:
                            min_sq = d_sq
            return math.sqrt(min_sq)

        if k == 0:
            if len(local_raw) < 2:
                return
            best_cx, best_cy = cluster.center_x, cluster.center_y
            r_ests = self._gravity_radius_estimates(best_cx, best_cy, local_raw)
            best_r = r_ests[len(r_ests) // 2] if r_ests else max(20.0, min(40.0, cluster.radius))

            def score_flyby(cx: float, cy: float, r: float) -> float:
                loss = grav_weight * self._gravity_fit_loss(cx, cy, r, local_raw)
                clear_r = fast_clear_r(cx, cy)
                if clear_r < r - 0.5:
                    loss += 60.0 * (r - 0.5 - clear_r) ** 2
                return loss

            best_loss = score_flyby(best_cx, best_cy, best_r)
            for step in (3.0, 0.8):
                for _ in range(6):
                    improved = False
                    bx, by = best_cx, best_cy
                    for dx in (-step, 0.0, step):
                        for dy in (-step, 0.0, step):
                            if dx == 0.0 and dy == 0.0:
                                continue
                            nx_c, ny_c = bx + dx, by + dy
                            r_cand_list = self._gravity_radius_estimates(nx_c, ny_c, local_raw)
                            nr = r_cand_list[len(r_cand_list) // 2] if r_cand_list else best_r
                            l = score_flyby(nx_c, ny_c, nr)
                            if l + 1e-4 < best_loss:
                                best_loss = l
                                best_cx, best_cy, best_r = nx_c, ny_c, nr
                                improved = True
                    if not improved:
                        break
            for r_step in (1.5, 0.4):
                for dr in (-r_step, r_step):
                    nr = max(20.0, min(40.0, best_r + dr))
                    l = score_flyby(best_cx, best_cy, nr)
                    if l + 1e-4 < best_loss:
                        best_loss, best_r = l, nr
            cluster.center_x = best_cx
            cluster.center_y = best_cy
            cluster.radius = best_r
            cluster.mass = (best_r ** 3) / 10.0
            return

        if k == 1:
            p = contacts[0]
            q = pre_points[0]
            nx, ny = normals[0]
            base_angle = math.atan2(ny, nx)
            r0 = max(20.0, min(40.0, cluster.radius))
            r_cands = (20.0, 24.0, 28.0, 32.0, 36.0, 40.0)
            best_loss = math.inf
            best_cx, best_cy, best_r = cluster.center_x, cluster.center_y, r0
            for deg_off in (0.0, -10.0, 10.0, -22.0, 22.0):
                ang = base_angle + math.radians(deg_off)
                ux, uy = math.cos(ang), math.sin(ang)
                for r in r_cands:
                    cx = p.x + r * ux
                    cy = p.y + r * uy
                    dq = math.hypot(q.x - cx, q.y - cy)
                    clear_r = fast_clear_r(cx, cy)
                    loss = (abs(r - r0) * 0.05 if not local_raw else 0.0) + abs(deg_off) * 0.06
                    if dq <= r + 0.3:
                        loss += 60.0 * (r + 0.8 - dq) ** 2
                    if clear_r < r - 0.8:
                        loss += 80.0 * (r - 0.8 - clear_r) ** 2
                    if local_raw:
                        loss += grav_weight * self._gravity_fit_loss(cx, cy, r, local_raw)
                    if loss < best_loss:
                        best_loss = loss
                        best_cx, best_cy, best_r = cx, cy, r
            if local_raw:
                for r_step in (1.5, 0.4):
                    for _ in range(3):
                        changed = False
                        for dr in (-r_step, r_step):
                            nr = max(20.0, min(40.0, best_r + dr))
                            ux = (best_cx - p.x) / (math.hypot(best_cx - p.x, best_cy - p.y) + 1e-6)
                            uy = (best_cy - p.y) / (math.hypot(best_cx - p.x, best_cy - p.y) + 1e-6)
                            nx_c, ny_c = p.x + nr * ux, p.y + nr * uy
                            clear_r = fast_clear_r(nx_c, ny_c)
                            l = grav_weight * self._gravity_fit_loss(nx_c, ny_c, nr, local_raw)
                            if clear_r < nr - 0.8:
                                l += 80.0 * (nr - 0.8 - clear_r) ** 2
                            if l + 1e-4 < best_loss:
                                best_loss, best_cx, best_cy, best_r = l, nx_c, ny_c, nr
                                changed = True
                        if not changed:
                            break
            cluster.center_x = best_cx
            cluster.center_y = best_cy
            cluster.radius = max(20.0, min(40.0, best_r))
            cluster.mass = (cluster.radius ** 3) / 10.0
            return

        def score_state(
            cx: float,
            cy: float,
            r_override: float | None = None,
            with_grav: bool = True,
            with_clear: bool = True,
        ) -> tuple[float, float]:
            dists = [math.hypot(p.x - cx, p.y - cy) for p in contacts]
            mean_d = sum(dists) / k
            r = max(20.0, min(40.0, mean_d if r_override is None else r_override))
            loss = sum((d - r) ** 2 for d in dists) / k
            if k <= 2:
                radius_prior = 0.03 if local_raw else 0.12
                loss = 0.15 * loss + radius_prior * (r - cluster.radius) ** 2
            if r_override is None and (mean_d < 20.0 or mean_d > 40.0):
                loss += 4.0 * (mean_d - r) ** 2
            normal_term = 0.0
            for p, q, (nx, ny), d in zip(contacts, pre_points, normals, dists):
                dq = math.hypot(q.x - cx, q.y - cy)
                if dq <= r + 0.3:
                    loss += 60.0 * (r + 0.8 - dq) ** 2 / k
                cos_n = ((cx - p.x) * nx + (cy - p.y) * ny) / (d + 1e-6)
                if cos_n < 0.0:
                    normal_term += 40.0 * (0.2 - cos_n) ** 2
                elif k == 2:
                    normal_term -= 0.4 * cos_n
            loss += normal_term / k
            if with_clear:
                clear_r = fast_clear_r(cx, cy)
                if k <= 2 and clear_r < r - 0.8:
                    loss += 80.0 * (r - 0.8 - clear_r) ** 2
                elif k >= 3 and clear_r < r - 1.5:
                    loss += 40.0 * (r - 1.5 - clear_r) ** 2
            if with_grav and local_raw:
                loss += grav_weight * self._gravity_fit_loss(cx, cy, r, local_raw)
            return loss, r

        seeds: list[tuple[float, float]] = [(cluster.center_x, cluster.center_y)]
        for p, (nx, ny) in zip(contacts[-6:], normals[-6:]):
            for r in (22.0, 28.0, 35.0):
                seeds.append((p.x + r * nx, p.y + r * ny))
        recent_pts = contacts[-6:]
        for i, p1 in enumerate(recent_pts):
            for j in range(i + 1, len(recent_pts)):
                p2 = recent_pts[j]
                chord_x, chord_y = p2.x - p1.x, p2.y - p1.y
                chord = math.hypot(chord_x, chord_y)
                if chord < 3.0 or chord > 78.0:
                    continue
                mx, my = 0.5 * (p1.x + p2.x), 0.5 * (p1.y + p2.y)
                px, py = -chord_y / chord, chord_x / chord
                for r in (23.0, 29.0, 36.0):
                    if chord <= 2.0 * r:
                        h = math.sqrt(max(0.0, r * r - 0.25 * chord * chord))
                        seeds.append((mx + h * px, my + h * py))
                        seeds.append((mx - h * px, my - h * py))
                for m_idx in range(j + 1, len(recent_pts)):
                    p3 = recent_pts[m_idx]
                    denom = 2.0 * (p1.x * (p2.y - p3.y) + p2.x * (p3.y - p1.y) + p3.x * (p1.y - p2.y))
                    if abs(denom) > 25.0:
                        s1 = p1.x * p1.x + p1.y * p1.y
                        s2 = p2.x * p2.x + p2.y * p2.y
                        s3 = p3.x * p3.x + p3.y * p3.y
                        ux_c = (s1 * (p2.y - p3.y) + s2 * (p3.y - p1.y) + s3 * (p1.y - p2.y)) / denom
                        uy_c = (s1 * (p3.x - p2.x) + s2 * (p1.x - p3.x) + s3 * (p2.x - p1.x)) / denom
                        cr = math.hypot(p1.x - ux_c, p1.y - uy_c)
                        if 19.0 <= cr <= 41.0:
                            seeds.append((ux_c, uy_c))

        # Rank geometric seeds cheaply first, then clear-space check top 24, then gravity on top 8
        coarse_ranked = sorted(
            ((score_state(sx, sy, with_grav=False, with_clear=False)[0], sx, sy) for sx, sy in seeds),
            key=lambda item: item[0],
        )[:24]
        geom_ranked = sorted(
            ((score_state(sx, sy, with_grav=False, with_clear=True)[0], sx, sy) for _, sx, sy in coarse_ranked),
            key=lambda item: item[0],
        )[:8]
        best_cx, best_cy = cluster.center_x, cluster.center_y
        best_loss, best_r = score_state(best_cx, best_cy)
        for _, sx, sy in geom_ranked:
            loss, r = score_state(sx, sy)
            if loss < best_loss:
                best_loss, best_r = loss, r
                best_cx, best_cy = sx, sy
            if local_raw:
                r_ests = self._gravity_radius_estimates(sx, sy, local_raw)
                if r_ests:
                    gr = r_ests[len(r_ests) // 2]
                    l2, r2 = score_state(sx, sy, gr)
                    if l2 < best_loss:
                        best_loss, best_r = l2, r2
                        best_cx, best_cy = sx, sy

        steps = (2.0, 0.5) if use_gravity else (2.0,)
        for step in steps:
            for _ in range(4):
                improved = False
                base_x, base_y = best_cx, best_cy
                for dx in (-step, 0.0, step):
                    for dy in (-step, 0.0, step):
                        if dx == 0.0 and dy == 0.0:
                            continue
                        loss, r = score_state(base_x + dx, base_y + dy)
                        if loss + 1e-4 < best_loss:
                            best_loss, best_r = loss, r
                            best_cx, best_cy = base_x + dx, base_y + dy
                            improved = True
                if not improved:
                    break
        if local_raw or k <= 2:
            for r_step in (1.5, 0.4):
                for _ in range(2):
                    improved = False
                    for dr in (-r_step, r_step):
                        nr = max(20.0, min(40.0, best_r + dr))
                        loss, r = score_state(best_cx, best_cy, nr)
                        if loss + 1e-4 < best_loss:
                            best_loss, best_r = loss, r
                            improved = True
                    if not improved:
                        break

        clear_r = fast_clear_r(best_cx, best_cy)
        if k <= 2:
            final_r = max(20.0, min(40.0, min(best_r, max(20.0, clear_r))))
        else:
            final_r = max(20.0, min(40.0, min(best_r, max(20.0, clear_r + 0.5))))
        cluster.center_x = best_cx
        cluster.center_y = best_cy
        cluster.radius = final_r
        cluster.mass = (final_r ** 3) / 10.0

    def _cluster_fit_valid(self, cluster: ImpactCluster) -> bool:
        """Verify that all contacts on a cluster can physically belong to a single planet (20 <= R <= 40)."""
        contacts = cluster.contacts[-24:]
        pre_points = cluster.pre_points[-24:]
        k = len(contacts)
        if k <= 1:
            return True
        # 1. Maximum planet diameter in NewtonWars is 2 * 40 = 80 units
        for idx, p1 in enumerate(contacts):
            for p2 in contacts[idx + 1 :]:
                if (p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 > 6642.0:  # 81.5 ** 2
                    return False
        # 2. Radial RMS error and pre-impact exterior invariant
        cx, cy, r = cluster.center_x, cluster.center_y, cluster.radius
        dists = [math.hypot(p.x - cx, p.y - cy) for p in contacts]
        rms = math.sqrt(sum((d - r) ** 2 for d in dists) / k)
        if rms > 3.8 or max(abs(d - r) for d in dists) > 6.5:
            return False
        for p, q, d in zip(contacts, pre_points, dists):
            dq = math.hypot(q.x - cx, q.y - cy)
            if dq < d - 1.5 or dq < r - 3.0:
                return False
        return True

    def _merge_overlapping_clusters(self) -> None:
        """Merge impact clusters whose fitted circles overlap ONLY when their combined contacts fit one planet;
        otherwise clamp their radii to enforce the non-overlapping two-planet invariant (r1 + r2 <= dist)."""
        i = 0
        while i < len(self.impact_clusters):
            c1 = self.impact_clusters[i]
            merged = False
            for j in range(i + 1, len(self.impact_clusters)):
                c2 = self.impact_clusters[j]
                dist = math.hypot(c1.center_x - c2.center_x, c1.center_y - c2.center_y)
                contact_on_surface = (
                    len(c2.contacts) == 1
                    and len(c1.contacts) >= 2
                    and abs(math.hypot(c2.contacts[0].x - c1.center_x, c2.contacts[0].y - c1.center_y) - c1.radius) <= 5.5
                ) or (
                    len(c1.contacts) == 1
                    and len(c2.contacts) >= 2
                    and abs(math.hypot(c1.contacts[0].x - c2.center_x, c1.contacts[0].y - c2.center_y) - c2.radius) <= 5.5
                )
                if dist < (c1.radius + c2.radius - 1.5) or contact_on_surface:
                    c1_tail = c1.contacts[-12:]
                    c2_tail = c2.contacts[-12:]
                    span_ok = True
                    for p1 in c1_tail:
                        for p2 in c2_tail:
                            if (p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 > 6642.0:
                                span_ok = False
                                break
                        if not span_ok:
                            break
                    if span_ok:
                        trial = ImpactCluster(
                            center_x=0.5 * (c1.center_x + c2.center_x),
                            center_y=0.5 * (c1.center_y + c2.center_y),
                            radius=0.5 * (c1.radius + c2.radius),
                            mass=c1.mass,
                            contacts=c1.contacts + c2.contacts,
                            pre_points=c1.pre_points + c2.pre_points,
                            normals=c1.normals + c2.normals,
                            hits=c1.hits + c2.hits,
                        )
                        self._refit_cluster(trial, exclude=(c1, c2), use_gravity=False)
                        if self._cluster_fit_valid(trial):
                            c1.center_x = trial.center_x
                            c1.center_y = trial.center_y
                            c1.radius = trial.radius
                            c1.mass = trial.mass
                            c1.contacts = trial.contacts
                            c1.pre_points = trial.pre_points
                            c1.normals = trial.normals
                            c1.hits = trial.hits
                            self.impact_clusters.pop(j)
                            self._refit_cluster(c1)
                            merged = True
                            break
                    # Separate adjacent planets whose estimated radii slightly overlap: clamp the less-constrained one
                    if dist >= 40.0:
                        if len(c1.contacts) >= len(c2.contacts) and len(c1.contacts) >= 3:
                            c2.radius = max(20.0, min(c2.radius, dist - c1.radius))
                            c2.mass = (c2.radius ** 3) / 10.0
                        elif len(c2.contacts) > len(c1.contacts) and len(c2.contacts) >= 3:
                            c1.radius = max(20.0, min(c1.radius, dist - c2.radius))
                            c1.mass = (c1.radius ** 3) / 10.0
            if not merged:
                i += 1

    def _joint_optimize_clusters(self, exclusions: tuple[Point, ...] = ()) -> bool:
        """Jointly refine all discovered planets against all acceleration samples, contacts, and barriers in C."""
        accelerator = _RESIDUAL_ACCELERATOR
        if accelerator is None or not self.impact_clusters or self.samples < 8:
            return False
        clusters = self.impact_clusters
        n_planets = len(clusters)
        raw_samples: list[tuple[float, float, float, float]] = []
        for cell in self.cells.values():
            raw = cell.raw
            if not raw:
                continue
            step = max(1, len(raw) // 6)
            for item in raw[::step]:
                raw_samples.append(item)
                if len(raw_samples) >= 2048:
                    break
            if len(raw_samples) >= 2048:
                break
        if len(raw_samples) < 6:
            return False

        px = array("d", (cl.center_x for cl in clusters))
        py = array("d", (cl.center_y for cl in clusters))
        pr = array("d", (cl.radius for cl in clusters))
        old_sig = tuple((round(cl.center_x, 2), round(cl.center_y, 2), round(cl.radius, 2)) for cl in clusters)

        flat_samples = array("d", (v for item in raw_samples for v in item))
        contacts = array("d")
        pre_pts = array("d")
        c_offsets = array("Q", [0])
        for cl in clusters:
            tail_c = cl.contacts[-24:]
            tail_p = cl.pre_points[-24:]
            for pt, pre in zip(tail_c, tail_p):
                contacts.append(pt.x)
                contacts.append(pt.y)
                pre_pts.append(pre.x)
                pre_pts.append(pre.y)
            c_offsets.append(len(contacts) // 2)

        free_pts = array("d")
        for bucket in self.free_space.values():
            for fx, fy in bucket[:4]:
                free_pts.append(fx)
                free_pts.append(fy)
        excl_pts = array("d", (v for pt in exclusions for v in (pt.x, pt.y)))

        double_ptr = ctypes.POINTER(ctypes.c_double)
        size_ptr = ctypes.POINTER(ctypes.c_size_t)
        kernel = accelerator.joint_fit_planets
        kernel.argtypes = [
            ctypes.c_size_t, double_ptr, double_ptr, double_ptr,
            double_ptr, ctypes.c_size_t,
            double_ptr, double_ptr, size_ptr,
            double_ptr, ctypes.c_size_t,
            double_ptr, ctypes.c_size_t,
            ctypes.c_double, ctypes.c_double, ctypes.c_int,
        ]
        kernel.restype = None

        px_a = (ctypes.c_double * n_planets).from_buffer(px)
        py_a = (ctypes.c_double * n_planets).from_buffer(py)
        pr_a = (ctypes.c_double * n_planets).from_buffer(pr)
        samp_a = (ctypes.c_double * len(flat_samples)).from_buffer(flat_samples)
        c_a = (ctypes.c_double * len(contacts)).from_buffer(contacts) if contacts else (ctypes.c_double * 2)()
        p_a = (ctypes.c_double * len(pre_pts)).from_buffer(pre_pts) if pre_pts else (ctypes.c_double * 2)()
        off_a = (ctypes.c_size_t * len(c_offsets)).from_buffer(c_offsets)
        free_a = (ctypes.c_double * len(free_pts)).from_buffer(free_pts) if free_pts else (ctypes.c_double * 2)()
        excl_a = (ctypes.c_double * len(excl_pts)).from_buffer(excl_pts) if excl_pts else (ctypes.c_double * 2)()

        kernel(
            n_planets, px_a, py_a, pr_a,
            samp_a, len(raw_samples),
            c_a, p_a, off_a,
            free_a, len(free_pts) // 2,
            excl_a, len(excl_pts) // 2,
            BATTLEFIELD_W, BATTLEFIELD_H, 2,
        )
        changed = False
        for i, cl in enumerate(clusters):
            nx, ny, nr = px[i], py[i], max(20.0, min(40.0, pr[i]))
            if math.isfinite(nx) and math.isfinite(ny) and math.isfinite(nr):
                cl.center_x = nx
                cl.center_y = ny
                cl.radius = nr
                cl.mass = (nr ** 3) / 10.0
                if (round(nx, 2), round(ny, 2), round(nr, 2)) != old_sig[i]:
                    changed = True
        return changed

    def _discover_matched_filter_planets(self, exclusions: tuple[Point, ...] = ()) -> bool:
        """Detect unimpacted planets directly from unexplained residual acceleration via a C 2D matched filter."""
        accelerator = _RESIDUAL_ACCELERATOR
        if accelerator is None or len(self.impact_clusters) >= 24 or self.samples < 12:
            return False
        clusters = self.impact_clusters
        res_samples = array("d")
        n_res = 0
        for cell in self.cells.values():
            if cell.count < 2 or cell.cached_consistency < 0.55:
                continue
            sx, sy = cell.center_x, cell.center_y
            rax, ray = cell.mean_ax, cell.mean_ay
            inside = False
            for cl in clusters:
                dx = cl.center_x - sx
                dy = cl.center_y - sy
                d2 = dx * dx + dy * dy
                if d2 <= cl.radius * cl.radius * 0.90:
                    inside = True
                    break
                d = math.sqrt(max(d2, cl.radius * cl.radius))
                f = cl.mass / (d * d * d)
                rax -= dx * f
                ray -= dy * f
            if inside:
                continue
            if rax * rax + ray * ray >= 0.0064:
                res_samples.extend((sx, sy, rax, ray))
                n_res += 1
        if n_res < 4:
            return False

        n_known = len(clusters)
        kpx = array("d", (cl.center_x for cl in clusters))
        kpy = array("d", (cl.center_y for cl in clusters))
        kpr = array("d", (cl.radius for cl in clusters))
        free_pts = array("d")
        for bucket in self.free_space.values():
            for fx, fy in bucket[:4]:
                free_pts.append(fx)
                free_pts.append(fy)
        excl_pts = array("d", (v for pt in exclusions for v in (pt.x, pt.y)))

        double_ptr = ctypes.POINTER(ctypes.c_double)
        kernel = accelerator.scan_residual_planets
        kernel.argtypes = [
            double_ptr, ctypes.c_size_t,
            double_ptr, double_ptr, double_ptr, ctypes.c_size_t,
            double_ptr, ctypes.c_size_t,
            double_ptr, ctypes.c_size_t,
            ctypes.c_double, ctypes.c_double,
            double_ptr, ctypes.c_size_t,
        ]
        kernel.restype = ctypes.c_size_t

        res_a = (ctypes.c_double * len(res_samples)).from_buffer(res_samples)
        kpx_a = (ctypes.c_double * n_known).from_buffer(kpx) if n_known else (ctypes.c_double * 1)()
        kpy_a = (ctypes.c_double * n_known).from_buffer(kpy) if n_known else (ctypes.c_double * 1)()
        kpr_a = (ctypes.c_double * n_known).from_buffer(kpr) if n_known else (ctypes.c_double * 1)()
        free_a = (ctypes.c_double * len(free_pts)).from_buffer(free_pts) if free_pts else (ctypes.c_double * 2)()
        excl_a = (ctypes.c_double * len(excl_pts)).from_buffer(excl_pts) if excl_pts else (ctypes.c_double * 2)()
        out_a = (ctypes.c_double * 12)()

        found = kernel(
            res_a, n_res,
            kpx_a, kpy_a, kpr_a, n_known,
            free_a, len(free_pts) // 2,
            excl_a, len(excl_pts) // 2,
            BATTLEFIELD_W, BATTLEFIELD_H,
            out_a, 4,
        )
        if not found:
            return False

        added = False
        for idx in range(found):
            if len(self.impact_clusters) >= 24:
                break
            cx, cy, est_r = out_a[3 * idx], out_a[3 * idx + 1], max(20.0, min(40.0, out_a[3 * idx + 2]))
            if any(math.hypot(cx - cl.center_x, cy - cl.center_y) < cl.radius + est_r - 1.0 for cl in self.impact_clusters):
                continue
            cand = ImpactCluster(center_x=cx, center_y=cy, radius=est_r, mass=(est_r ** 3) / 10.0, hits=1)
            self._refit_cluster(cand)
            if self.max_clear_radius(cand.center_x, cand.center_y) < cand.radius - 1.0:
                continue
            if any(math.hypot(cand.center_x - p.x, cand.center_y - p.y) < cand.radius + PLANET_PLAYER_CLEARANCE for p in exclusions):
                continue
            local = self._local_residual_samples(cand.center_x, cand.center_y, exclude=cand)
            if len(local) < 3:
                continue
            null_loss = sum(
                min(0.35, (rax * rax + ray * ray) / (0.08 + rax * rax + ray * ray))
                for _, _, rax, ray in local
            ) / len(local)
            fit_loss = self._gravity_fit_loss(cand.center_x, cand.center_y, cand.radius, local)
            if fit_loss < null_loss * 0.65:
                self.impact_clusters.append(cand)
                self._invalidate_cache_around(cand.center_x, cand.center_y)
                added = True
        return added

    def observe_path(
        self,
        path: tuple[Point, ...],
        player_positions: tuple[Point, ...] = (),
        angle: float | None = None,
        speed: float | None = None,
        *,
        possible_player_hit: bool = False,
    ) -> int:
        """Estimate frame-level acceleration using full-step central differences and fit planet impact circles."""
        before = self.samples
        path_id = self.paths_seen
        self.paths_seen += 1
        if angle is not None and speed is not None and 2 <= len(path) < 1999:
            from trajectory_fit import TrajectoryObservation

            self._trajectory_observations.append(TrajectoryObservation(path, angle, speed, terminal_sample=True))
            del self._trajectory_observations[:-32]

        # 1. Record non-terminal points in free_space (missile survived every point in path[:-1])
        if len(path) >= 2:
            for pt in path[:-1]:
                self._record_free_point(pt.x, pt.y)

        # 2. Record full-step acceleration samples (exclude path[-1], which is a fractional collision substep)
        touched_cells: set[tuple[int, int]] = set()
        if angle is not None and speed is not None and len(path) == 2:
            # path[1] is the terminal fractional collision substep, never a full 1-frame step.
            self.dropped += 1
        elif angle is not None and speed is not None and len(path) >= 3:
            vx0 = speed * math.cos(math.radians(angle))
            vy0 = -speed * math.sin(math.radians(angle))
            ax0 = 2.0 * (path[1].x - path[0].x - vx0)
            ay0 = 2.0 * (path[1].y - path[0].y - vy0)
            if math.hypot(ax0, ay0) <= MAX_ACCELERATION:
                cell = (math.floor(path[0].x / CELL_SIZE), math.floor(path[0].y / CELL_SIZE))
                sample = self.cells.setdefault(cell, AccelerationCell())
                sample.add(path[0], Point(ax0, ay0))
                sample.path_ids.add(path_id)
                self.samples += 1
                touched_cells.add(cell)
            else:
                self.dropped += 1
        for previous, current, following in zip(path[:-3], path[1:-2], path[2:-1]):
            ax = following.x - 2.0 * current.x + previous.x
            ay = following.y - 2.0 * current.y + previous.y
            if math.hypot(ax, ay) > MAX_ACCELERATION:
                self.dropped += 1
                continue
            cell = (math.floor(current.x / CELL_SIZE), math.floor(current.y / CELL_SIZE))
            sample = self.cells.setdefault(cell, AccelerationCell())
            sample.add(current, Point(ax, ay))
            sample.path_ids.add(path_id)
            self.samples += 1
            touched_cells.add(cell)

        # 3. Correlate terminal planet impact with pre-impact trajectory and free space
        cluster_changed = False
        if not possible_player_hit and (len(path) >= 3 or (len(path) == 2 and angle is not None and speed is not None)) and len(path) < 1999:
            end = path[-1]
            if 0.0 <= end.x <= BATTLEFIELD_W and 0.0 <= end.y <= BATTLEFIELD_H:
                if all(math.hypot(end.x - p.x, end.y - p.y) > 8.0 for p in player_positions):
                    pre = path[-2]
                    if math.hypot(end.x - pre.x, end.y - pre.y) < 0.5 and len(path) >= 3:
                        pre = path[-3]
                    dx, dy = end.x - pre.x, end.y - pre.y
                    dmag = math.hypot(dx, dy)
                    if dmag > 1e-6:
                        vux, vuy = dx / dmag, dy / dmag
                    elif angle is not None and speed is not None:
                        vux = math.cos(math.radians(angle))
                        vuy = -math.sin(math.radians(angle))
                    else:
                        vux, vuy = 1.0, 0.0

                    ux, uy = vux, vuy
                    est_r = 28.0
                    est_cx = end.x + est_r * ux
                    est_cy = end.y + est_r * uy
                    if len(path) >= 4:
                        p0, p1, p2 = path[-4], path[-3], path[-2]
                        ax = p2.x - 2.0 * p1.x + p0.x
                        ay = p2.y - 2.0 * p1.y + p0.y
                        # Subtract pull of distant already-known clusters at p1
                        for other_c in self.impact_clusters:
                            if math.hypot(end.x - other_c.center_x, end.y - other_c.center_y) > other_c.radius + 35.0:
                                odx = other_c.center_x - p1.x
                                ody = other_c.center_y - p1.y
                                od_sq = odx * odx + ody * ody
                                if od_sq > other_c.radius * other_c.radius:
                                    od = math.sqrt(od_sq)
                                    oa = other_c.mass / (od_sq * od)
                                    ax -= odx * oa
                                    ay -= ody * oa
                        amag = math.hypot(ax, ay)
                        if 0.06 < amag <= MAX_ACCELERATION:
                            uax, uay = ax / amag, ay / amag
                            best_ray_loss = math.inf
                            solved: tuple[float, float, float] | None = None
                            for s_int in range(18, 95, 2):
                                s = float(s_int)
                                cx = p1.x + s * uax
                                cy = p1.y + s * uay
                                r = math.hypot(cx - end.x, cy - end.y)
                                if not (18.0 <= r <= 42.0):
                                    continue
                                if math.hypot(cx - p2.x, cy - p2.y) <= r - 0.5:
                                    continue
                                r_c = max(20.0, min(40.0, r))
                                a_pred = (r_c ** 3) / (10.0 * s * s)
                                clear_r = self.max_clear_radius(cx, cy)
                                loss = abs(a_pred - amag) / amag
                                if clear_r < r_c - 1.0:
                                    loss += 5.0 * (r_c - 1.0 - clear_r)
                                if loss < best_ray_loss:
                                    best_ray_loss = loss
                                    solved = (cx, cy, r_c)
                            if solved is not None:
                                est_cx, est_cy, est_r = solved
                                ndx, ndy = est_cx - end.x, est_cy - end.y
                                nmag = math.hypot(ndx, ndy)
                                if nmag > 1e-6:
                                    ux, uy = ndx / nmag, ndy / nmag

                    matched_cluster: ImpactCluster | None = None
                    best_match_dist = math.inf
                    for cluster in self.impact_clusters:
                        dist_to_center = math.hypot(est_cx - cluster.center_x, est_cy - cluster.center_y)
                        dist_from_contact = math.hypot(end.x - cluster.center_x, end.y - cluster.center_y)
                        dist_pre = math.hypot(pre.x - cluster.center_x, pre.y - cluster.center_y)
                        if dist_pre < dist_from_contact - 1.5:
                            continue
                        if (cluster.center_x - end.x) * vux + (cluster.center_y - end.y) * vuy < -4.0:
                            continue
                        if any((end.x - c_pt.x) ** 2 + (end.y - c_pt.y) ** 2 > 6642.0 for c_pt in cluster.contacts[-16:]):
                            continue
                        if len(cluster.contacts) >= 3:
                            cand_match = (
                                abs(dist_from_contact - cluster.radius) <= 6.5
                                and (cluster.center_x - end.x) * ux + (cluster.center_y - end.y) * uy >= 0.25 * dist_from_contact
                            ) or (abs(dist_from_contact - cluster.radius) <= 8.5 and dist_to_center <= 36.0)
                        else:
                            cand_match = dist_to_center <= 38.0 or (
                                dist_from_contact <= cluster.radius + 12.0 and dist_to_center <= 48.0
                            )
                        if cand_match and dist_to_center < best_match_dist:
                            if len(cluster.contacts) >= 8 and abs(dist_from_contact - cluster.radius) <= 3.0:
                                best_match_dist = dist_to_center
                                matched_cluster = cluster
                            else:
                                trial = ImpactCluster(
                                    center_x=cluster.center_x,
                                    center_y=cluster.center_y,
                                    radius=cluster.radius,
                                    mass=cluster.mass,
                                    contacts=[*cluster.contacts, end],
                                    pre_points=[*cluster.pre_points, pre],
                                    normals=[*cluster.normals, (ux, uy)],
                                    hits=cluster.hits + 1,
                                )
                                self._refit_cluster(trial, exclude=cluster, use_gravity=False)
                                if self._cluster_fit_valid(trial):
                                    best_match_dist = dist_to_center
                                    matched_cluster = cluster

                    if matched_cluster is not None:
                        matched_cluster.hits += 1
                        matched_cluster.contacts.append(end)
                        matched_cluster.pre_points.append(pre)
                        matched_cluster.normals.append((ux, uy))
                        if len(matched_cluster.contacts) <= 10 or matched_cluster.hits % 4 == 0:
                            self._refit_cluster(matched_cluster)
                            self._merge_overlapping_clusters()
                        self._invalidate_cache_around(matched_cluster.center_x, matched_cluster.center_y)
                        cluster_changed = True
                    else:
                        new_cluster = ImpactCluster(
                            center_x=est_cx,
                            center_y=est_cy,
                            radius=est_r,
                            mass=(est_r ** 3) / 10.0,
                            contacts=[end],
                            pre_points=[pre],
                            normals=[(ux, uy)],
                            hits=1,
                        )
                        self._refit_cluster(new_cluster)
                        self.impact_clusters.append(new_cluster)
                        self._merge_overlapping_clusters()
                        if len(self.impact_clusters) > 32:
                            weakest = min(
                                range(len(self.impact_clusters)),
                                key=lambda idx: (
                                    self.impact_clusters[idx].hits > 0,
                                    self.impact_clusters[idx].hits,
                                    len(self.impact_clusters[idx].contacts),
                                ),
                            )
                            self.impact_clusters.pop(weakest)
                        self._invalidate_cache_around(new_cluster.center_x, new_cluster.center_y)
                        cluster_changed = True

        # 4. Triangulate non-impacted planets from high-curvature slingshot periapsis peaks
        if len(path) >= 8 and len(self.impact_clusters) < 24:
            res_accs: list[tuple[float, float, float, float, float]] = []
            for previous, current, following in zip(path[:-3], path[1:-2], path[2:-1]):
                rax = following.x - 2.0 * current.x + previous.x
                ray = following.y - 2.0 * current.y + previous.y
                if abs(rax) > MAX_ACCELERATION or abs(ray) > MAX_ACCELERATION:
                    res_accs.append((current.x, current.y, 0.0, 0.0, 0.0))
                    continue
                for cl in self.impact_clusters:
                    cdx = cl.center_x - current.x
                    cdy = cl.center_y - current.y
                    cd_sq = cdx * cdx + cdy * cdy
                    if cd_sq > cl.radius * cl.radius:
                        cd = math.sqrt(cd_sq)
                        ca = cl.mass / (cd_sq * cd)
                        rax -= cdx * ca
                        ray -= cdy * ca
                rmag = math.hypot(rax, ray)
                res_accs.append((current.x, current.y, rax, ray, rmag))

            for idx in range(2, len(res_accs) - 2):
                x0, y0, ax0, ay0, m0 = res_accs[idx]
                if m0 < 0.18 or m0 < res_accs[idx - 1][4] or m0 < res_accs[idx + 1][4]:
                    continue
                found_k = False
                for k in (2, 3, 1, 4):
                    if idx - k < 0 or idx + k >= len(res_accs):
                        continue
                    x1, y1, ax1, ay1, m1 = res_accs[idx - k]
                    x2, y2, ax2, ay2, m2 = res_accs[idx + k]
                    if m1 < 0.08 or m2 < 0.08:
                        continue
                    u1x, u1y = ax1 / m1, ay1 / m1
                    u2x, u2y = ax2 / m2, ay2 / m2
                    denom = u1x * u2y - u1y * u2x
                    if abs(denom) < 0.16:
                        continue
                    ox_d, oy_d = x2 - x1, y2 - y1
                    s1 = (ox_d * u2y - oy_d * u2x) / denom
                    s2 = (ox_d * u1y - oy_d * u1x) / denom
                    if not (18.0 <= s1 <= 150.0 and 18.0 <= s2 <= 150.0):
                        continue
                    cx = x1 + s1 * u1x
                    cy = y1 + s1 * u1y
                    if not (20.0 <= cx <= 1865.0 and 20.0 <= cy <= 1040.0):
                        continue
                    pdx, pdy = cx - x0, cy - y0
                    d_peak = math.hypot(pdx, pdy)
                    if not (18.0 <= d_peak <= 140.0):
                        continue
                    if (pdx * ax0 + pdy * ay0) / (d_peak * m0) < 0.88:
                        continue
                    est_m = m0 * d_peak * d_peak
                    if not (600.0 <= est_m <= 7200.0):
                        continue
                    est_r = max(20.0, min(40.0, (10.0 * est_m) ** (1.0 / 3.0)))
                    clear_r = self.max_clear_radius(cx, cy)
                    if clear_r < 20.0 or est_r > d_peak - 1.5:
                        continue
                    if any(
                        math.hypot(cx - p.x, cy - p.y) < est_r + PLANET_PLAYER_CLEARANCE
                        for p in player_positions
                    ):
                        continue
                    # Check against existing clusters
                    flyby_matched = False
                    for cl in self.impact_clusters:
                        dist_cl = math.hypot(cx - cl.center_x, cy - cl.center_y)
                        if dist_cl < cl.radius + est_r - 2.0:
                            flyby_matched = True
                            if not cl.contacts and dist_cl <= 28.0:
                                w = 1.0 / (cl.hits + 1.0)
                                cl.center_x = (1.0 - w) * cl.center_x + w * cx
                                cl.center_y = (1.0 - w) * cl.center_y + w * cy
                                cl.radius = max(20.0, min(40.0, (1.0 - w) * cl.radius + w * est_r))
                                cl.mass = (cl.radius ** 3) / 10.0
                                cl.hits += 1
                                cluster_changed = True
                            break
                    if not flyby_matched and len(self.impact_clusters) < 28:
                        flyby_cl = ImpactCluster(
                            center_x=cx,
                            center_y=cy,
                            radius=est_r,
                            mass=(est_r ** 3) / 10.0,
                            hits=1,
                        )
                        self._refit_cluster(flyby_cl)
                        self.impact_clusters.append(flyby_cl)
                        self._invalidate_cache_around(flyby_cl.center_x, flyby_cl.center_y)
                        cluster_changed = True
                    found_k = True
                    break

        if self.impact_clusters:
            # Always prune flyby-only clusters intersected by free space
            kept = [
                cl for cl in self.impact_clusters
                if cl.contacts or self.max_clear_radius(cl.center_x, cl.center_y) >= 19.5
            ]
            if len(kept) != len(self.impact_clusters):
                self.impact_clusters = kept
                cluster_changed = True
            if self.impact_clusters:
                # O(1) amortized round-robin multi-planet refinement as neighbors are discovered
                rr_idx = self.paths_seen % len(self.impact_clusters)
                rr_cl = self.impact_clusters[rr_idx]
                old_sig = (round(rr_cl.center_x, 1), round(rr_cl.center_y, 1), round(rr_cl.radius, 1))
                self._refit_cluster(rr_cl)
                if not rr_cl.contacts:
                    local = self._local_residual_samples(rr_cl.center_x, rr_cl.center_y, exclude=rr_cl)
                    if len(local) >= 2:
                        null_loss = sum(
                            min(0.35, (rax * rax + ray * ray) / (0.08 + rax * rax + ray * ray))
                            for _, _, rax, ray in local
                        ) / len(local)
                        fit_loss = self._gravity_fit_loss(rr_cl.center_x, rr_cl.center_y, rr_cl.radius, local)
                        if fit_loss >= null_loss * 0.78:
                            self.impact_clusters.pop(rr_idx)
                            cluster_changed = True
                            rr_cl = None  # type: ignore[assignment]
                if rr_cl is not None and (round(rr_cl.center_x, 1), round(rr_cl.center_y, 1), round(rr_cl.radius, 1)) != old_sig:
                    cluster_changed = True
                if cluster_changed:
                    self._merge_overlapping_clusters()

        if self.paths_seen >= 6 and self.paths_seen % 6 == 0 and len(self.impact_clusters) < 24:
            if self._discover_matched_filter_planets(player_positions):
                self._merge_overlapping_clusters()
                cluster_changed = True

        if self.impact_clusters and (
            (cluster_changed and (self.paths_seen <= 20 or self.paths_seen % 3 == 0))
            or self.paths_seen % 8 == 0
        ):
            if self._joint_optimize_clusters(player_positions):
                self._merge_overlapping_clusters()
                cluster_changed = True

        if (
            self.paths_seen % 8 == 4
            and self.impact_clusters
            and len(self._trajectory_observations) >= 4
        ):
            from trajectory_fit import PlanetFit, fit_planets_to_trajectories

            initial = tuple(
                PlanetFit(cluster.center_x, cluster.center_y, cluster.radius, cluster.mass)
                for cluster in self.impact_clusters
            )
            fitted = fit_planets_to_trajectories(tuple(self._trajectory_observations), initial)
            if fitted.final_loss < fitted.initial_loss:
                for cluster, planet in zip(self.impact_clusters, fitted.planets, strict=True):
                    cluster.center_x = planet.x
                    cluster.center_y = planet.y
                    cluster.radius = planet.radius
                    cluster.mass = planet.mass
                self.acceleration_cache.clear()
                self.residual_cache.clear()
                cluster_changed = True

        if cluster_changed or self.paths_seen <= 16 or self.paths_seen % 4 == 0:
            self._cached_planets = None
            self.planet_version += 1
        if touched_cells and (self.acceleration_cache or self.residual_cache or self._residual_cells):
            ratio = CELL_SIZE / RESIDUAL_GRID
            for cx, cy in touched_cells:
                self._residual_cells.pop((cx, cy), None)
                min_kx = math.floor((cx - 2) * ratio)
                max_kx = math.ceil((cx + 3) * ratio)
                min_ky = math.floor((cy - 2) * ratio)
                max_ky = math.ceil((cy + 3) * ratio)
                for kx in range(min_kx, max_kx + 1):
                    for ky in range(min_ky, max_ky + 1):
                        self.acceleration_cache.pop((kx, ky), None)
                        self.residual_cache.pop((kx, ky), None)

        return self.samples - before

    def clear(self) -> None:
        self.cells.clear()
        self.samples = 0
        self.paths_seen = 0
        self.dropped = 0
        self.acceleration_cache.clear()
        self.residual_cache.clear()
        self._residual_cells.clear()
        self.impact_clusters.clear()
        self.free_space.clear()
        self._cached_planets = None
        self._planet_tuple = None
        self._cached_residuals_list = None
        self._cached_residuals_samples = -1
        self._cached_residuals_version = -1
        self._trajectory_observations.clear()
        self.planet_version += 1

    def seed_known_planets(self, planets: tuple[_KnownPlanet, ...]) -> None:
        """Install authoritative planet records for like-for-like planner comparisons."""
        self._cached_planets = tuple(
            PlanetRegion(
                x=planet.x,
                y=planet.y,
                supporting_paths=4,
                ray_intersections=6,
                near_spawn=False,
                mass=planet.mass,
                radius=planet.radius,
                hits=2,
            )
            for planet in planets
        )
        self._planet_tuple = None
        self._residual_cells.clear()
        self.acceleration_cache.clear()
        self.residual_cache.clear()
        self.planet_version += 1

    def obstacles(
        self,
        player_positions: tuple[Point, ...] = (),
        spawn_points: tuple[Point, ...] = (),
    ) -> tuple[tuple[float, float, float], ...]:
        """Return inferred planet obstacles as (x, y, radius) spheres with safety margin to avoid."""
        exclusions = tuple(dict.fromkeys((*player_positions, *spawn_points)))
        regions = self.planet_regions(player_positions, spawn_points)
        result: list[tuple[float, float, float]] = []
        for region in regions:
            confidence = 1.0
            if os.environ.get("NW_HIDDEN_ACCURACY", "1") != "0" and not region.hits:
                confidence = min(1.0, region.supporting_paths / 4.0, region.ray_intersections / 6.0)
                if confidence < 0.25:
                    continue
            margin = 5.5 if region.hits <= 1 else (3.5 if region.hits == 2 else 2.2)
            r_obs = (region.radius + margin) * confidence
            min_p_dist = min((math.hypot(region.x - p.x, region.y - p.y) for p in exclusions), default=math.inf)
            if min_p_dist < region.radius + PLANET_PLAYER_CLEARANCE:
                continue
            if min_p_dist < r_obs + 2.0:
                r_obs = max(region.radius * confidence, min_p_dist - 2.0)
            result.append((region.x, region.y, r_obs))
        return tuple(result)

    def planet_regions(
        self,
        player_positions: tuple[Point, ...] = (),
        spawn_points: tuple[Point, ...] = (),
    ) -> tuple[PlanetRegion, ...]:
        """Correlate physical collision clusters, free-space flight paths, and residual gravity rays into planets."""
        exclusions = tuple(dict.fromkeys((*player_positions, *spawn_points)))
        if self._cached_planets is not None:
            if not exclusions:
                regions = self._cached_planets
            else:
                regions = tuple(
                r for r in self._cached_planets
                if all(math.hypot(r.x - p.x, r.y - p.y) >= r.radius + PLANET_PLAYER_CLEARANCE for p in exclusions)
            )
            return self._filter_handout_spawn_regions(regions, spawn_points)

        final_regions: list[PlanetRegion] = []

        # 1. Primary planets from physical impact clusters
        for cluster in self.impact_clusters:
            if any(
                math.hypot(cluster.center_x - player.x, cluster.center_y - player.y)
                < cluster.radius + PLANET_PLAYER_CLEARANCE
                for player in exclusions
            ):
                continue
            cell_masses: list[float] = []
            supporting_paths = set()
            if len(cluster.contacts) < 3:
                for sample in self.cells.values():
                    dx = cluster.center_x - sample.center_x
                    dy = cluster.center_y - sample.center_y
                    d = math.hypot(dx, dy)
                    if cluster.radius + 5.0 < d < 180.0:
                        sax, say = sample.mean_ax, sample.mean_ay
                        for other in self.impact_clusters:
                            if other is cluster:
                                continue
                            odx = other.center_x - sample.center_x
                            ody = other.center_y - sample.center_y
                            od_sq = odx * odx + ody * ody
                            if od_sq > other.radius * other.radius:
                                od = math.sqrt(od_sq)
                                oa = other.mass / (od_sq * od)
                                sax -= odx * oa
                                say -= ody * oa
                        amag = math.hypot(sax, say)
                        if amag >= 0.08:
                            cos_align = (sax * dx + say * dy) / (amag * d)
                            if cos_align >= 0.65:
                                m = amag * (d * d)
                                if 600.0 <= m <= 7000.0:
                                    cell_masses.append(m)
                                    supporting_paths.update(sample.path_ids)
            if not cluster.contacts and self.max_clear_radius(cluster.center_x, cluster.center_y) < 19.5:
                continue
            est_r = cluster.radius
            est_r = max(20.0, min(40.0, est_r))
            est_m = (est_r ** 3) / 10.0
            cluster.radius = est_r
            cluster.mass = est_m
            near_spawn = any(
                math.hypot(cluster.center_x - p.x, cluster.center_y - p.y)
                <= cluster.radius + PLANET_PLAYER_CLEARANCE + 20.0
                for p in exclusions
            )
            final_regions.append(
                PlanetRegion(
                    x=cluster.center_x,
                    y=cluster.center_y,
                    supporting_paths=max(cluster.hits, len(supporting_paths)),
                    ray_intersections=cluster.hits * 2 + len(cell_masses),
                    near_spawn=near_spawn,
                    mass=est_m,
                    radius=est_r,
                    contacts=tuple(cluster.contacts),
                    hits=cluster.hits,
                )
            )

        if len(final_regions) > 24:
            final_regions.sort(key=lambda r: (r.hits >= 2, r.hits, r.supporting_paths), reverse=True)
            del final_regions[24:]

        if len(final_regions) >= 24:
            result = tuple(final_regions)
            self._cached_planets = result
            return self._filter_handout_spawn_regions(result, spawn_points)

        # 2. Secondary non-collided planets from RESIDUAL curvature rays (after subtracting known impact planets)
        sources: list[tuple[Point, float, float, float, set[int]]] = []
        for sample in self.cells.values():
            if sample.cached_consistency < 0.60:
                continue
            rax = sample.mean_ax
            ray = sample.mean_ay
            for cluster in self.impact_clusters:
                cdx = cluster.center_x - sample.center_x
                cdy = cluster.center_y - sample.center_y
                cd_sq = cdx * cdx + cdy * cdy
                if cd_sq > cluster.radius * cluster.radius:
                    cd = math.sqrt(cd_sq)
                    ca = cluster.mass / (cd_sq * cd)
                    rax -= cdx * ca
                    ray -= cdy * ca
            magnitude = math.hypot(rax, ray)
            if magnitude < 0.16:
                continue
            center = sample.position
            sources.append((center, rax / magnitude, ray / magnitude, magnitude, sample.path_ids))

        votes: dict[tuple[int, int], tuple[set[int], set[tuple[int, int]], float, float]] = {}
        for source_index, (point, dx, dy, _, path_ids) in enumerate(sources):
            for other, ox, oy, _, other_paths in sources[source_index + 1 :]:
                if len(path_ids | other_paths) < 2:
                    continue
                denominator = dx * oy - dy * ox
                if abs(denominator) < 0.18:
                    continue
                offset_x, offset_y = other.x - point.x, other.y - point.y
                distance = (offset_x * oy - offset_y * ox) / denominator
                other_distance = (offset_x * dy - offset_y * dx) / denominator
                if not (15.0 < distance <= 190.0 and 15.0 < other_distance <= 190.0):
                    continue
                x, y = point.x + distance * dx, point.y + distance * dy
                if x < 20.0 or x > 1865.0 or y < 20.0 or y > 1040.0:
                    continue
                if self.max_clear_radius(x, y) < 22.0:
                    continue
                if any(
                    math.hypot(x - existing.x, y - existing.y) < existing.radius + 28.0
                    for existing in final_regions
                ):
                    continue
                if any(
                    math.hypot(x - player.x, y - player.y) < 24.0
                    for player in exclusions
                ):
                    continue
                region = (math.floor(x / VOTE_BIN_SIZE), math.floor(y / VOTE_BIN_SIZE))
                supporting_paths, path_pairs, x_total, y_total = votes.setdefault(region, (set(), set(), 0.0, 0.0))
                supporting_paths.update(path_ids | other_paths)
                new_pairs = {
                    (min(path_a, path_b), max(path_a, path_b))
                    for path_a in path_ids
                    for path_b in other_paths
                    if path_a != path_b
                }
                new_pairs -= path_pairs
                if new_pairs:
                    path_pairs.update(new_pairs)
                    votes[region] = supporting_paths, path_pairs, x_total + x, y_total + y

        candidates: list[PlanetRegion] = []
        for paths, path_pairs, x_total, y_total in votes.values():
            intersections = len(path_pairs)
            # Two independent paths are sufficient for a real low-hit planet, but
            # require several pairwise intersections to avoid one noisy crossing.
            if len(paths) < 2 or intersections < 3:
                continue
            xc = x_total / intersections
            yc = y_total / intersections
            clear_r = self.max_clear_radius(xc, yc)
            if clear_r < 20.0:
                continue

            # Verify nearby residual cells pull inward toward (xc, yc)
            inward_masses: list[float] = []
            outward_count = 0
            for center, ux, uy, mag, _ in sources:
                dx = xc - center.x
                dy = yc - center.y
                d = math.hypot(dx, dy)
                if 20.0 < d < 170.0:
                    cos_align = (ux * dx + uy * dy) / d
                    if cos_align >= 0.60:
                        m = mag * (d * d)
                        if 800.0 <= m <= 6000.0:
                            inward_masses.append(m)
                    elif cos_align < -0.15:
                        outward_count += 1

            if len(inward_masses) < 2 or len(inward_masses) <= outward_count * 2:
                continue

            inward_masses.sort()
            est_m = max(800.0, min(6000.0, inward_masses[len(inward_masses) // 2]))
            est_r = max(20.0, min(40.0, (10.0 * est_m) ** (1.0 / 3.0)))
            est_m = (est_r ** 3) / 10.0
            near_spawn = any(
                math.hypot(xc - player.x, yc - player.y) <= est_r + PLANET_PLAYER_CLEARANCE + 20.0
                for player in exclusions
            )
            if any(math.hypot(xc - p.x, yc - p.y) < est_r + PLANET_PLAYER_CLEARANCE for p in exclusions):
                continue
            candidates.append(PlanetRegion(xc, yc, len(paths), intersections, near_spawn, est_m, est_r))

        if len(final_regions) > 24:
            final_regions.sort(key=lambda r: (r.hits >= 2, r.hits, r.supporting_paths), reverse=True)
            del final_regions[24:]

        candidates.sort(key=lambda region: (region.supporting_paths, region.ray_intersections), reverse=True)
        for cand in candidates:
            # Strong existing regions get a 12-unit exclusion margin beyond
            # non-overlap; weaker distinct candidates retain the physical test.
            if all(
                math.hypot(cand.x - existing.x, cand.y - existing.y)
                >= (cand.radius + existing.radius + (12.0 if existing.hits >= 2 else 0.0))
                for existing in final_regions
            ):
                final_regions.append(cand)
                if len(final_regions) >= 24:
                    break

        result = tuple(final_regions)
        self._cached_planets = result
        return self._filter_handout_spawn_regions(result, spawn_points)

    @staticmethod
    def _filter_handout_spawn_regions(
        regions: tuple[PlanetRegion, ...],
        spawn_points: tuple[Point, ...],
    ) -> tuple[PlanetRegion, ...]:
        if not _handout_spawn_filter_enabled():
            return regions
        return tuple(
            region
            for region in regions
            if all(
                math.hypot(region.x - spawn.x, region.y - spawn.y)
                >= region.radius + PLANET_PLAYER_CLEARANCE
                for spawn in spawn_points
            )
        )

    def acceleration_at(self, point: Point) -> tuple[float, float, float]:
        """Memoize the smoothed field on a 20-unit grid while evaluating shot candidates."""
        return self.acceleration_at_xy(point.x, point.y)

    def acceleration_at_xy(self, px: float, py: float) -> tuple[float, float, float]:
        key = (math.floor(px * 0.05), math.floor(py * 0.05))
        try:
            return self.acceleration_cache[key]
        except KeyError:
            cached = self._estimate_at_xy((key[0] + 0.5) * 20.0, (key[1] + 0.5) * 20.0)
            self.acceleration_cache[key] = cached
            return cached

    def _estimate_at(self, point: Point) -> tuple[float, float, float]:
        return self._estimate_at_xy(point.x, point.y)

    def _estimate_at_xy(self, px: float, py: float) -> tuple[float, float, float]:
        """Return exact analytical planet gravity plus the smoothed residual and confidence."""
        planets = self.planet_tuple()
        pax = pay = 0.0
        for cx, cy, r_sq, m in planets:
            dx, dy = cx - px, cy - py
            d_sq = dx * dx + dy * dy
            if d_sq < r_sq:
                d_sq = r_sq
            f = m / (d_sq * math.sqrt(d_sq))
            pax += dx * f
            pay += dy * f
        rax, ray, cov = self.residual_at_xy(px, py)
        base_conf = min(0.55, 0.024 * len(planets))
        confidence = min(1.0, base_conf + (1.0 - base_conf) * cov)
        return pax + rax, pay + ray, confidence
