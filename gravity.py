"""Online gravity-field learning from publicly visible shot paths."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

CELL_SIZE = 100.0
VOTE_BIN_SIZE = 60.0
FREE_SPACE_BIN = 20.0
MAX_ACCELERATION = 8.0
MIN_SOURCE_ACCELERATION = 0.12
PLANET_PLAYER_CLEARANCE = 15.0
RAW_SAMPLES_PER_CELL = 48
RESIDUAL_GRID = 20.0
"""Residual (unexplained) acceleration is smooth, so it is cached on a 20-unit grid."""


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float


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
            self.raw[self.count % RAW_SAMPLES_PER_CELL] = (position.x, position.y, acceleration.x, acceleration.y)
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

    # ── Physical planet model ────────────────────────────────────────────────
    def planet_tuple(self) -> tuple[tuple[float, float, float, float], ...]:
        """Confirmed planets as (x, y, radius_sq, mass); gravity from these is computed exactly (M/d²)."""
        if self._planet_tuple is None or self._planet_tuple_version != self.planet_version:
            regions = self.planet_regions()
            new_tuple = tuple((r.x, r.y, r.radius * r.radius, r.mass) for r in regions)
            if new_tuple != self._planet_tuple:
                self._planet_tuple = new_tuple
                self._residual_cells.clear()
            self._planet_tuple_version = self.planet_version
        return self._planet_tuple

    def cell_residuals_list(self) -> list[tuple[float, float, float, float, float, int]]:
        """Return (center_x, center_y, rx, ry, reliability, count) for all observed cells."""
        if (
            self._cached_residuals_list is not None
            and self._cached_residuals_samples == self.samples
            and self._cached_residuals_version == self.planet_version
        ):
            return self._cached_residuals_list
        out: list[tuple[float, float, float, float, float, int]] = []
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
        if self._residual_version != self.planet_version:
            self._residual_cells.clear()
            self._residual_version = self.planet_version
        cached = self._residual_cells.get(key)
        if cached is not None and cached[3] == sample.count:
            return cached[0], cached[1], cached[2]
        planets = self.planet_tuple()
        sx = sy = sxx = 0.0
        n = 0
        for x, y, ax, ay in sample.raw:
            near = False
            for cx, cy, r_sq, _ in planets:
                if (cx - x) ** 2 + (cy - y) ** 2 < r_sq * 1.65:
                    near = True  # sensitive to small center errors; skip
                    break
            if near:
                continue
            pax = pay = 0.0
            for cx, cy, r_sq, m in planets:
                dx, dy = cx - x, cy - y
                d_sq = dx * dx + dy * dy
                if d_sq < r_sq:
                    d_sq = r_sq
                f = m / (d_sq * math.sqrt(d_sq))
                pax += dx * f
                pay += dy * f
            rx, ry = ax - pax, ay - pay
            sx += rx
            sy += ry
            sxx += rx * rx + ry * ry
            n += 1
        if n == 0:
            mx = my = weight = 0.0
        else:
            mx, my = sx / n, sy / n
            var = max(0.0, sxx / n - mx * mx - my * my)
            # Reliable if the residual is consistent across samples (true field) rather than noise.
            weight = min(1.0, n / 6.0) / (1.0 + var / (mx * mx + my * my + 0.0004))
        self._residual_cells[key] = (mx, my, weight, sample.count)
        return mx, my, weight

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
        for xi in range(cell_x - 1, cell_x + 2):
            for yi in range(cell_y - 1, cell_y + 2):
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
        min_kx = (cx - 2) * 5
        max_kx = (cx + 3) * 5
        min_ky = (cy - 2) * 5
        max_ky = (cy + 3) * 5
        for kx in range(min_kx, max_kx + 1):
            for ky in range(min_ky, max_ky + 1):
                self.acceleration_cache.pop((kx, ky), None)
                self.residual_cache.pop((kx, ky), None)

    def _refit_cluster(self, cluster: ImpactCluster) -> None:
        """Fit planet center and radius to surface contacts, exterior pre-points, inward normals, and free space."""
        contacts = cluster.contacts[-24:]
        pre_points = cluster.pre_points[-24:]
        normals = cluster.normals[-24:]
        k = len(contacts)
        if k == 0:
            return

        if k == 1:
            p = contacts[0]
            q = pre_points[0]
            nx, ny = normals[0]
            base_angle = math.atan2(ny, nx)
            r0 = max(20.0, min(40.0, cluster.radius))
            best_loss = math.inf
            best_cx, best_cy, best_r = cluster.center_x, cluster.center_y, r0
            for deg_off in (0.0, -10.0, 10.0, -20.0, 20.0, -32.0, 32.0):
                ang = base_angle + math.radians(deg_off)
                ux, uy = math.cos(ang), math.sin(ang)
                for r in (r0, 28.0, 24.0, 33.0, 21.0, 38.0):
                    cx = p.x + r * ux
                    cy = p.y + r * uy
                    dq = math.hypot(q.x - cx, q.y - cy)
                    clear_r = self.max_clear_radius(cx, cy)
                    loss = abs(r - r0) * 0.4 + abs(deg_off) * 0.12
                    if dq <= r + 0.5:
                        loss += 60.0 * (r + 1.0 - dq) ** 2
                    if clear_r < r - 1.0:
                        loss += 80.0 * (r - 1.0 - clear_r) ** 2
                    if loss < best_loss:
                        best_loss = loss
                        best_cx, best_cy, best_r = cx, cy, r
            cluster.center_x = best_cx
            cluster.center_y = best_cy
            cluster.radius = max(20.0, min(40.0, best_r))
            cluster.mass = (cluster.radius ** 3) / 10.0
            return

        def score_center(cx: float, cy: float) -> tuple[float, float]:
            dists = [math.hypot(p.x - cx, p.y - cy) for p in contacts]
            mean_d = sum(dists) / k
            r = max(20.0, min(40.0, mean_d))
            loss = sum((d - r) ** 2 for d in dists) / k
            if mean_d < 20.0 or mean_d > 40.0:
                loss += 4.0 * (mean_d - r) ** 2
            normal_term = 0.0
            for p, q, (nx, ny), d in zip(contacts, pre_points, normals, dists):
                dq = math.hypot(q.x - cx, q.y - cy)
                if dq <= d + 0.5:
                    loss += 60.0 * (d + 1.0 - dq) ** 2 / k
                cos_n = ((cx - p.x) * nx + (cy - p.y) * ny) / (d + 1e-6)
                if cos_n < 0.0:
                    normal_term += 40.0 * (0.2 - cos_n) ** 2
                elif k == 2:
                    normal_term -= 0.8 * cos_n
            loss += normal_term / k
            clear_r = self.max_clear_radius(cx, cy)
            if k <= 2 and clear_r < r - 1.0:
                loss += 80.0 * (r - 1.0 - clear_r) ** 2
            elif k >= 3 and clear_r < r - 3.0:
                loss += 40.0 * (r - 3.0 - clear_r) ** 2
            return loss, r

        seeds: list[tuple[float, float]] = [(cluster.center_x, cluster.center_y)]
        for p, (nx, ny) in zip(contacts[-8:], normals[-8:]):
            for r in (22.0, 27.0, 32.0, 37.0):
                seeds.append((p.x + r * nx, p.y + r * ny))
        recent_pts = contacts[-8:]
        for i, p1 in enumerate(recent_pts):
            for j in range(i + 1, len(recent_pts)):
                p2 = recent_pts[j]
                chord_x, chord_y = p2.x - p1.x, p2.y - p1.y
                chord = math.hypot(chord_x, chord_y)
                if chord < 3.0 or chord > 78.0:
                    continue
                mx, my = 0.5 * (p1.x + p2.x), 0.5 * (p1.y + p2.y)
                px, py = -chord_y / chord, chord_x / chord
                for r in (24.0, 30.0, 36.0):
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

        best_cx, best_cy = cluster.center_x, cluster.center_y
        best_loss, best_r = score_center(best_cx, best_cy)
        for sx, sy in seeds:
            loss, r = score_center(sx, sy)
            if loss < best_loss:
                best_loss, best_r = loss, r
                best_cx, best_cy = sx, sy

        for step in (3.0, 1.0, 0.25):
            improved = True
            while improved:
                improved = False
                base_x, base_y = best_cx, best_cy
                for dx in (-step, 0.0, step):
                    for dy in (-step, 0.0, step):
                        if dx == 0.0 and dy == 0.0:
                            continue
                        loss, r = score_center(base_x + dx, base_y + dy)
                        if loss + 1e-4 < best_loss:
                            best_loss, best_r = loss, r
                            best_cx, best_cy = base_x + dx, base_y + dy
                            improved = True

        if k <= 2:
            clear_r = self.max_clear_radius(best_cx, best_cy)
            final_r = max(20.0, min(40.0, min(best_r, max(20.0, clear_r))))
        else:
            final_r = max(20.0, min(40.0, best_r))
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
                    self._refit_cluster(trial)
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

    def observe_path(self, path: tuple[Point, ...], player_positions: tuple[Point, ...] = ()) -> int:
        """Estimate frame-level acceleration using full-step central differences and fit planet impact circles."""
        before = self.samples
        path_id = self.paths_seen
        self.paths_seen += 1

        # 1. Record non-terminal points in free_space (missile survived every point in path[:-1])
        if len(path) >= 2:
            for pt in path[:-1]:
                self._record_free_point(pt.x, pt.y)

        # 2. Record full-step acceleration samples (exclude path[-1], which is a fractional collision substep)
        touched_cells: set[tuple[int, int]] = set()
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
        if 3 <= len(path) < 1999:
            end = path[-1]
            if 0.0 <= end.x <= 1885.0 and 0.0 <= end.y <= 1060.0:
                if all(math.hypot(end.x - p.x, end.y - p.y) > 8.0 for p in player_positions):
                    pre = path[-2]
                    if math.hypot(end.x - pre.x, end.y - pre.y) < 0.5 and len(path) >= 3:
                        pre = path[-3]
                    dx, dy = end.x - pre.x, end.y - pre.y
                    dmag = math.hypot(dx, dy)
                    vux, vuy = (dx / dmag, dy / dmag) if dmag > 1e-6 else (1.0, 0.0)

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
                            for s_int in range(18, 95):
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
                                self._refit_cluster(trial)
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
                            self.impact_clusters.pop(0)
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
                if m0 < 0.45 or m0 < res_accs[idx - 1][4] or m0 < res_accs[idx + 1][4]:
                    continue
                x1, y1, ax1, ay1, m1 = res_accs[idx - 2]
                x2, y2, ax2, ay2, m2 = res_accs[idx + 2]
                if m1 < 0.22 or m2 < 0.22:
                    continue
                u1x, u1y = ax1 / m1, ay1 / m1
                u2x, u2y = ax2 / m2, ay2 / m2
                denom = u1x * u2y - u1y * u2x
                if abs(denom) < 0.24:
                    continue
                ox_d, oy_d = x2 - x1, y2 - y1
                s1 = (ox_d * u2y - oy_d * u2x) / denom
                s2 = (ox_d * u1y - oy_d * u1x) / denom
                if not (22.0 <= s1 <= 110.0 and 22.0 <= s2 <= 110.0):
                    continue
                cx = x1 + s1 * u1x
                cy = y1 + s1 * u1y
                if not (20.0 <= cx <= 1865.0 and 20.0 <= cy <= 1040.0):
                    continue
                pdx, pdy = cx - x0, cy - y0
                d_peak = math.hypot(pdx, pdy)
                if not (22.0 <= d_peak <= 92.0):
                    continue
                if (pdx * ax0 + pdy * ay0) / (d_peak * m0) < 0.95:
                    continue
                est_m = m0 * d_peak * d_peak
                if not (750.0 <= est_m <= 6800.0):
                    continue
                est_r = max(20.0, min(40.0, (10.0 * est_m) ** (1.0 / 3.0)))
                clear_r = self.max_clear_radius(cx, cy)
                if clear_r < 20.0 or est_r > d_peak - 1.5:
                    continue
                est_r = min(est_r, max(20.0, clear_r - 1.0))
                if any(math.hypot(cx - p.x, cy - p.y) <= PLANET_PLAYER_CLEARANCE for p in player_positions):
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
                    self.impact_clusters.append(
                        ImpactCluster(
                            center_x=cx,
                            center_y=cy,
                            radius=est_r,
                            mass=(est_r ** 3) / 10.0,
                            hits=1,
                        )
                    )
                    self._invalidate_cache_around(cx, cy)
                    cluster_changed = True

        if cluster_changed or self.paths_seen <= 16 or self.paths_seen % 4 == 0:
            self._cached_planets = None
            self.planet_version += 1
        if touched_cells and (self.acceleration_cache or self.residual_cache or self._residual_cells):
            for cx, cy in touched_cells:
                self._residual_cells.pop((cx, cy), None)
                min_kx = (cx - 2) * 5
                max_kx = (cx + 3) * 5
                min_ky = (cy - 2) * 5
                max_ky = (cy + 3) * 5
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
        self.planet_version += 1

    def obstacles(self, player_positions: tuple[Point, ...] = ()) -> tuple[tuple[float, float, float], ...]:
        """Return inferred planet obstacles as (x, y, radius) spheres with safety margin to avoid."""
        regions = self.planet_regions(player_positions)
        result: list[tuple[float, float, float]] = []
        for region in regions:
            margin = 6.0 if region.hits <= 1 else (4.5 if region.hits == 2 else 3.5)
            r_obs = region.radius + margin
            min_p_dist = min((math.hypot(region.x - p.x, region.y - p.y) for p in player_positions), default=math.inf)
            if min_p_dist <= region.radius - 2.0:
                continue
            if min_p_dist < r_obs + 2.0:
                r_obs = max(region.radius, min_p_dist - 2.0)
            result.append((region.x, region.y, r_obs))
        return tuple(result)

    def planet_regions(self, player_positions: tuple[Point, ...] = ()) -> tuple[PlanetRegion, ...]:
        """Correlate physical collision clusters, free-space flight paths, and residual gravity rays into planets."""
        if self._cached_planets is not None:
            if not player_positions:
                return self._cached_planets
            return tuple(
                r for r in self._cached_planets
                if all(math.hypot(r.x - p.x, r.y - p.y) > PLANET_PLAYER_CLEARANCE for p in player_positions)
            )

        final_regions: list[PlanetRegion] = []

        # 1. Primary planets from physical impact clusters
        for cluster in self.impact_clusters:
            if any(
                math.hypot(cluster.center_x - player.x, cluster.center_y - player.y) <= PLANET_PLAYER_CLEARANCE
                for player in player_positions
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
            est_r = cluster.radius
            if cell_masses and len(cluster.contacts) < 3:
                cell_masses.sort()
                med_m = max(800.0, min(6400.0, cell_masses[len(cell_masses) // 2]))
                cell_r = (10.0 * med_m) ** (1.0 / 3.0)
                w_contact = min(0.85, 0.45 + 0.20 * len(cluster.contacts))
                est_r = w_contact * cluster.radius + (1.0 - w_contact) * cell_r
                clear_r = self.max_clear_radius(cluster.center_x, cluster.center_y)
                est_r = max(20.0, min(40.0, min(est_r, max(20.0, clear_r))))
            elif len(cluster.contacts) < 3:
                clear_r = self.max_clear_radius(cluster.center_x, cluster.center_y)
                est_r = max(20.0, min(40.0, min(est_r, max(20.0, clear_r))))
            else:
                est_r = max(20.0, min(40.0, est_r))
            est_m = (est_r ** 3) / 10.0
            if len(cluster.contacts) >= 3:
                cluster.radius = est_r
                cluster.mass = est_m
            near_spawn = any(
                math.hypot(cluster.center_x - p.x, cluster.center_y - p.y) <= PLANET_PLAYER_CLEARANCE + 20.0
                for p in player_positions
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
            return result

        # 2. Secondary non-collided planets from RESIDUAL curvature rays (after subtracting known impact planets)
        sources: list[tuple[Point, float, float, float, set[int]]] = []
        for sample in self.cells.values():
            if len(sample.path_ids) < 2 or sample.cached_consistency < 0.70:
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

        votes: dict[tuple[int, int], tuple[set[int], int, float, float]] = {}
        for source_index, (point, dx, dy, _, path_ids) in enumerate(sources):
            for other, ox, oy, _, other_paths in sources[source_index + 1 :]:
                if len(path_ids | other_paths) < 3:
                    continue
                denominator = dx * oy - dy * ox
                if abs(denominator) < 0.25:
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
                    math.hypot(x - existing.x, y - existing.y) < existing.radius + 55.0
                    for existing in final_regions
                ):
                    continue
                if any(
                    math.hypot(x - player.x, y - player.y) <= PLANET_PLAYER_CLEARANCE
                    for player in player_positions
                ):
                    continue
                region = (math.floor(x / VOTE_BIN_SIZE), math.floor(y / VOTE_BIN_SIZE))
                supporting_paths, intersections, x_total, y_total = votes.setdefault(region, (set(), 0, 0.0, 0.0))
                supporting_paths.update(path_ids | other_paths)
                votes[region] = supporting_paths, intersections + 1, x_total + x, y_total + y

        candidates: list[PlanetRegion] = []
        for paths, intersections, x_total, y_total in votes.values():
            if len(paths) < 3 or intersections < 3:
                continue
            xc = x_total / intersections
            yc = y_total / intersections
            clear_r = self.max_clear_radius(xc, yc)
            if clear_r < 22.0:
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
                    if cos_align >= 0.65:
                        m = mag * (d * d)
                        if 700.0 <= m <= 6800.0:
                            inward_masses.append(m)
                    elif cos_align < -0.10:
                        outward_count += 1

            if len(inward_masses) < 3 or len(inward_masses) <= outward_count * 2:
                continue

            inward_masses.sort()
            est_m = max(800.0, min(6400.0, inward_masses[len(inward_masses) // 2]))
            est_r = max(20.0, min(40.0, (10.0 * est_m) ** (1.0 / 3.0)))
            est_r = min(est_r, max(20.0, clear_r - 2.0))
            est_m = (est_r ** 3) / 10.0
            near_spawn = any(
                math.hypot(xc - player.x, yc - player.y) <= PLANET_PLAYER_CLEARANCE + 20.0
                for player in player_positions
            )
            candidates.append(PlanetRegion(xc, yc, len(paths), intersections, near_spawn, est_m, est_r))

        if len(final_regions) > 24:
            final_regions.sort(key=lambda r: (r.hits >= 2, r.hits, r.supporting_paths), reverse=True)
            del final_regions[24:]

        candidates.sort(key=lambda region: (region.supporting_paths, region.ray_intersections), reverse=True)
        for cand in candidates:
            # In NewtonWars, distance between 2 planets is >= (r1 + r2) (they do not overlap)
            if all(
                math.hypot(cand.x - existing.x, cand.y - existing.y) >= (cand.radius + existing.radius)
                for existing in final_regions
            ):
                final_regions.append(cand)
                if len(final_regions) >= 24:
                    break

        result = tuple(final_regions)
        self._cached_planets = result
        return result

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
        """Return exact analytical acceleration from known planets plus smoothed residual from unexplained field."""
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
