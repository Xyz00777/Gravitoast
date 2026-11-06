"""NewtonWars aiming strategies for known and hidden planet layouts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from gravity import GravityField, Point

SHOT_SPEEDS: Final = (5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0)
ENERGY_RESERVE: Final = 1.0
PLAYER_RADIUS: Final = 4.0
PLAYER_RADIUS_SQ: Final = 16.0
LEARNED_MIN_PATHS: Final = 12
LEARNED_MIN_CONFIDENCE: Final = 0.65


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


def _candidate_angles(context: AimContext) -> tuple[float, ...]:
    _, direct = _direct_target(context)
    angles = {(direct + offset) % 360.0 for offset in range(-180, 180, 6)}
    for target in context.enemies:
        bearing = math.degrees(math.atan2(context.origin.y - target.y, target.x - context.origin.x))
        angles.update(
            (bearing + offset) % 360.0
            for offset in (-18, -15, -12, -9, -6, -4, -2, 0, 2, 4, 6, 9, 12, 15, 18)
        )
    return tuple(sorted(angles))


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
    ordered = sorted(context.enemies, key=lambda enemy: math.hypot(enemy.x - context.origin.x, enemy.y - context.origin.y))
    enemy_index = context.shot_number % len(ordered)
    rotated_enemies = ordered[enemy_index:] + ordered[:enemy_index]
    target = rotated_enemies[0]
    bearing = math.degrees(math.atan2(context.origin.y - target.y, target.x - context.origin.x))
    offsets = (0.0, -12.0, 12.0, -24.0, 24.0, -38.0, 38.0, -55.0, 55.0, -75.0, 75.0, -100.0, 100.0, -130.0, 130.0)
    offset_index = context.shot_number % 7
    rotated_offsets = offsets[offset_index:7] + offsets[:offset_index] + offsets[7:]
    origin_x, origin_y = context.origin.x, context.origin.y

    candidate_speeds = [s for s in (10.0, 15.0, 20.0, 5.0) if s in speeds] or [speeds[-1]]
    sim_obstacles = tuple((ox, oy, oradius, oradius * oradius) for ox, oy, oradius in obstacles)
    enemy_coords = tuple((e.x, e.y) for e in context.enemies)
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
                    frac = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u)
                    d_sq = (origin_x + frac * ray_dx - ox) ** 2 + (origin_y + frac * ray_dy - oy) ** 2
                    if d_sq <= r_sq:
                        clear = False
                    min_obstacle_clearance = min(min_obstacle_clearance, math.sqrt(d_sq) - cap_r)
                if clear and gravity is not None and (gravity.paths_seen > 0 or sim_obstacles):
                    miss, _, _, _ = _trajectory_score(traj, cand_angle, gravity, sim_obstacles, enemy_coords, max_steps=180)
                    if math.isinf(miss):
                        clear = False
                        min_obstacle_clearance = min(min_obstacle_clearance, -10.0)
                if clear:
                    return ShotPlan(cand_angle, speed, False, enemy)
                if best_candidate is None or min_obstacle_clearance > best_candidate[0]:
                    best_candidate = (min_obstacle_clearance, ShotPlan(cand_angle, speed, False, enemy))

    if best_candidate is not None:
        return best_candidate[1]
    return ShotPlan((bearing + rotated_offsets[0]) % 360.0, candidate_speeds[0], False, target)


def _planning_frames(trajectory: ShotTrajectory) -> int:
    origin = trajectory.context.origin
    distance = max(math.hypot(target.x - origin.x, target.y - origin.y) for target in trajectory.context.enemies)
    return min(360, max(100, math.ceil(2.2 * distance / trajectory.speed + 40)))


def _trajectory_score(
    trajectory: ShotTrajectory,
    angle: float,
    gravity: GravityField,
    obstacle_data: tuple[tuple[float, float, float, float], ...] = (),
    enemy_coords: tuple[tuple[float, float], ...] = (),
    max_steps: int | None = None,
    exact: bool = False,
) -> tuple[float, float, int, int]:
    """Score target proximity, observation confidence, and obstacle avoidance along an estimated trajectory."""
    context = trajectory.context
    origin_x, origin_y = context.origin.x, context.origin.y
    dt = trajectory.timestep
    speed = trajectory.speed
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
    res_cache = gravity.residual_cache
    res_at = gravity.residual_at_xy
    acc_cache = gravity.acceleration_cache
    estimate = gravity._estimate_at_xy
    base_conf = min(0.55, 0.024 * len(planets))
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

    if max_steps is None:
        max_steps = round(_planning_frames(trajectory) / dt)

    max_enemy_steps = tuple(
        round((1.55 * math.hypot(ex - origin_x, ey - origin_y) / speed + 20.0) / dt)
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

        # Fast obstacle collision check + soft near-graze penalty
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
                # If the missile already passed closely by an enemy at an earlier step,
                # this planet is a backstop behind the enemy rather than a blocker in front.
                if best_sq <= 484.0 and best_step <= step:
                    return _sqrt(best_sq), best_conf, best_step, target_index
                return math.inf, 0.0, step + 1, target_index
            if d_obs_sq <= (oradius + 3.0) ** 2:
                c *= 0.70

        # Fast enemy proximity check (bounded by reasonable direct/curved flight time per enemy)
        for idx, (ex, ey) in enumerate(enemy_coords):
            if step > max_enemy_steps[idx]:
                continue
            diff_x = nx - ex
            abs_diff_x = -diff_x if diff_x < 0.0 else diff_x
            if abs_diff_x > 60.0 + abs_dx:
                d_sq = diff_x * diff_x + (ny - ey) ** 2
                if d_sq < best_sq:
                    best_sq, target_index = d_sq, idx
                    best_step = step + 1
                    best_conf = confidence_total / best_step
                continue
            diff_y = ny - ey
            abs_diff_y = -diff_y if diff_y < 0.0 else diff_y
            if abs_diff_y > 60.0 + abs_dy:
                d_sq = diff_x * diff_x + diff_y * diff_y
                if d_sq < best_sq:
                    best_sq, target_index = d_sq, idx
                    best_step = step + 1
                    best_conf = confidence_total / best_step
                continue
            if seg_len_sq == 0.0:
                d_sq = diff_x * diff_x + diff_y * diff_y
            else:
                u = ((ex - x) * dx + (ey - y) * dy) / seg_len_sq
                frac = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u)
                d_sq = (x + frac * dx - ex) ** 2 + (y + frac * dy - ey) ** 2
            if d_sq < best_sq:
                best_sq, target_index = d_sq, idx
                best_step = step + 1
                best_conf = confidence_total / best_step

        # Stop once inside the player radius AND past the point of closest approach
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
) -> tuple[float, float, float, float]:
    """Exact continuous-gravity trajectory evaluation returning (signed_miss, abs_miss, confidence, flight_time)."""
    rad = math.radians(angle)
    vx = speed * math.cos(rad)
    vy = -speed * math.sin(rad)
    best_sq = math.inf
    best_signed = math.inf
    best_step = 1
    best_conf = 0.0
    confidence_total = 0.0
    left_source = False
    x, y = origin_x, origin_y
    _sqrt = math.sqrt
    _floor = math.floor

    planets = gravity.planet_tuple()
    res_cache = gravity.residual_cache
    res_at = gravity.residual_at_xy
    base_conf = min(0.55, 0.024 * len(planets))
    conf_scale = 1.0 - base_conf

    k0_x = int(x * 0.05) if x >= 0.0 else _floor(x * 0.05)
    k0_y = int(y * 0.05) if y >= 0.0 else _floor(y * 0.05)
    res0 = res_cache.get((k0_x, k0_y))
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
                if best_sq <= 484.0 and best_step <= step:
                    return best_signed, _sqrt(best_sq), best_conf, best_step * dt
                return math.inf, math.inf, 0.0, (step + 1) * dt
            if d_obs_sq <= (oradius + 3.0) ** 2:
                c *= 0.70

        diff_x = nx - ex
        diff_y = ny - ey
        if seg_len_sq == 0.0:
            px, py = diff_x, diff_y
            d_sq = px * px + py * py
        else:
            u = ((ex - x) * dx + (ey - y) * dy) / seg_len_sq
            frac = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u)
            px = x + frac * dx - ex
            py = y + frac * dy - ey
            d_sq = px * px + py * py
        if d_sq < best_sq:
            best_sq = d_sq
            best_step = step + 1
            best_conf = confidence_total / best_step
            d_val = _sqrt(d_sq)
            best_signed = d_val if (dx * py - dy * px) >= 0.0 else -d_val
        elif step > 12 and d_sq > best_sq + 900.0 and (diff_x * dx + diff_y * dy) > 0.0:
            # Passed target neighborhood and moving away
            return best_signed, _sqrt(best_sq), best_conf, best_step * dt

        if best_sq <= PLAYER_RADIUS_SQ and best_step <= step:
            return best_signed, _sqrt(best_sq), best_conf, best_step * dt

        k_nx = int(nx * 0.05) if nx >= 0.0 else _floor(nx * 0.05)
        k_ny = int(ny * 0.05) if ny >= 0.0 else _floor(ny * 0.05)
        key_n = (k_nx, k_ny)
        res_n = res_cache.get(key_n)
        if res_n is None:
            res_n = res_at(nx, ny)
        nax, nay, cov = res_n
        c = base_conf + conf_scale * cov
        for cx, cy, r_sq, m in planets:
            pdx = cx - nx
            pdy = cy - ny
            d_sq_p = pdx * pdx + pdy * pdy
            if d_sq_p < r_sq:
                d_sq_p = r_sq
            f = m / (d_sq_p * _sqrt(d_sq_p))
            nax += pdx * f
            nay += pdy * f

        vx += (ax + nax) * dt_half
        vy += (ay + nay) * dt_half
        ax, ay = nax, nay
        x, y = nx, ny
        src_dist_sq = (x - origin_x) ** 2 + (y - origin_y) ** 2
        if left_source and src_dist_sq <= PLAYER_RADIUS_SQ:
            return math.inf, math.inf, 0.0, (step + 1) * dt
        left_source |= src_dist_sq > 25.0
        if x < -500.0 or x > 2385.0 or y < -500.0 or y > 1560.0:
            break

    return best_signed, _sqrt(best_sq), best_conf if best_sq < math.inf else 0.0, best_step * dt


def choose_hidden_shot(
    context: AimContext,
    gravity: GravityField,
    energy: float,
    obstacles: tuple[tuple[float, float, float], ...] = (),
    engaged_target: Point | None = None,
    exhausted_targets: set[tuple[Point, float]] | frozenset[tuple[Point, float]] = frozenset(),
    crashed_angles: tuple[tuple[float, float], ...] = (),
) -> ShotPlan | None:
    """Choose a physics-simulated, obstacle-avoiding angle and speed, or wait for energy."""
    speeds = _available_speeds(energy)
    if not speeds:
        return None
    if gravity.paths_seen == 0 and not obstacles:
        return _exploration_shot(context, speeds, obstacles, exhausted_targets, gravity)

    obstacle_data = tuple((ox, oy, oradius, oradius * oradius) for ox, oy, oradius in obstacles)
    enemy_coords = tuple((e.x, e.y) for e in context.enemies)
    origin_x, origin_y = context.origin.x, context.origin.y
    distances = [math.hypot(e.x - origin_x, e.y - origin_y) for e in context.enemies]
    min_distance = min(distances) if distances else 0.0
    max_distance = max(distances) if distances else 0.0

    if max_distance < 550.0:
        preferred = [s for s in (10.0, 15.0, 20.0, 5.0) if s in speeds]
    elif min_distance < 450.0:
        preferred = [s for s in (10.0, 15.0, 20.0, 30.0) if s in speeds]
    else:
        preferred = [s for s in (15.0, 20.0, 30.0, 10.0) if s in speeds]
    eval_speeds = tuple(preferred[:3]) if preferred else speeds[:1]

    candidates = _candidate_angles(context)
    choices: list[tuple[bool, float, float, float, int, float, int]] = []
    for speed in eval_speeds:
        blocked_for_speed = tuple(ang for spd, ang in crashed_angles if abs(spd - speed) < 0.1)
        trajectory = ShotTrajectory(context, speed, timestep=1.5)
        max_steps = min(190, max(50, math.ceil((1.45 * max_distance / speed + 20.0) / 1.5)))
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
            engagement_bonus = 8.0 if is_engaged else 0.0
            flight_time = steps * 1.5
            cost = miss + 16.0 * (1.0 - confidence) + speed * 0.10 + flight_time * 0.08 - engagement_bonus
            choices.append((miss > PLAYER_RADIUS, cost, speed, angle, target_index, confidence, steps))

    if not choices:
        if max(speeds) < 10.0 and obstacles:
            return None
        return _exploration_shot(context, speeds, obstacles, exhausted_targets, gravity)

    ranked = sorted(choices)
    finalists: list[tuple[bool, float, float, float, int, float, int]] = []
    for choice in ranked:
        if all(choice[4] != other[4] for other in finalists):
            finalists.append(choice)
        if len(finalists) == 3:
            break
    for choice in ranked:
        if len(finalists) >= 3:
            break
        if all(choice[2] != other[2] or abs((choice[3] - other[3] + 180) % 360 - 180) >= 4.0 for other in finalists):
            finalists.append(choice)

    # Stage 2: Refine each finalist corridor with exact continuous planet gravity (dt=1.0)
    # bounded by the coarse arrival frame + margin.
    stage2_winners: list[tuple[float, float, float, float, int, list[tuple[float, float]]]] = []
    for _, _, speed, base_angle, index, _, coarse_steps in finalists:
        blocked_for_speed = tuple(ang for spd, ang in crashed_angles if abs(spd - speed) < 0.1)
        target_pt = context.enemies[index]
        dist_to_target = math.hypot(target_pt.x - origin_x, target_pt.y - origin_y)
        est_frames = max(int(coarse_steps * 1.5) + 16, int(1.25 * dist_to_target / speed) + 14)
        refine_steps = min(240, max(45, est_frames))

        samples_s2: list[tuple[float, float]] = []
        best_med: tuple[float, float, float, float] | None = None
        for offset in (0.0, -0.5, 0.5, -1.1, 1.1, -1.8, 1.8, -2.6, 2.6):
            cand_unwrapped = base_angle + offset
            candidate = cand_unwrapped % 360.0
            if any(abs((candidate - bang + 180.0) % 360.0 - 180.0) <= 1.2 for bang in blocked_for_speed):
                continue
            s_miss, a_miss, certainty, flight = _single_target_eval(
                origin_x, origin_y, target_pt.x, target_pt.y, speed, candidate, 1.0, refine_steps, gravity, obstacle_data
            )
            if math.isinf(a_miss):
                continue
            samples_s2.append((cand_unwrapped, s_miss))
            if best_med is None or a_miss < best_med[0]:
                best_med = (a_miss, certainty, flight, cand_unwrapped)

        if best_med is not None:
            stage2_winners.append((best_med[0], best_med[1], best_med[2], speed, index, samples_s2))

    if not stage2_winners:
        best_choice = ranked[0]
        return ShotPlan(best_choice[3] % 360.0, best_choice[2], True, context.enemies[best_choice[4]])

    # Sort Stage-2 finalists by corridor quality so we only spend high-res dt=0.5 secant steps on the best
    def _corridor_rank(item: tuple[float, float, float, float, int, list[tuple[float, float]]]) -> tuple[bool, float]:
        a_miss, cert, flight, spd, idx, _ = item
        t_pt = context.enemies[idx]
        eng = 12.0 if (engaged_target is not None and math.hypot(t_pt.x - engaged_target.x, t_pt.y - engaged_target.y) <= PLAYER_RADIUS) else 0.0
        return (a_miss > PLAYER_RADIUS + 4.0, a_miss + 16.0 * (1.0 - cert) + spd * 0.10 + flight * 0.08 - eng)

    stage2_winners.sort(key=_corridor_rank)

    # Stage 3: High-precision dt=0.5 refinement + secant root-finding on top Stage-2 finalist(s)
    best_overall: tuple[bool, float, float, float, int] | None = None
    for a_miss, best_cert, best_flight, speed, index, samples_s2 in stage2_winners[:2]:
        if best_overall is not None and not best_overall[0]:
            # First finalist already achieved a confirmed direct hit (miss <= PLAYER_RADIUS)
            break
        blocked_for_speed = tuple(ang for spd, ang in crashed_angles if abs(spd - speed) < 0.1)
        target_pt = context.enemies[index]
        is_engaged = (
            engaged_target is not None
            and math.hypot(target_pt.x - engaged_target.x, target_pt.y - engaged_target.y) <= PLAYER_RADIUS
        )
        engagement_bonus = 12.0 if is_engaged else 0.0
        fine_steps = min(440, max(80, int((best_flight + 12.0) * 2.0)))

        # Evaluate best Stage-2 angle and tight bracket at dt=0.5
        samples_s2.sort(key=lambda pair: abs(pair[1]))
        center_ang = samples_s2[0][0]
        fine_samples: list[tuple[float, float, float, float]] = []
        for fine_off in (0.0, -0.22, 0.22):
            cand_unwrapped = center_ang + fine_off
            candidate = cand_unwrapped % 360.0
            if any(abs((candidate - bang + 180.0) % 360.0 - 180.0) <= 1.0 for bang in blocked_for_speed):
                continue
            s_m, a_m, cert, flight = _single_target_eval(
                origin_x, origin_y, target_pt.x, target_pt.y, speed, candidate, 0.5, fine_steps, gravity, obstacle_data
            )
            if not math.isinf(a_m):
                fine_samples.append((cand_unwrapped, s_m, cert, flight))

        # Up to 3 secant / falsi root-finding steps on signed_miss at dt=0.5
        for _ in range(3):
            if not fine_samples:
                break
            fine_samples.sort(key=lambda item: abs(item[1]))
            if abs(fine_samples[0][1]) <= 0.15:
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
            step_ang = -p1[1] * da / dm
            step_ang = max(-0.6, min(0.6, step_ang))
            next_ang = p1[0] + step_ang
            if any(abs(next_ang - it[0]) < 0.003 for it in fine_samples):
                break
            candidate = next_ang % 360.0
            if any(abs((candidate - bang + 180.0) % 360.0 - 180.0) <= 1.0 for bang in blocked_for_speed):
                break
            s_m, a_m, cert, flight = _single_target_eval(
                origin_x, origin_y, target_pt.x, target_pt.y, speed, candidate, 0.5, fine_steps, gravity, obstacle_data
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

        cost = (
            max(0.0, best_miss - PLAYER_RADIUS)
            + 0.35 * min(best_miss, PLAYER_RADIUS)
            + 16.0 * (1.0 - best_cert)
            + speed * 0.10
            + best_flight * 0.08
            - engagement_bonus
        )
        cand_tuple = (best_miss > PLAYER_RADIUS, cost, speed, best_ang, index)
        if best_overall is None or cand_tuple < best_overall:
            best_overall = cand_tuple

    if best_overall is None:
        best_choice = ranked[0]
        return ShotPlan(best_choice[3] % 360.0, best_choice[2], True, context.enemies[best_choice[4]])
    _, _, speed, angle, index = best_overall
    return ShotPlan(angle % 360.0, speed, True, context.enemies[index])


def _planet_acceleration(point: Point, planets: tuple[Planet, ...]) -> tuple[float, float]:
    ax = ay = 0.0
    for planet in planets:
        dx, dy = planet.x - point.x, planet.y - point.y
        distance_sq = dx * dx + dy * dy
        distance = math.sqrt(distance_sq)
        acceleration = planet.mass / (distance_sq * distance)
        ax += dx * acceleration
        ay += dy * acceleration
    return ax, ay


def _known_trajectory_score(trajectory: ShotTrajectory, angle: float, planets: tuple[Planet, ...]) -> tuple[float, float, int]:
    context = trajectory.context
    x, y = context.origin.x, context.origin.y
    vx = trajectory.speed * math.cos(math.radians(angle))
    vy = -trajectory.speed * math.sin(math.radians(angle))
    best = math.inf
    target_index = 0
    dt = trajectory.timestep
    ax, ay = _planet_acceleration(Point(x, y), planets)
    left_source = False
    for step in range(round(_planning_frames(trajectory) / dt)):
        nx, ny = x + vx * dt + 0.5 * ax * dt * dt, y + vy * dt + 0.5 * ay * dt * dt
        if dt == 1.0:
            miss, index = _closest_approach(context.enemies, Point(x, y), Point(nx, ny))
        else:
            miss, index = min((math.hypot(target.x - nx, target.y - ny), index) for index, target in enumerate(context.enemies))
        if miss < best:
            best, target_index = miss, index
        if dt == 1.0 and best <= PLAYER_RADIUS:
            return best, (step + 1) * dt, target_index
        if any(math.hypot(planet.x - nx, planet.y - ny) <= planet.radius for planet in planets):
            return math.inf, (step + 1) * dt, target_index
        nax, nay = _planet_acceleration(Point(nx, ny), planets)
        vx += 0.5 * (ax + nax) * dt
        vy += 0.5 * (ay + nay) * dt
        ax, ay = nax, nay
        x, y = nx, ny
        source_distance = math.hypot(x - context.origin.x, y - context.origin.y)
        if left_source and source_distance <= PLAYER_RADIUS:
            return math.inf, (step + 1) * dt, target_index
        left_source |= source_distance > PLAYER_RADIUS + 1.0
        if best <= PLAYER_RADIUS or x < -500 or x > 2385 or y < -500 or y > 1560:
            return best, (step + 1) * dt, target_index
    return best, (step + 1) * dt, target_index


def choose_informed_shot(context: AimContext, planets: tuple[Planet, ...], energy: float) -> ShotPlan | None:
    speeds = _available_speeds(energy)
    if not speeds:
        return None
    candidates = _candidate_angles(context)
    choices = tuple(
        (miss > PLAYER_RADIUS, max(0.0, miss - PLAYER_RADIUS) + speed * 0.1 + steps * 0.005, speed, angle, index)
        for speed in speeds
        for angle in candidates
        for miss, steps, index in (_known_trajectory_score(ShotTrajectory(context, speed), angle, planets),)
    )
    ranked = sorted(choices)
    finalists: list[tuple[bool, float, float, float, int]] = []
    for choice in ranked:
        if all(choice[4] != other[4] for other in finalists):
            finalists.append(choice)
        if len(finalists) == 3:
            break
    for choice in ranked:
        if len(finalists) >= 3:
            break
        if all(choice[2] != other[2] or abs((choice[3] - other[3] + 180) % 360 - 180) >= 5 for other in finalists):
            finalists.append(choice)
    refined: list[tuple[float, float, float, int]] = []
    for offset in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5):
        for _, _, speed, angle, index in finalists:
            target_context = AimContext(context.origin, (context.enemies[index],), context.shot_number)
            candidate = angle + offset
            miss, duration, _ = _known_trajectory_score(ShotTrajectory(target_context, speed, 0.04), candidate, planets)
            if miss <= PLAYER_RADIUS:
                return ShotPlan(candidate % 360.0, speed, False, context.enemies[index])
            refined.append((miss + speed * 0.1 + duration * 0.005, speed, candidate, index))
    _, speed, angle, index = min(refined)
    return ShotPlan(angle % 360.0, speed, False, context.enemies[index])
