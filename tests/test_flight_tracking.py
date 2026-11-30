from flight_tracking import Flight, FlightTracker, ShotSignal, TargetLock
from gravity import GravityField, Point
from strategy import simulate_live_shot


def test_out_of_order_completion_releases_only_its_own_lock() -> None:
    tracker = FlightTracker()
    first = Flight(ShotSignal(1, 0, 10, 41, 2), Point(0, 0), 1)
    second = Flight(ShotSignal(1, 0, 10, 42, 2), Point(0, 0), 2)
    tracker.launch(first)
    tracker.launch(second)
    tracker.lock(first, TargetLock(2, 8))
    tracker.lock(second, TargetLock(3, 8))

    assert tracker.finish(ShotSignal(1, 0, 10, 42, 1)) is None
    assert tracker.finish(second.signal) == second
    assert tracker.locks(4) == (TargetLock(2, 8),)


def test_remaining_flight_ignores_already_passed_positions() -> None:
    hit, _, _ = simulate_live_shot(
        0, 0, 0, 10, (), (Point(50, 0), Point(100, 0)), after_frames=7,
    )

    assert hit == 1


def test_recent_player_position_is_retained_only_briefly() -> None:
    tracker = FlightTracker()
    previous, current = Point(50, 0), Point(100, 0)
    tracker.player_moved(2, previous, 4)

    assert tracker.contact_positions((current,), 4.4) == (current, previous)
    assert tracker.contact_positions((current,), 4.6) == (current,)


def test_ambiguous_endpoint_still_teaches_gravity_without_planting_a_planet() -> None:
    field = GravityField()
    path = (Point(400, 400), Point(410, 400), Point(420, 400), Point(423, 400))

    samples = field.observe_path(path, angle=0, speed=10, possible_player_hit=True)

    assert samples > 0
    assert not field.impact_clusters


def test_legacy_identical_shots_finish_in_launch_order() -> None:
    tracker = FlightTracker()
    signal = ShotSignal(1, 0, 10, None, None)
    flights = (Flight(signal, Point(0, 0), 1), Flight(signal, Point(0, 0), 2))
    for flight in flights:
        tracker.launch(flight)

    assert (tracker.finish(signal), tracker.finish(signal)) == flights
