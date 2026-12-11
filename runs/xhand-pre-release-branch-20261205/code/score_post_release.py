"""Score continuous post-release seating in the target rack frame."""

from dataclasses import dataclass
import math


LATERAL_TOLERANCE_M = 0.002
AXIAL_TOLERANCE_M = 0.001
TILT_TOLERANCE_DEG = 2.0
DRIFT_TOLERANCE_M = 0.001
DEFAULT_WINDOW_S = 1.0


class OfficialLatch:
    """Keep the native hit mask while returning a false termination mask."""

    def __init__(self, term, initial_mask):
        self.official = term.func
        self.hit = initial_mask
        term.func = self.evaluate

    def evaluate(self, env, **params):
        mask = self.official(env, **params)
        self.hit = self.hit | mask
        return mask & False


@dataclass(frozen=True)
class SeatReference:
    tube_id: str
    hole_id: tuple[int, int]
    xy_m: tuple[float, float]
    z_m: float
    entry_z_m: float
    tip_root_z_m: float
    hole_centers: dict[tuple[int, int], tuple[float, float]]


@dataclass(frozen=True)
class Frame:
    tick: int
    opened: bool
    grasp_evidence: bool
    hand_tube_pairs: int | None
    tube_id: str | None
    root_m: tuple[float, float, float] | None
    axis: tuple[float, float, float] | None


def read_reference(document, hole_id):
    centers = {tuple(hole['hole_id']): tuple(hole['nominal_target_xy_m'])
               for hole in document.get('holes', [])}
    seat = next((hole for hole in document.get('holes', []) if tuple(hole['hole_id']) == hole_id), None)
    if seat is None or seat['status'] != 'feasible':
        return None
    xy = seat.get('seat_xy_m')
    scalars = [seat.get('seat_z_m'), document.get('entry_z_m'), document.get('tube_tip_root_z_m')]
    if xy is None or len(xy) != 2 or not document.get('tube_root_body'):
        return None
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in [*xy, *scalars]):
        return None
    return SeatReference(document['tube_root_body'], hole_id, tuple(xy), *scalars, centers)


def position_in_window(reference, frame):
    if frame.tube_id is None:
        return None, 'missing_tube_id'
    if frame.tube_id != reference.tube_id:
        return None, 'wrong_tube'
    if frame.root_m is None or frame.axis is None:
        return None, 'missing_pose'
    x, y, z = map(float, frame.root_m)
    ax, ay, az = map(float, frame.axis)
    length = math.hypot(ax, ay, az)
    if not all(map(math.isfinite, (x, y, z, length))) or length == 0:
        return None, 'invalid_pose'
    tilt = math.degrees(math.atan2(math.hypot(ax, ay), az))
    if tilt > TILT_TOLERANCE_DEG:
        return None, 'tilt'
    axial_scale = (reference.entry_z_m - z) / az
    xy = (x + axial_scale * ax, y + axial_scale * ay)
    located_hole = min(reference.hole_centers, key=lambda key: math.dist(xy, reference.hole_centers[key]))
    if located_hole != reference.hole_id:
        return None, 'wrong_hole'
    if z + az / length * reference.tip_root_z_m >= reference.entry_z_m:
        return None, 'tip_above_entry'
    if math.dist(xy, reference.xy_m) > LATERAL_TOLERANCE_M:
        return None, 'lateral_offset'
    if abs(z - reference.z_m) > AXIAL_TOLERANCE_M:
        return None, 'axial_offset'
    return (xy, z), None


class StableWindow:
    def __init__(self, reference, physics_dt, window_s=DEFAULT_WINDOW_S):
        if not (math.isfinite(physics_dt) and physics_dt > 0 and math.isfinite(window_s) and window_s > 0):
            raise ValueError('Physics timestep and observation window must be finite and positive')
        self.reference = reference
        self.physics_dt = physics_dt
        self.window_s = window_s
        self.required_ticks = math.ceil(window_s / physics_dt)
        self.grasp_seen = False
        self.was_open = False
        self.can_start = False
        self.last_tick = None
        self.anchor = None
        self.release_ticks = []
        self.invalidated_windows = []
        self.open_with_contact_samples = 0
        self.success_tick = None

    def invalidate(self, tick, reason):
        if self.anchor is not None:
            self.invalidated_windows.append(dict(release_tick=self.anchor[0], tick=tick, reason=reason))
            self.anchor = None

    def observe(self, frame):
        if self.reference is None or self.success_tick is not None:
            return
        consecutive = self.last_tick is None or frame.tick == self.last_tick + 1
        if not consecutive:
            self.invalidate(frame.tick, 'missing_substep')
            self.can_start = False
        self.last_tick = frame.tick
        if frame.opened and not self.was_open:
            self.can_start = consecutive
        self.was_open = frame.opened
        if not frame.opened:
            self.grasp_seen = self.grasp_seen or frame.grasp_evidence
            self.invalidate(frame.tick, 'open_command_ended')
            return
        if frame.hand_tube_pairs is None:
            self.invalidate(frame.tick, 'missing_contact_evidence')
            self.can_start = False
            return
        if frame.hand_tube_pairs > 0:
            self.open_with_contact_samples += 1
            self.invalidate(frame.tick, 'hand_recontact')
            self.can_start = True
            return
        if not self.grasp_seen:
            return
        if self.anchor is None:
            if not self.can_start:
                return
            self.release_ticks.append(frame.tick)
            self.anchor = (frame.tick, None, None)
            self.can_start = False

        measurement, reason = position_in_window(self.reference, frame)
        if reason is not None:
            self.invalidate(frame.tick, reason)
            return
        xy, z = measurement
        tick0, xy0, z0 = self.anchor
        if xy0 is None:
            self.anchor = (tick0, xy, z)
        elif math.dist(xy, xy0) > DRIFT_TOLERANCE_M or abs(z - z0) > DRIFT_TOLERANCE_M:
            self.invalidate(frame.tick, 'peak_drift')
            return
        if frame.tick - tick0 >= self.required_ticks:
            self.success_tick = frame.tick

    def result(self, at_horizon):
        status = 'invalid_seat_reference'
        if self.reference is not None:
            if self.success_tick is not None:
                status = 'success'
            else:
                status = 'failed' if at_horizon else 'insufficient_evidence'
        return dict(status=status, release_events=len(self.release_ticks), release_ticks=self.release_ticks,
                    invalidated_windows=self.invalidated_windows,
                    open_with_contact_samples=self.open_with_contact_samples,
                    success_events=int(self.success_tick is not None), success_tick=self.success_tick,
                    window_s=self.window_s, window_steps=self.required_ticks)
