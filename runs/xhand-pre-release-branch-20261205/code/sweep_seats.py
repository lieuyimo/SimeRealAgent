"""Sweep the assembled DexBioLab stock tube down each stock target hole."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg
from scripts.collect import disable_camera_observations
from src.tasks.config.xhand_tube_insert.env_cfgs import reset_xhand_tube_insert_tube_and_target


TASK = 'XHand-Tube-Insert'
AXIS_CLEARANCE_M = 0.013
# Numerical allowance for compiled rigid transforms, not a fit tolerance.
ROUND_OFF_M = 1e-10


@dataclass
class Prism:
    geom: int
    body: int
    kind: str
    center: np.ndarray
    basis: np.ndarray
    dimensions: np.ndarray
    contype: int
    affinity: int

    @property
    def lower(self):
        return float(self.center[2] - self.dimensions[-1])

    @property
    def upper(self):
        return float(self.center[2] + self.dimensions[-1])

    def distance_to_rectangle(self, xy):
        gap = abs((xy - self.center[:2]) @ self.basis) - self.dimensions[:2]
        return float(np.linalg.norm(np.maximum(gap, 0)) + min(float(max(gap)), 0.0))

    def corners(self, offset):
        signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        return self.center[:2] + offset + (signs * self.dimensions[:2]) @ self.basis.T


def shapes(model, data, root, orientation):
    root_rot = data.xmat[root].reshape(3, 3)
    src_to_sweep = orientation @ root_rot.T
    members = {root}
    for body in range(root + 1, model.nbody):
        if model.body_parentid[body] in members:
            members.add(body)
    result = []
    for geom, body in enumerate(model.geom_bodyid):
        mask = (int(model.geom_contype[geom]), int(model.geom_conaffinity[geom]))
        if body not in members or not any(mask):
            continue
        center = src_to_sweep @ (data.geom_xpos[geom] - data.xpos[root])
        basis = src_to_sweep @ data.geom_xmat[geom].reshape(3, 3)
        if not np.allclose(abs(basis[2, 2]), 1, atol=ROUND_OFF_M, rtol=0):
            raise ValueError(f'Geom {geom} is not a Z-aligned prism')
        size = model.geom_size[geom]
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
            kind, dimensions = 'box', size[:3].copy()
        elif model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            kind, dimensions = 'disk', size[:2].copy()
        else:
            raise ValueError(f'Unsupported enabled collision shape for geom {geom}')
        result.append(Prism(geom, int(body), kind, center, basis[:2, :2], dimensions, *mask))
    return result


def point_edge_distance(points, polygon):
    edges = np.roll(polygon, -1, axis=0) - polygon
    offsets = points[:, None, :] - polygon
    fraction = np.sum(offsets * edges, axis=-1) / np.sum(edges * edges, axis=-1)
    nearest = offsets - np.clip(fraction, 0, 1)[..., None] * edges
    return float(np.min(np.linalg.norm(nearest, axis=-1)))


def lateral_clearance(tube, rack, xy):
    if tube.kind == 'disk':
        return rack.distance_to_rectangle(tube.center[:2] + xy) - tube.dimensions[0]
    a, b = tube.corners(xy), rack.corners(np.zeros(2))
    axes = np.column_stack((tube.basis, rack.basis))
    pa, pb = a @ axes, b @ axes
    separation = max(np.maximum(pb.min(axis=0) - pa.max(axis=0), pa.min(axis=0) - pb.max(axis=0)))
    if separation <= 0:
        return float(separation)
    return min(point_edge_distance(a, b), point_edge_distance(b, a))


def can_collide(a, b):
    return bool((a.contype & b.affinity) or (b.contype & a.affinity))


def sweep_hole(xy, tube, rack, body_side, support, tip, entry):
    nominal_z = support.upper - tip.lower
    start_z = entry - tip.lower + AXIS_CLEARANCE_M
    touched = []
    axis_gaps, shape_gaps = [], []
    body_lower = min(g.lower for g in body_side)
    body_upper = max(g.upper for g in body_side)
    for block in rack:
        if block.geom != support.geom and (
            max(nominal_z, block.lower - body_upper) <= min(start_z, block.upper - body_lower)
        ):
            axis_gaps.append((block.distance_to_rectangle(xy), block.geom))
        for part in tube:
            if not can_collide(part, block):
                continue
            # For vertical translation the XY sections are invariant. These
            # limits enclose the full interval with overlapping Z sections.
            enters = block.upper - part.lower
            exits = block.lower - part.upper
            if max(nominal_z, exits) > min(start_z, enters) + ROUND_OFF_M:
                continue
            gap = lateral_clearance(part, block, xy)
            if block.geom != support.geom:
                shape_gaps.append((gap, part.geom, block.geom))
            if gap <= ROUND_OFF_M:
                touched.append((enters, part.geom, block.geom))
    first_z = max((item[0] for item in touched), default=None)
    first = [{'tube_geom_id': part, 'rack_geom_id': block} for z, part, block in touched
             if abs(z - first_z) <= ROUND_OFF_M]
    axis_gap, axis_geom = min(axis_gaps)
    shape_gap, shape_tube, shape_rack = min(shape_gaps)
    tip_passed = nominal_z + tip.lower < entry
    reaches_seat = first_z is not None and abs(first_z - nominal_z) <= ROUND_OFF_M
    expected_support = first == [{'tube_geom_id': tip.geom, 'rack_geom_id': support.geom}]
    feasible = (axis_gap + ROUND_OFF_M >= AXIS_CLEARANCE_M and shape_gap >= -ROUND_OFF_M
                and tip_passed and reaches_seat and expected_support)
    return {
        'status': 'feasible' if feasible else 'geometrically_infeasible',
        'seat_xy_m': xy.tolist() if feasible else None,
        'seat_z_m': nominal_z if feasible else None,
        'nominal_target_xy_m': xy.tolist(), 'designed_seat_z_m': nominal_z,
        'min_axis_to_rack_m': axis_gap, 'limiting_axis_rack_geom_id': axis_geom,
        'min_non_support_footprint_gap_m': shape_gap,
        'limiting_body_pair': [shape_tube, shape_rack],
        'first_contact_z_m': first_z, 'first_contact_pairs': first,
        'tip_below_entry_at_seat': tip_passed, 'reaches_design_seat': reaches_seat,
        'first_contact_is_design_support': expected_support,
    }


def generate():
    cfg = load_env_cfg(TASK, play=True)
    disable_camera_observations(cfg)
    model = Scene(cfg.scene, device='cpu').compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    if model.npair or model.nexclude:
        raise ValueError('Explicit contact overrides must be included in the sweep')
    target = cfg.events['reset_xhand_tube_insert_tube_and_target'].params['target_site_asset_cfg']
    site = model.site(f'{target.name}/{target.site_names[0]}').id
    rack_root = int(model.site_bodyid[site])
    tube_root = model.body('centrifuge_50ml/centrifuge_50ml_screw_body').id
    basis = data.xmat[rack_root].reshape(3, 3)
    rack = shapes(model, data, rack_root, np.eye(3))
    # Official reset uses the identity world orientation for the tube.
    tube = shapes(model, data, tube_root, basis.T)
    if any(g.kind != 'box' for g in rack):
        raise ValueError('Expected the stock rack collision boxes')
    base = basis.T @ (data.site_xpos[site] - data.xpos[rack_root])
    slot_axes = basis.T @ data.site_xmat[site].reshape(3, 3)
    reset_params = cfg.events['reset_xhand_tube_insert_tube_and_target'].params
    import inspect
    parameters = inspect.signature(reset_xhand_tube_insert_tube_and_target).parameters
    sizes = {k: reset_params.get(k, parameters[k].default) for k in ('rows','cols','row_gap','col_gap')}
    grid = [((row, col), (base + row * sizes['row_gap'] * slot_axes[:, 1]
                         + col * sizes['col_gap'] * slot_axes[:, 0])[:2])
            for row in range(sizes['rows']) for col in range(sizes['cols'])]
    support, = [g for g in rack if abs(g.upper - base[2]) <= ROUND_OFF_M
                and all(g.distance_to_rectangle(xy) < 0 for _, xy in grid)]
    tip, = [g for g in tube if g.lower == min(v.lower for v in tube)]
    if tip.kind != 'disk' or np.linalg.norm(tip.center[:2]) > ROUND_OFF_M:
        raise ValueError('Expected a centered, flat collision tip')
    entry = max(g.upper for g in rack if g.geom != support.geom)
    side = [g for g in tube if g.body == tube_root and g.kind == 'box']
    return {
        'task': TASK, 'source_revision': subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
        'rack_frame_body': model.body(rack_root).name, 'tube_root_body': model.body(tube_root).name,
        'entry_z_m': entry, 'support_z_m': support.upper, 'support_geom_id': support.geom,
        'tip_geom_id': tip.geom, 'tube_tip_root_z_m': tip.lower,
        'nominal_cylinder_axis_minimum_m': AXIS_CLEARANCE_M,
        'rack_collision_count': len(rack), 'tube_collision_count': len(tube),
        'tube_root_side_count': len(side),
        'rack_non_support_z_intervals_m': sorted({(g.lower, g.upper) for g in rack if g.geom != support.geom}),
        'holes': [dict(hole_id=list(hole), **sweep_hole(xy, tube, rack, side, support, tip, entry))
                  for hole, xy in grid],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    output = parser.parse_args().output
    result = generate()
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('Feasible holes:', sum(h['status'] == 'feasible' for h in result['holes']), '/', len(result['holes']))


if __name__ == '__main__':
    main()
