"""Four-point registration of real stereo chessboard photos, with held-out corners.

Usage: python check_stereo.py DIRECTORY
Obtain left01.jpg through right04.jpg from opencv/opencv samples/data (see results).
Needs NumPy, SciPy and Pillow. Input checksums are recorded in the output.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

# Hand-located outermost internal junctions in a 480x360 preview (TL, TR, BL, BR).
# Each view is indexed independently. Pair 02 shows the board rotated.
BOARDS = [
    ((9, 6), [(183,70),(386,65),(186,190),(383,200)], [(96,82),(286,70),(101,199),(286,209)]),
    ((6, 9), [(189,58),(405,100),(192,267),(333,299)], [(47,76),(247,105),(96,275),(225,309)]),
    ((9, 6), [(208,53),(453,128),(140,186),(408,292)], [(100,67),(337,132),(32,203),(272,309)]),
    ((9, 6), [(143,98),(387,82),(134,247),(391,255)], [(45,111),(264,87),(35,252),(264,266)]),
]


def homography(source, target):
    rows, values = [], []
    for (x, y), (u, v) in zip(source, target):
        rows.extend([[x,y,1,0,0,0,-u*x,-u*y], [0,0,0,x,y,1,-v*x,-v*y]])
        values.extend([u, v])
    return np.append(np.linalg.solve(rows, values), 1).reshape(3, 3)


def project(points, transform):
    result = np.column_stack([points, np.ones(len(points))]) @ transform.T
    return result[:, :2] / result[:, 2:]


def observed_corners(path, grid, anchors, rough):
    with Image.open(path) as im:
        gray = np.asarray(im.convert('L'), dtype=float)
    gy, gx = np.gradient(gaussian_filter(gray, 1))
    xx, yy, xy = [gaussian_filter(a, 2) for a in (gx*gx, gy*gy, gx*gy)]
    score = xx*yy - xy**2 - 0.04*(xx+yy)**2
    peaks = (score == maximum_filter(score, 9)) & (score > score.max()*0.008)
    tree = cKDTree(np.argwhere(peaks)[:, ::-1])
    reference = np.array(rough) * np.array(gray.shape[::-1]) / [480, 360]
    _, ids = tree.query(reference)
    guesses = project(grid, homography(grid[anchors], tree.data[ids]))
    distance, ids = tree.query(guesses)
    if distance.max() > 12 or len(set(ids)) != len(grid):
        raise ValueError(f'{path}: ambiguous junction indexing, max {distance.max():.1f} px')
    return tree.data[ids]


def stats(values):
    return {key: round(float(val), 2) for key, val in zip(
        ['median_px', 'p95_px'], np.percentile(values, [50, 95]))}


def run(folder):
    results = []
    for i, ((nx, ny), left, right) in enumerate(BOARDS, 1):
        grid = np.array([(x,y) for y in range(ny) for x in range(nx)])
        anchors = [0, nx-1, nx*(ny-1), nx*ny-1]
        paths = [folder / f'{view}{i:02d}.jpg' for view in ('left', 'right')]
        a, b = [observed_corners(p, grid, anchors, rough)
                for p, rough in zip(paths, (left, right))]
        test = np.ones(len(grid), dtype=bool)
        test[anchors] = False
        prediction = project(a[test], homography(a[anchors], b[anchors]))
        translation = a[test] + np.mean(b[anchors] - a[anchors], axis=0)
        error = lambda points: np.linalg.norm(points - b[test], axis=1)
        results.append(dict(pair=i, held_out=int(test.sum()),
                            translation=stats(error(translation)), homography=stats(error(prediction)),
                            sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))
    return dict(source='https://github.com/opencv/opencv/tree/4.x/samples/data', pairs=results)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path)
    print(json.dumps(run(cli.parse_args().directory), indent=2))
