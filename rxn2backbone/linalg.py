"""Pure-Python 3D geometry: superposition and RMSD.

No NumPy. Rotations come from Horn's quaternion method, which needs only the
largest eigenpair of a symmetric 4x4 matrix -- solved here by cyclic Jacobi.
That avoids an SVD implementation entirely and is numerically well behaved at
this size.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]

IDENTITY3: Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def centroid(points: Sequence[Vec3]) -> Vec3:
    if not points:
        raise ValueError("centroid of an empty point set")
    n = float(len(points))
    return (
        sum(p[0] for p in points) / n,
        sum(p[1] for p in points) / n,
        sum(p[2] for p in points) / n,
    )


def subtract(points: Sequence[Vec3], origin: Vec3) -> list[Vec3]:
    ox, oy, oz = origin
    return [(p[0] - ox, p[1] - oy, p[2] - oz) for p in points]


def add(points: Sequence[Vec3], offset: Vec3) -> list[Vec3]:
    ox, oy, oz = offset
    return [(p[0] + ox, p[1] + oy, p[2] + oz) for p in points]


def apply(rot: Mat3, points: Sequence[Vec3]) -> list[Vec3]:
    out = []
    for x, y, z in points:
        out.append(
            (
                rot[0][0] * x + rot[0][1] * y + rot[0][2] * z,
                rot[1][0] * x + rot[1][1] * y + rot[1][2] * z,
                rot[2][0] * x + rot[2][1] * y + rot[2][2] * z,
            )
        )
    return out


def distance(a: Vec3, b: Vec3) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def rmsd(a: Sequence[Vec3], b: Sequence[Vec3]) -> float:
    """Plain RMSD over paired points. No superposition is performed."""
    if len(a) != len(b):
        raise ValueError(f"point counts differ: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("RMSD over an empty point set")
    total = sum(
        (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2
        for p, q in zip(a, b)
    )
    return math.sqrt(total / len(a))


def _jacobi_eigen(m: list[list[float]], sweeps: int = 64) -> tuple[list[float], list[list[float]]]:
    """Cyclic Jacobi for a small real symmetric matrix.

    Returns (eigenvalues, eigenvectors) where eigenvectors[k] is the vector for
    eigenvalues[k].
    """
    n = len(m)
    a = [row[:] for row in m]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(sweeps):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
        if off < 1e-14:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-18:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
                t = math.copysign(1.0, theta) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq

    eigenvalues = [a[i][i] for i in range(n)]
    eigenvectors = [[v[row][col] for row in range(n)] for col in range(n)]
    return eigenvalues, eigenvectors


def _quaternion_to_matrix(q: Sequence[float]) -> Mat3:
    w, x, y, z = q
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-12:
        return IDENTITY3
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return (
        (w * w + x * x - y * y - z * z, 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
        (2.0 * (x * y + w * z), w * w - x * x + y * y - z * z, 2.0 * (y * z - w * x)),
        (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), w * w - x * x - y * y + z * z),
    )


def superpose(mobile: Sequence[Vec3], reference: Sequence[Vec3]) -> tuple[Mat3, Vec3, Vec3]:
    """Find the rigid transform taking `mobile` onto `reference`.

    Returns (rotation, mobile_centroid, reference_centroid). Apply it as::

        moved = add(apply(rot, subtract(points, mob_c)), ref_c)

    The rotation is derived from the largest eigenvector of Horn's 4x4 key
    matrix, so it is always proper (no reflection), which matters when the
    motif is nearly planar.
    """
    if len(mobile) != len(reference):
        raise ValueError(f"point counts differ: {len(mobile)} vs {len(reference)}")
    if len(mobile) < 3:
        raise ValueError("superposition needs at least 3 points")

    mob_c = centroid(mobile)
    ref_c = centroid(reference)
    p = subtract(mobile, mob_c)
    q = subtract(reference, ref_c)

    r = [[0.0] * 3 for _ in range(3)]
    for pi, qi in zip(p, q):
        for a in range(3):
            for b in range(3):
                r[a][b] += pi[a] * qi[b]

    f = [
        [r[0][0] + r[1][1] + r[2][2], r[1][2] - r[2][1], r[2][0] - r[0][2], r[0][1] - r[1][0]],
        [r[1][2] - r[2][1], r[0][0] - r[1][1] - r[2][2], r[0][1] + r[1][0], r[2][0] + r[0][2]],
        [r[2][0] - r[0][2], r[0][1] + r[1][0], -r[0][0] + r[1][1] - r[2][2], r[1][2] + r[2][1]],
        [r[0][1] - r[1][0], r[2][0] + r[0][2], r[1][2] + r[2][1], -r[0][0] - r[1][1] + r[2][2]],
    ]

    values, vectors = _jacobi_eigen(f)
    best = max(range(4), key=lambda i: values[i])
    return _quaternion_to_matrix(vectors[best]), mob_c, ref_c


def superposed_rmsd(
    mobile: Sequence[Vec3],
    reference: Sequence[Vec3],
    *,
    align_on: tuple[Sequence[Vec3], Sequence[Vec3]] | None = None,
) -> float:
    """RMSD after superposition.

    By default the transform is fitted on the same points the RMSD is measured
    over. Pass `align_on=(mobile_subset, reference_subset)` to fit on one set
    and measure on another -- which is what the published success criterion
    requires: fit on backbone N/CA/C, measure over all heavy atoms.
    """
    if align_on is None:
        fit_mobile, fit_reference = mobile, reference
    else:
        fit_mobile, fit_reference = align_on

    rot, mob_c, ref_c = superpose(fit_mobile, fit_reference)
    moved = add(apply(rot, subtract(mobile, mob_c)), ref_c)
    return rmsd(moved, reference)


def min_pair_distance(a: Iterable[Vec3], b: Iterable[Vec3]) -> float:
    """Smallest distance between any point in `a` and any point in `b`."""
    b = list(b)
    best = math.inf
    for p in a:
        for q in b:
            d = distance(p, q)
            if d < best:
                best = d
    return best
