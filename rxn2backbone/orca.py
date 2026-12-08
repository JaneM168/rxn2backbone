"""Parse ORCA output into a `TSRecord`.

Stage 01's missing half. The adapter could start ORCA; it could not read what
came back.

Validated against real ORCA 6.0 output (cclib's regression corpus: a
frequency job and a geometry optimization), so the section layouts here are
observed, not guessed. ORCA has moved this formatting around between major
versions and the frequency block is the worst of it, so all four known
variants are handled:

    ORCA 2:  blank line, then `   0:    0.00 cm**-1`
    ORCA 4:  a `Scaling factor for frequencies` line first
    ORCA 4.1+: same, scaling factor always printed
    ORCA 6:  also `Point group:` and an `Irrep` column

One part is NOT validated against a real file: the IRC. ORCA's IRC output was
not in the corpus I had, so `irc_verified` is only ever set by a marker found
in a file the caller explicitly passes as the IRC job, and the markers are
listed in `IRC_MARKERS` where they can be corrected in one place. Everything
else here was read off real output.

An imaginary mode is detected as a *negative* frequency rather than by
ORCA's `***imaginary mode***` annotation, because the sign is in the number
itself and the annotation text has changed between versions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .types import TSRecord, Vec3

# Eh -> kcal/mol. CODATA: 1 Eh = 627.5094740631 kcal/mol.
HARTREE_KCAL = 627.5094740631
# a.u. of dipole moment -> Debye.
AU_DEBYE = 2.541746473

GEOMETRY_HEADER = "CARTESIAN COORDINATES (ANGSTROEM)"
ENERGY_PREFIX = "FINAL SINGLE POINT ENERGY"
FREQ_HEADER = "VIBRATIONAL FREQUENCIES"
DIPOLE_PREFIX = "Total Dipole Moment"
CONVERGED = "THE OPTIMIZATION HAS CONVERGED"
STATIONARY = "FINAL ENERGY EVALUATION AT THE STATIONARY POINT"

# Not validated against real output -- see the module docstring.
IRC_MARKERS = (
    "THE IRC HAS CONVERGED",
    "IRC CALCULATION CONVERGED",
    "ORCA IRC FINISHED WITHOUT ERROR",
)

_FREQ = re.compile(r"^\s*(\d+):\s+(-?\d+\.\d+)\s+cm\*\*-1")
_ATOM = re.compile(r"^\s*([A-Za-z]{1,2})\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")


class OrcaParseError(ValueError):
    """ORCA output could not be read, or lacks what stage 01 needs."""


@dataclass
class OrcaResult:
    """What one ORCA job produced. Units: Angstrom, cm^-1, Eh, Debye."""

    geometry: list[tuple[str, Vec3]] = field(default_factory=list)
    frequencies: list[float] = field(default_factory=list)
    energy: float | None = None
    dipole: Vec3 | None = None
    optimization_converged: bool = False
    irc_converged: bool = False

    @property
    def imaginary_modes(self) -> int:
        """Negative frequencies, excluding the six near-zero rigid-body modes."""
        return sum(1 for f in self.frequencies if f < -1.0)

    @property
    def energy_kcal(self) -> float | None:
        return None if self.energy is None else self.energy * HARTREE_KCAL


def parse_orca(text: str) -> OrcaResult:
    """Read one ORCA output file.

    The last geometry and the last energy win: an optimization prints both
    once per cycle, and for a converged job the final block is the one at the
    stationary point.
    """
    result = OrcaResult()
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]

        if GEOMETRY_HEADER in line:
            geometry, i = _read_geometry(lines, i + 1)
            if geometry:
                result.geometry = geometry
            continue

        if line.startswith(ENERGY_PREFIX):
            try:
                result.energy = float(line[len(ENERGY_PREFIX):].split()[0])
            except (IndexError, ValueError):
                raise OrcaParseError(f"could not read an energy from {line.strip()!r}") from None

        elif line[:23] == FREQ_HEADER:
            result.frequencies, i = _read_frequencies(lines, i + 1)
            continue

        elif line.startswith(DIPOLE_PREFIX):
            parts = line.split(":", 1)[-1].split()
            if len(parts) >= 3:
                result.dipole = tuple(float(v) * AU_DEBYE for v in parts[:3])

        elif CONVERGED in line or STATIONARY in line:
            result.optimization_converged = True

        elif any(marker in line.upper() for marker in IRC_MARKERS):
            result.irc_converged = True

        i += 1

    if not result.geometry:
        raise OrcaParseError(
            f"no {GEOMETRY_HEADER!r} block found. Is this an ORCA output file?"
        )
    return result


def _read_geometry(lines: list[str], i: int) -> tuple[list[tuple[str, Vec3]], int]:
    # A dashed rule, then one line per atom, then a blank line.
    while i < len(lines) and set(lines[i].strip()) <= {"-"} and lines[i].strip():
        i += 1
    geometry: list[tuple[str, Vec3]] = []
    while i < len(lines):
        match = _ATOM.match(lines[i])
        if not match:
            break
        element, x, y, z = match.groups()
        geometry.append((element.capitalize(), (float(x), float(y), float(z))))
        i += 1
    return geometry, i


def _read_frequencies(lines: list[str], i: int) -> tuple[list[float], int]:
    """Read the frequency block, skipping whichever preamble this ORCA prints."""
    frequencies: list[float] = []
    seen_any = False
    while i < len(lines):
        line = lines[i]
        match = _FREQ.match(line)
        if match:
            frequencies.append(float(match.group(2)))
            seen_any = True
            i += 1
            continue
        if seen_any:
            # One blank line ends the block; the preamble's blanks come before
            # any numbered mode, so this only fires at the end.
            if not line.strip():
                break
            if _FREQ.match(line) is None and line.strip() and not line.startswith(" "):
                break
        i += 1
        if not seen_any and i > len(lines):
            break
    return frequencies, i


def read_orca(path: str) -> OrcaResult:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return parse_orca(fh.read())


def ts_record_from_orca(
    *,
    mechanism_id: str,
    step_index: int,
    rate_determining: bool,
    ts_path: str,
    reactant_path: str,
    irc_path: str | None = None,
    bond_orders: dict[str, float] | None = None,
    geom_uncertainty: float = 0.05,
    barrier_error: float = 2.0,
    method: str | None = None,
) -> TSRecord:
    """Build a `TSRecord` from an ORCA transition state plus its reactant.

    Two files, because the two quantities stage 02 actually needs are both
    differences: the barrier is TS minus reactant, and `delta_mu` is the
    change in dipole moment on the way to the transition state. That change
    is what a theozyme's dipole groups are built to stabilise, so a TS record
    without it cannot be designed against.

    `irc_path` is the IRC job's output. Without it `irc_verified` stays False
    and `TSRecord.validate()` will refuse the record -- deliberately. A clean
    saddle point with one imaginary mode can belong to a different reaction
    than the one intended, and the IRC is the only thing that rules that out.
    """
    ts = read_orca(ts_path)
    reactant = read_orca(reactant_path)

    if ts.energy is None or reactant.energy is None:
        missing = ts_path if ts.energy is None else reactant_path
        raise OrcaParseError(f"no {ENERGY_PREFIX!r} line in {missing}")
    if not ts.frequencies:
        raise OrcaParseError(
            f"{ts_path} has no {FREQ_HEADER!r} block. A transition state has to "
            "be confirmed by a frequency calculation; without one there is no "
            "way to tell a saddle point from a minimum."
        )
    if ts.dipole is None or reactant.dipole is None:
        missing = ts_path if ts.dipole is None else reactant_path
        raise OrcaParseError(
            f"no {DIPOLE_PREFIX!r} line in {missing}; delta_mu cannot be computed, "
            "and it is what the theozyme's dipole groups are designed against"
        )

    irc_verified = False
    if irc_path is not None:
        irc_verified = read_orca(irc_path).irc_converged

    barrier = (ts.energy - reactant.energy) * HARTREE_KCAL
    delta_mu = tuple(t - r for t, r in zip(ts.dipole, reactant.dipole))

    return TSRecord(
        mechanism_id=mechanism_id,
        step_index=step_index,
        rate_determining=rate_determining,
        geometry=ts.geometry,
        imaginary_modes=ts.imaginary_modes,
        irc_verified=irc_verified,
        delta_mu=delta_mu,
        geom_uncertainty=geom_uncertainty,
        barrier=barrier,
        barrier_error=barrier_error,
        bond_orders=bond_orders or {},
        method=method or "orca",
    )
