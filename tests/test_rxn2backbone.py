"""Tests. Run with: python3 -m unittest discover -s tests -v"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rxn2backbone import (  # noqa: E402
    LIGAND_CLASH_CUTOFF,
    DeprecatedFieldWarning,
    DryRunBackbone,
    DryRunSaddlePoint,
    Reaction,
    Role,
    Store,
    catalytic_rmsd,
    enumerate_mechanisms,
    examples,
    make_group,
    run,
    screen,
    screen_all,
    to_scaffolder_input,
    write_motif_pdb,
)
from rxn2backbone import linalg  # noqa: E402
from rxn2backbone.orca import (  # noqa: E402
    OrcaParseError,
    parse_orca,
    ts_record_from_orca,
)
from rxn2backbone.trb import (  # noqa: E402
    TrbError,
    positions_from_trb,
    read_trb,
    write_positions_file,
)
from rxn2backbone.bundle import BUNDLE_FILES, JobSpec, write_bundle  # noqa: E402
from rxn2backbone.pdb import (  # noqa: E402
    PDBError,
    design_from_pdbs,
    dipole_flags,
    expected_residues,
    parse_pdb,
    split_positions,
    verify_constellation,
)
from rxn2backbone.constraints import TheozymeError, minimal_atom_names  # noqa: E402
from rxn2backbone.types import (  # noqa: E402
    ConstraintAtom,
    Design,
    Group,
    Ligand,
    TSRecord,
)


def rotation(axis: str, degrees: float):
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    if axis == "z":
        return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))
    if axis == "y":
        return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


class TestLinalg(unittest.TestCase):
    POINTS = [
        (0.0, 0.0, 0.0),
        (1.5, 0.0, 0.0),
        (0.0, 2.1, 0.0),
        (0.3, 0.4, 1.9),
        (-1.1, 0.7, 0.2),
    ]

    def test_superposition_recovers_a_rigid_transform(self):
        for axis in ("x", "y", "z"):
            for angle in (17.0, 90.0, 143.0):
                rot = rotation(axis, angle)
                moved = linalg.add(linalg.apply(rot, self.POINTS), (4.0, -2.0, 7.5))
                self.assertLess(
                    linalg.superposed_rmsd(moved, self.POINTS),
                    1e-6,
                    f"failed for {axis} {angle}",
                )

    def test_rmsd_is_exact_for_a_known_displacement(self):
        shifted = [(x + 3.0, y, z) for x, y, z in self.POINTS]
        self.assertAlmostEqual(linalg.rmsd(self.POINTS, shifted), 3.0, places=12)

    def test_superposition_refuses_to_invert_a_chiral_motif(self):
        """A mirrored non-planar motif must NOT superimpose.

        This is the check that matters for an active site: a theozyme and its
        enantiomer position the same atoms at the same distances and catalyse
        a different stereochemical outcome. If the fit silently reflected, a
        mirror-image design would score as perfect.
        """
        chiral = [
            (0.0, 0.0, 0.0),
            (1.5, 0.0, 0.0),
            (0.0, 1.2, 0.0),
            (0.2, 0.3, 1.8),
            (-0.9, 0.4, 0.6),
        ]
        mirrored = [(x, y, -z) for x, y, z in chiral]
        self.assertGreater(linalg.superposed_rmsd(mirrored, chiral), 0.5)

    def test_a_mirrored_planar_motif_is_reachable_by_rotation(self):
        """Planar motifs are the exception, and it is not a bug.

        Reflecting a flat set across a line in its own plane is the same
        operation as rotating it 180 degrees about that line. A planar
        theozyme therefore cannot distinguish its own mirror image, which is
        a fact about the geometry, not a defect in the fit.
        """
        planar = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)]
        mirrored = [(x, -y, z) for x, y, z in planar]
        self.assertLess(linalg.superposed_rmsd(mirrored, planar), 1e-9)

    def test_align_on_subset_measures_over_the_full_set(self):
        rot = rotation("z", 35.0)
        moved = linalg.add(linalg.apply(rot, self.POINTS), (1.0, 1.0, 1.0))
        value = linalg.superposed_rmsd(
            moved, self.POINTS, align_on=(moved[:3], self.POINTS[:3])
        )
        self.assertLess(value, 1e-6)

    def test_mismatched_lengths_raise(self):
        with self.assertRaises(ValueError):
            linalg.rmsd(self.POINTS, self.POINTS[:2])


class TestMechanisms(unittest.TestCase):
    def test_ester_hydrolysis_returns_all_four(self):
        rxn = Reaction("CC(=O)OCC>>CC(=O)O.CCO", reaction_class="ester_hydrolysis")
        ids = {m.id for m in enumerate_mechanisms(rxn)}
        self.assertEqual(ids, {"BAc2", "AAc2", "AAl1", "BAl1"})

    def test_stepwise_paths_are_flagged(self):
        from rxn2backbone.mechanisms import stepwise_warnings

        rxn = Reaction("CC(=O)OCC>>CC(=O)O.CCO", reaction_class="ester_hydrolysis")
        bac2 = next(m for m in enumerate_mechanisms(rxn) if m.id == "BAc2")
        self.assertTrue(bac2.has_intermediate)
        self.assertTrue(any("thermodynamic sink" in w for w in stepwise_warnings(bac2)))

    def test_concerted_path_gets_no_intermediate_warning(self):
        from rxn2backbone.mechanisms import stepwise_warnings

        rxn = Reaction("C>>C", reaction_class="retroaldol")
        metal = next(m for m in enumerate_mechanisms(rxn) if m.id == "metal-enolate")
        self.assertTrue(metal.concerted)
        self.assertEqual(stepwise_warnings(metal), [])

    def test_bad_reaction_smiles_rejected(self):
        with self.assertRaises(ValueError):
            Reaction("CC(=O)OCC")


class TestTypesValidation(unittest.TestCase):
    def _ts(self, **overrides):
        base = dict(
            mechanism_id="BAc2",
            step_index=0,
            rate_determining=True,
            geometry=[("C", (0.0, 0.0, 0.0))],
            imaginary_modes=1,
            irc_verified=True,
            delta_mu=(1.0, 0.0, 0.0),
            geom_uncertainty=0.04,
            barrier=20.0,
            barrier_error=1.5,
        )
        base.update(overrides)
        return TSRecord(**base)

    def test_two_imaginary_modes_is_not_a_saddle_point(self):
        with self.assertRaisesRegex(ValueError, "imaginary modes"):
            self._ts(imaginary_modes=2).validate()

    def test_unverified_irc_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "IRC not verified"):
            self._ts(irc_verified=False).validate()

    def test_uncertainty_must_be_carried(self):
        with self.assertRaisesRegex(ValueError, "geom_uncertainty"):
            self._ts(geom_uncertainty=0.0).validate()

    def test_base_without_pka_target_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "pka_target"):
            Group(
                residue="GLU",
                atoms=[ConstraintAtom("OE1", (0.0, 0.0, 0.0))],
                role=Role.BASE,
            )

    def test_zero_product_margin_is_rejected(self):
        cs = examples.cysteine_hydrolase()
        cs.product_margin_min = 0.0
        with self.assertRaisesRegex(ValueError, "product_margin_min"):
            cs.validate()

    def test_deprecated_fields_warn(self):
        cs = examples.cysteine_hydrolase()
        cs.rotamer = {"CYS1": [-60.0]}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cs.validate()
        self.assertTrue(any(w.category is DeprecatedFieldWarning for w in caught))

    def test_metal_ligands_require_a_metal(self):
        cs = examples.zinc_hydrolase()
        cs.metal = None
        with self.assertRaisesRegex(ValueError, "no metal set"):
            cs.validate()

    def test_rasa_must_reference_real_atoms(self):
        with self.assertRaisesRegex(ValueError, "unknown ligand atom"):
            Ligand(
                name="TS",
                atoms=[ConstraintAtom("C1", (0.0, 0.0, 0.0))],
                rasa={"C9": 0.5},
            )


class TestConstraints(unittest.TestCase):
    def test_minimal_atoms_are_smaller_than_full_sidechains(self):
        from rxn2backbone.constraints import SIDECHAIN_ATOMS

        minimal = minimal_atom_names("LYS", Role.NUCLEOPHILE)
        self.assertEqual(minimal, ("NZ", "CE"))
        self.assertLess(len(minimal), len(SIDECHAIN_ATOMS["LYS"]))

    def test_missing_coordinates_are_reported_by_name(self):
        with self.assertRaisesRegex(TheozymeError, "CB"):
            make_group("CYS", {"SG": (0.0, 0.0, 0.0)}, Role.NUCLEOPHILE)

    def test_scaffolder_input_omits_rotamers_and_indices(self):
        config = to_scaffolder_input(examples.cysteine_hydrolase())
        self.assertEqual(config["motif"]["rotamers"], "infer")
        self.assertEqual(config["motif"]["sequence_indices"], "infer")
        self.assertFalse(config["motif"]["indexed"])
        for atom in config["motif"]["atoms"]:
            self.assertNotIn("rotamer", atom)
            self.assertNotIn("sequence_index", atom)

    def test_ori_defaults_to_the_motif_centre(self):
        cs = examples.zinc_hydrolase()
        self.assertIsNotNone(cs.ori)
        self.assertEqual(len(cs.ori), 3)

    def test_dipole_group_carries_backbone_atoms(self):
        cs = examples.cysteine_hydrolase()
        dipole = [g for g in cs.groups if g.role is Role.DIPOLE]
        self.assertEqual(len(dipole), 1)
        self.assertEqual(set(dipole[0].atom_names), {"N", "CA", "C"})

    def test_motif_pdb_is_well_formed(self):
        cs = examples.zinc_hydrolase()
        with tempfile.TemporaryDirectory() as tmp:
            text = write_motif_pdb(cs, os.path.join(tmp, "m.pdb"))
        lines = [ln for ln in text.splitlines() if ln.startswith(("ATOM", "HETATM"))]
        self.assertEqual(len(lines), cs.constraint_atom_count + len(cs.ligand.atoms) + 1)
        for line in lines:
            self.assertGreaterEqual(len(line), 66)
            float(line[30:38])
            float(line[38:46])
            float(line[46:54])

    def test_hydrogen_bond_distances_are_chemically_sane(self):
        """Donors must sit 2.6-3.2 A from the atom carrying developing charge."""
        cs = examples.cysteine_hydrolase()
        oxyanion = next(a.xyz for a in cs.ligand.atoms if a.name == "O1")
        donors = [g for g in cs.groups if g.role in (Role.DONOR, Role.DIPOLE)]
        contacts = []
        for group in donors:
            best = min(linalg.distance(a.xyz, oxyanion) for a in group.atoms)
            contacts.append((group.residue, best))
        close = [(r, d) for r, d in contacts if 2.5 <= d <= 3.3]
        self.assertGreaterEqual(
            len(close), 2, f"expected >=2 donors in H-bond range, got {contacts}"
        )

    def test_nucleophile_sits_at_attack_distance(self):
        cs = examples.cysteine_hydrolase()
        carbonyl = next(a.xyz for a in cs.ligand.atoms if a.name == "C1")
        sg = next(
            a.xyz
            for g in cs.groups
            if g.role is Role.NUCLEOPHILE
            for a in g.atoms
            if a.name == "SG"
        )
        self.assertTrue(2.0 <= linalg.distance(sg, carbonyl) <= 2.6)

    def test_metal_coordination_distances(self):
        cs = examples.zinc_hydrolase()
        zn = (0.0, 0.0, 0.0)
        for group in [g for g in cs.groups if g.role is Role.METAL_LIGAND]:
            best = min(linalg.distance(a.xyz, zn) for a in group.atoms)
            self.assertTrue(1.9 <= best <= 2.3, f"{group.residue} at {best:.2f} A")

    def test_metal_without_a_position_is_rejected(self):
        cs = examples.zinc_hydrolase()
        cs.metal_xyz = None
        with self.assertRaisesRegex(ValueError, "no metal_xyz"):
            cs.validate()

    def test_bad_coordination_distance_is_rejected(self):
        cs = examples.zinc_hydrolase()
        cs.metal_xyz = (8.0, 8.0, 8.0)  # nowhere near its ligands
        with self.assertRaisesRegex(ValueError, "expected 1.7-2.6"):
            cs.validate()

    def test_metal_is_written_at_its_own_position(self):
        cs = examples.zinc_hydrolase()
        with tempfile.TemporaryDirectory() as tmp:
            text = write_motif_pdb(cs, os.path.join(tmp, "m.pdb"))
        zn_line = next(ln for ln in text.splitlines() if " ZN " in ln)
        written = (float(zn_line[30:38]), float(zn_line[38:46]), float(zn_line[46:54]))
        for got, want in zip(written, cs.metal_xyz):
            self.assertAlmostEqual(got, want, places=3)

    def test_two_letter_element_column(self):
        cs = examples.zinc_hydrolase()
        with tempfile.TemporaryDirectory() as tmp:
            text = write_motif_pdb(cs, os.path.join(tmp, "m.pdb"))
        zn_line = next(ln for ln in text.splitlines() if " ZN " in ln)
        self.assertEqual(zn_line[76:78].strip(), "ZN")
        sg_line = next(ln for ln in text.splitlines() if "ND1" in ln)
        self.assertEqual(sg_line[76:78].strip(), "N")

    def test_general_base_adds_exactly_one_group(self):
        with_base = examples.zinc_hydrolase(general_base=True)
        without = examples.zinc_hydrolase(general_base=False)
        self.assertEqual(len(with_base.groups) - len(without.groups), 1)
        added = with_base.groups[-1]
        self.assertEqual(added.residue, "GLU")
        self.assertEqual(added.role, Role.BASE)
        self.assertIsNotNone(added.pka_target)


class TestFilters(unittest.TestCase):
    def _design(self, displacement: float, clash: float = 5.0) -> Design:
        catalytic = {
            "CYS1:SG": (0.0, 0.0, 0.0),
            "CYS1:CB": (1.8, 0.0, 0.0),
            "HIS2:NE2": (0.0, 3.0, 0.0),
            "HIS2:CE1": (1.0, 3.8, 0.0),
        }
        backbone = {
            "CYS1:N": (0.0, -1.5, 1.0),
            "CYS1:CA": (1.2, -2.1, 1.0),
            "CYS1:C": (2.3, -1.3, 1.2),
        }
        predicted = {k: (v[0] + displacement, v[1], v[2]) for k, v in catalytic.items()}
        return Design(
            design_id=f"d{displacement}",
            mechanism_id="covalent-triad",
            sequence="",
            catalytic_atoms=catalytic,
            catalytic_backbone=backbone,
            predicted_atoms=predicted,
            predicted_backbone=dict(backbone),
            ligand_atoms={"C1": (0.0, 0.0, clash)},
            protein_atoms={"CYS1:SG": (0.0, 0.0, 0.0)},
        )

    def test_rigid_displacement_is_absorbed_by_superposition(self):
        # A pure translation of every catalytic atom is not an error in the
        # active site; superposition on the backbone should remove it.
        self.assertLess(catalytic_rmsd(self._design(0.0)), 1e-9)

    def test_a_good_design_passes(self):
        result = screen(self._design(0.0))
        self.assertTrue(result.passed, result.reasons)

    def test_a_clash_fails(self):
        result = screen(self._design(0.0, clash=1.0))
        self.assertFalse(result.passed)
        self.assertTrue(any("clash" in r for r in result.reasons))

    def test_cutoff_is_one_point_five_angstrom(self):
        from rxn2backbone import CATALYTIC_RMSD_CUTOFF, LIGAND_CLASH_CUTOFF

        self.assertEqual(CATALYTIC_RMSD_CUTOFF, 1.5)
        self.assertEqual(LIGAND_CLASH_CUTOFF, 1.5)

    def test_missing_product_margin_fails_when_required(self):
        cs = examples.cysteine_hydrolase()
        result = screen(self._design(0.0), cs)
        self.assertFalse(result.passed)
        self.assertTrue(any("product margin" in r for r in result.reasons))

    def test_sufficient_product_margin_passes(self):
        cs = examples.cysteine_hydrolase()
        result = screen(self._design(0.0), cs, product_margin=cs.product_margin_min + 0.5)
        self.assertTrue(result.passed, result.reasons)

    def test_tight_product_binding_fails(self):
        cs = examples.cysteine_hydrolase()
        result = screen(self._design(0.0), cs, product_margin=0.1)
        self.assertFalse(result.passed)
        self.assertTrue(any("binds too tightly" in r for r in result.reasons))

    def test_screen_all_ranks_passing_designs_first(self):
        designs = [self._design(0.0, clash=1.0), self._design(0.0)]
        results = screen_all(designs)
        self.assertTrue(results[0].passed)
        self.assertFalse(results[-1].passed)


class TestStore(unittest.TestCase):
    def test_second_call_is_a_cache_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(tmp)
            calls = []

            def compute():
                calls.append(1)
                return {"value": 42}

            first, cached_first = store.cached("ns", "k", compute)
            second, cached_second = store.cached("ns", "k", compute)

            self.assertFalse(cached_first)
            self.assertTrue(cached_second)
            self.assertEqual(len(calls), 1)
            self.assertEqual(first, second)

    def test_method_is_part_of_the_key(self):
        from rxn2backbone.store import ts_record_key

        a = ts_record_key("BAc2", 0, "wB97X-D", "A>>B")
        b = ts_record_key("BAc2", 0, "B3LYP", "A>>B")
        self.assertNotEqual(a, b)


class TestPipeline(unittest.TestCase):
    def test_end_to_end_dry_run(self):
        rxn = Reaction("CC(=O)OCC>>CC(=O)O.CCO", reaction_class="ester_hydrolysis")
        with tempfile.TemporaryDirectory() as tmp:
            result = run(
                rxn,
                theozyme_builder=examples.cysteine_hydrolase,
                store=Store(os.path.join(tmp, "cache")),
                saddle_adapter=DryRunSaddlePoint(seed=1),
                backbone_adapter=DryRunBackbone(seed=1, backbones=40),
                workdir=tmp,
                allow_unverified_ts=True,
                product_margin=3.0,
            )
        self.assertEqual(len(result.runs), 4)  # all four ester mechanisms
        self.assertEqual(result.total_designs, 4 * 40)
        self.assertGreater(result.total_passed, 0)
        self.assertLess(result.total_passed, result.total_designs)
        self.assertIn("mechanisms", result.report())

    def test_unverified_ts_is_refused_by_default(self):
        rxn = Reaction("CC(=O)OCC>>CC(=O)O.CCO", reaction_class="ester_hydrolysis")
        with tempfile.TemporaryDirectory() as tmp:
            result = run(
                rxn,
                theozyme_builder=examples.cysteine_hydrolase,
                store=Store(os.path.join(tmp, "cache")),
                saddle_adapter=DryRunSaddlePoint(seed=2),
                backbone_adapter=DryRunBackbone(seed=2, backbones=4),
                workdir=tmp,
                allow_unverified_ts=False,
            )
        self.assertTrue(all(r.error is not None for r in result.runs))
        self.assertTrue(all("IRC" in r.error for r in result.runs))

    def test_second_run_hits_the_ts_cache(self):
        rxn = Reaction("CC(=O)OCC>>CC(=O)O.CCO", reaction_class="ester_hydrolysis")
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(os.path.join(tmp, "cache"))
            kwargs = dict(
                theozyme_builder=examples.cysteine_hydrolase,
                store=store,
                saddle_adapter=DryRunSaddlePoint(seed=3),
                backbone_adapter=DryRunBackbone(seed=3, backbones=4),
                workdir=tmp,
                allow_unverified_ts=True,
                product_margin=3.0,
            )
            first = run(rxn, **kwargs)
            second = run(rxn, **kwargs)
        self.assertEqual(sum(r.cache_hits for r in first.runs), 0)
        self.assertGreater(sum(r.cache_hits for r in second.runs), 0)

    def test_every_mechanism_is_carried_not_just_one(self):
        rxn = Reaction("CC(=O)OCC>>CC(=O)O.CCO", reaction_class="ester_hydrolysis")
        with tempfile.TemporaryDirectory() as tmp:
            result = run(
                rxn,
                theozyme_builder=examples.cysteine_hydrolase,
                store=Store(os.path.join(tmp, "cache")),
                saddle_adapter=DryRunSaddlePoint(seed=4),
                backbone_adapter=DryRunBackbone(seed=4, backbones=4),
                workdir=tmp,
                allow_unverified_ts=True,
                product_margin=3.0,
            )
        self.assertEqual({r.mechanism.id for r in result.runs},
                         {"BAc2", "AAc2", "AAl1", "BAl1"})


class TestCLI(unittest.TestCase):
    def test_mechanisms_command(self):
        from rxn2backbone.cli import main

        self.assertEqual(main(["mechanisms"]), 0)

    def test_emit_writes_three_files(self):
        from rxn2backbone.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(main(["emit", "zinc_hydrolase", "--outdir", tmp]), 0)
            self.assertEqual(len(os.listdir(tmp)), 3)

    def test_run_command_dry(self):
        from rxn2backbone.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            code = main(
                ["run", "--example", "cysteine_hydrolase", "--workdir", tmp,
                 "--backbones", "8", "--product-margin", "3.0", "--json"]
            )
        self.assertEqual(code, 0)


# --------------------------------------------------------------------------
# Stage 04 return path: PDB in, Design out
# --------------------------------------------------------------------------


def _pdb(rows):
    """Build a PDB from (record, serial, name, resname, chain, resseq, xyz, element)."""
    lines = []
    for record, serial, name, resname, chain, resseq, (x, y, z), element in rows:
        lines.append(
            f"{record:<6}{serial:>5} {name:<4} {resname:>3} {chain}{resseq:>4}    "
            f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00          {element:>2}"
        )
    return "\n".join(lines) + "\nEND\n"


def _triad(offset=(0.0, 0.0, 0.0), residues=("CYS", "HIS", "ASN")):
    """Three catalytic residues with backbone and one sidechain atom each."""
    dx, dy, dz = offset
    rows = []
    serial = 0
    sidechain = {"CYS": ("SG", "S"), "HIS": ("NE2", "N"), "ASN": ("OD1", "O"),
                 "GLN": ("NE2", "N"), "GLY": ("O", "O"), "ALA": ("CB", "C")}
    for i, resname in enumerate(residues, start=1):
        base = (3.0 * i, 0.0, 0.0)
        for name, element, d in (
            ("N", "N", (0.0, 0.0, 0.0)),
            ("CA", "C", (1.4, 0.0, 0.0)),
            ("C", "C", (2.0, 1.2, 0.0)),
            (*sidechain[resname], (1.0, 2.0, 1.0)),
        ):
            serial += 1
            rows.append(
                ("ATOM", serial, name, resname, "A", i,
                 (base[0] + d[0] + dx, base[1] + d[1] + dy, base[2] + d[2] + dz),
                 element)
            )
    return rows


class TestPDB(unittest.TestCase):
    def test_parses_by_column_not_whitespace(self):
        # A residue named CA and an atom named CA both appear; whitespace
        # splitting would merge or mis-shift these.
        text = (
            "ATOM      1  CA  ALA A  12      11.104   6.134  -6.504  1.00  0.00           C\n"
            "HETATM    2 CA    CA A  13       1.000   2.000   3.000  1.00  0.00          CA\n"
        )
        atoms = parse_pdb(text)
        self.assertEqual(atoms[0].name, "CA")
        self.assertEqual(atoms[0].resname, "ALA")
        self.assertEqual(atoms[0].element, "C")
        self.assertEqual(atoms[1].name, "CA")
        self.assertEqual(atoms[1].resname, "CA")
        self.assertEqual(atoms[1].element, "CA")
        self.assertEqual(atoms[1].resseq, 13)

    def test_negative_and_tight_coordinates(self):
        # Adjacent columns with no separating space: -1234.567-1234.567
        text = (
            "ATOM      1  N   GLY A   1    "
            "-123.456-123.456 123.456  1.00  0.00           N\n"
        )
        atoms = parse_pdb(text)
        self.assertAlmostEqual(atoms[0].xyz[0], -123.456)
        self.assertAlmostEqual(atoms[0].xyz[1], -123.456)
        self.assertAlmostEqual(atoms[0].xyz[2], 123.456)

    def test_truncated_record_rejected(self):
        with self.assertRaises(PDBError):
            parse_pdb("ATOM      1  N   GLY A   1    \n")

    def test_no_atoms_rejected(self):
        with self.assertRaises(PDBError):
            parse_pdb("HEADER    nothing here\nEND\n")

    def test_motif_pdb_round_trips(self):
        cs = examples.zinc_hydrolase(general_base=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "motif.pdb")
            write_motif_pdb(cs, path)
            with open(path) as fh:
                atoms = parse_pdb(fh.read())
        self.assertEqual(
            len([a for a in atoms if a.record == "ATOM"]), cs.constraint_atom_count
        )
        zinc = [a for a in atoms if a.element == "ZN"]
        self.assertEqual(len(zinc), 1)
        # The metal goes where the theozyme says, not at the motif centroid.
        self.assertEqual(zinc[0].xyz, cs.metal_xyz)

    def test_design_from_pdbs_then_screen(self):
        cs = examples.cysteine_hydrolase()
        positions = [("A", 1), ("A", 2), ("A", 3)]
        design = _pdb(_triad())
        # Prediction displaced by 0.2 A per axis: well inside the 1.5 A cutoff.
        prediction = _pdb(_triad(offset=(0.2, 0.2, 0.2)))
        d = design_from_pdbs(
            design_id="d1",
            mechanism_id=cs.mechanism_id,
            design_pdb=design,
            prediction_pdb=prediction,
            catalytic_positions=positions,
        )
        self.assertEqual(len(d.catalytic_atoms), 3)      # sidechains only
        self.assertEqual(len(d.catalytic_backbone), 9)   # N, CA, C x 3
        result = screen(d, cs, product_margin=cs.product_margin_min + 1.0)
        self.assertTrue(result.passed, result.reasons)
        # A rigid translation is removed by the superposition.
        self.assertLess(result.catalytic_rmsd, 0.01)

    def test_displaced_sidechain_fails_the_cutoff(self):
        cs = examples.cysteine_hydrolase()
        rows = _triad()
        moved = [
            (r[0], r[1], r[2], r[3], r[4], r[5],
             (r[6][0] + (9.0 if r[2] == "SG" else 0.0), r[6][1], r[6][2]), r[7])
            for r in rows
        ]
        d = design_from_pdbs(
            design_id="d2",
            mechanism_id=cs.mechanism_id,
            design_pdb=_pdb(rows),
            prediction_pdb=_pdb(moved),
            catalytic_positions=[("A", 1), ("A", 2), ("A", 3)],
        )
        result = screen(d, cs, product_margin=cs.product_margin_min + 1.0)
        self.assertFalse(result.passed)

    def test_wrong_positions_rejected_not_silently_scored(self):
        cs = examples.cysteine_hydrolase()
        with self.assertRaises(PDBError):
            design_from_pdbs(
                design_id="d3",
                mechanism_id=cs.mechanism_id,
                design_pdb=_pdb(_triad()),
                prediction_pdb=_pdb(_triad()),
                catalytic_positions=[("A", 77), ("A", 78), ("A", 79)],
            )

    def test_verify_constellation_catches_wrong_residue(self):
        cs = examples.cysteine_hydrolase()
        wanted = expected_residues(cs)
        atoms = parse_pdb(_pdb(_triad(residues=tuple(wanted[:3]))))
        positions = [("A", 1), ("A", 2), ("A", 3)]
        # Fewer positions than groups is itself a complaint.
        self.assertTrue(verify_constellation(atoms, cs, positions))

        bad = parse_pdb(_pdb(_triad(residues=("ALA", "HIS", "ASN"))))
        problems = verify_constellation(bad, cs, positions[: len(wanted)])
        self.assertTrue(any("ALA" in p for p in problems))

    def test_hydrogens_are_not_measured(self):
        rows = _triad()
        rows.append(("ATOM", 99, "HG", "CYS", "A", 1, (5.0, 5.0, 5.0), "H"))
        d = design_from_pdbs(
            design_id="d4",
            mechanism_id="m",
            design_pdb=_pdb(rows),
            prediction_pdb=_pdb(rows),
            catalytic_positions=[("A", 1), ("A", 2), ("A", 3)],
        )
        self.assertNotIn("A1:HG", d.catalytic_atoms)


class TestBundle(unittest.TestCase):
    def test_writes_every_declared_file(self):
        cs = examples.zinc_hydrolase(general_base=True)
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_bundle(cs, tmp, JobSpec(backbones=4))
            for name in BUNDLE_FILES:
                self.assertTrue(
                    os.path.exists(os.path.join(tmp, name)), f"missing {name}"
                )
            self.assertTrue(os.path.exists(os.path.join(tmp, "submit.sbatch")))
            self.assertTrue(os.access(os.path.join(tmp, "run.sh"), os.X_OK))
        self.assertEqual(manifest["mechanism_id"], cs.mechanism_id)
        self.assertEqual(manifest["motif"]["rotamers"], "infer")
        self.assertIs(manifest["motif"]["indexed"], False)
        self.assertEqual(
            manifest["requires_before_screening"], ["outputs/catalytic_positions.json"]
        )

    def test_generated_screen_script_compiles(self):
        cs = examples.cysteine_hydrolase()
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(cs, tmp, JobSpec(slurm=False))
            with open(os.path.join(tmp, "screen.py")) as fh:
                compile(fh.read(), "screen.py", "exec")
            self.assertFalse(os.path.exists(os.path.join(tmp, "submit.sbatch")))

    def test_config_round_trips_the_constraint_set(self):
        import json as _json

        from rxn2backbone.types import constraint_set_from_dict

        cs = examples.zinc_hydrolase(general_base=True)
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(cs, tmp)
            with open(os.path.join(tmp, "inputs", "constraints.json")) as fh:
                back = constraint_set_from_dict(_json.load(fh))
            with open(os.path.join(tmp, "config", "job.yaml")) as fh:
                yaml_text = fh.read()
        self.assertEqual(back.constraint_atom_count, cs.constraint_atom_count)
        self.assertEqual(back.metal_xyz, cs.metal_xyz)
        # The caveat the bundle exists to make checkable, in one place.
        self.assertIn("commands:", yaml_text)
        self.assertIn("scaffold:", yaml_text)

    def test_env_setup_and_commands_reach_run_sh(self):
        cs = examples.cysteine_hydrolase()
        spec = JobSpec(
            scaffold_cmd="my-rfd2",
            mpnn_cmd="my-mpnn",
            fold_cmd="my-chai",
            env_setup=["conda activate rfd2"],
            backbones=7,
        )
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(cs, tmp, spec)
            with open(os.path.join(tmp, "run.sh")) as fh:
                run_sh = fh.read()
        for token in ("my-rfd2", "my-mpnn", "my-chai", "conda activate rfd2",
                      "--num-designs 7"):
            self.assertIn(token, run_sh)

    def test_external_backbone_prepares_then_refuses(self):
        from rxn2backbone.adapters import ExternalBackbone, ToolUnavailable

        cs = examples.cysteine_hydrolase()
        adapter = ExternalBackbone(program=None)
        with tempfile.TemporaryDirectory() as tmp:
            if adapter.available():
                self.skipTest("a scaffolding model is installed")
            with self.assertRaises(ToolUnavailable) as caught:
                adapter.run(cs, tmp)
            outdir = adapter.prepare(cs, tmp)
            # The refusal names the directory it just wrote.
            self.assertIn(outdir, str(caught.exception))
            self.assertTrue(os.path.exists(os.path.join(outdir, "run.sh")))


class TestMetalSite(unittest.TestCase):
    """A metal is neither a catalytic residue nor part of the ligand."""

    # Motif order: HIS, HIS, ASP, GLU (GLU is the general base, not a ligand).
    POSITIONS = [("A", 1), ("A", 2), ("A", 3), ("A", 4)]

    def _cs(self):
        return examples.zinc_hydrolase(general_base=True)

    def _pair(self, *, zn_shift=0.0, drop_metal=False, extra_metal=False):
        cs = self._cs()
        residues = ("HIS", "HIS", "ASP", "GLU")
        rows, serial = [], 0
        # Put each coordinating atom on its coordination sphere, around the
        # metal at the origin, so the geometry starts out valid.
        sphere = [(1.95, 0.0, 0.0), (-0.98, 1.69, 0.0),
                  (-0.98, -1.69, 0.0), (0.0, 0.0, 4.0)]
        names = {"HIS": ("NE2", "N"), "ASP": ("OD1", "O"), "GLU": ("OE1", "O")}
        for i, (resname, xyz) in enumerate(zip(residues, sphere), start=1):
            name, element = names[resname]
            serial += 1
            rows.append(("ATOM", serial, name, resname, "A", i, xyz, element))
            for off, (nm, el) in enumerate((("N", "N"), ("CA", "C"), ("C", "C"))):
                serial += 1
                rows.append(("ATOM", serial, nm, resname, "A", i,
                             (xyz[0] * 3 + 1.3 * off, xyz[1] * 3, xyz[2] * 3 - 1.1), el))
        design = _pdb(rows)

        pred_rows = list(rows)
        if not drop_metal:
            serial += 1
            pred_rows.append(("HETATM", serial, "ZN", "ZN", "B", 2,
                              (zn_shift, 0.0, 0.0), "ZN"))
        if extra_metal:
            serial += 1
            pred_rows.append(("HETATM", serial, "ZN", "ZN", "B", 3,
                              (20.0, 0.0, 0.0), "ZN"))
        # The transition state, parked clear of the protein.
        serial += 1
        pred_rows.append(("HETATM", serial, "O1", "TSZ", "B", 1,
                          (40.0, 0.0, 0.0), "O"))
        return cs, design, _pdb(pred_rows)

    def _design(self, **kwargs):
        cs, design, prediction = self._pair(**kwargs)
        return cs, design_from_pdbs(
            design_id="zn",
            mechanism_id=cs.mechanism_id,
            design_pdb=design,
            prediction_pdb=prediction,
            catalytic_positions=self.POSITIONS,
            ligand_resnames=["TSZ"],
            metal_resname="ZN",
        )

    def test_one_window_for_both_directions(self):
        from rxn2backbone import METAL_COORD_MAX, METAL_COORD_MIN

        self.assertEqual((METAL_COORD_MIN, METAL_COORD_MAX), (1.7, 2.6))

    def test_coordination_number_counts_metal_ligand_groups(self):
        cs = self._cs()
        self.assertEqual(cs.coordination_number, 3)   # HIS, HIS, ASP
        self.assertIn("NE2", cs.coordinating_atom_names)
        self.assertNotIn("OE1", cs.coordinating_atom_names)  # GLU is the base

    def test_a_well_coordinated_metal_passes(self):
        cs, d = self._design(zn_shift=0.0)
        self.assertIsNotNone(d.predicted_metal)
        result = screen(d, cs, product_margin=cs.product_margin_min + 1.0)
        self.assertTrue(result.passed, result.reasons)
        self.assertEqual(len(result.metal_coordination), 3)

    def test_a_displaced_metal_now_fails(self):
        """The gap this closes: the constellation is fine, the site is not."""
        cs, d = self._design(zn_shift=3.0)
        result = screen(d, cs, product_margin=cs.product_margin_min + 1.0)
        self.assertLess(result.catalytic_rmsd, 0.01)   # constellation perfect
        self.assertFalse(result.passed)
        self.assertTrue(any("coordination" in r for r in result.reasons))

    def test_a_metal_too_close_is_a_clash_not_a_bond(self):
        cs, d = self._design(zn_shift=0.8)
        result = screen(d, cs, product_margin=cs.product_margin_min + 1.0)
        self.assertFalse(result.passed)
        self.assertTrue(any("not a bond" in r for r in result.reasons))

    def test_a_missing_metal_is_not_a_pass_by_default(self):
        cs, d = self._design(drop_metal=True)
        self.assertIsNone(d.predicted_metal)
        result = screen(d, cs, product_margin=cs.product_margin_min + 1.0)
        self.assertFalse(result.passed)
        self.assertTrue(any("no ZN in the prediction" in r for r in result.reasons))

    def test_two_metals_are_ambiguous_not_guessed(self):
        with self.assertRaises(PDBError) as caught:
            self._design(extra_metal=True)
        self.assertIn("no way to tell which site", str(caught.exception))

    def test_the_metal_enters_the_clash_check(self):
        cs, d = self._design()
        self.assertIn("ZN2:ZN", d.ligand_atoms)

    def test_no_metal_theozyme_is_unaffected(self):
        cs = examples.cysteine_hydrolase()
        self.assertIsNone(cs.metal)
        self.assertEqual(cs.coordination_number, 0)
        designs = DryRunBackbone(seed=1, backbones=4).run(cs)
        for r in screen_all(designs, cs, product_margin=9.0):
            self.assertIsNone(r.metal_coordination)

    def test_dry_run_exercises_the_check(self):
        cs = self._cs()
        designs = DryRunBackbone(seed=3, backbones=8).run(cs)
        results = screen_all(designs, cs, product_margin=9.0)
        self.assertTrue(all(d.predicted_metal is not None for d in designs))
        self.assertTrue(any(r.metal_coordination for r in results))

    def test_bundle_documents_the_metal(self):
        cs = self._cs()
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_bundle(cs, tmp, JobSpec(slurm=False))
            with open(os.path.join(tmp, "README.md")) as fh:
                readme = fh.read()
            with open(os.path.join(tmp, "screen.py")) as fh:
                screen_src = fh.read()
        self.assertEqual(manifest["success"]["metal_coordination"], [1.7, 2.6])
        self.assertEqual(manifest["success"]["coordination_number"], 3)
        self.assertIn("## The metal", readme)
        self.assertIn("metal_resname", screen_src)

    def test_bundle_without_a_metal_omits_the_section(self):
        cs = examples.cysteine_hydrolase()
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_bundle(cs, tmp, JobSpec(slurm=False))
            with open(os.path.join(tmp, "README.md")) as fh:
                readme = fh.read()
        self.assertEqual(manifest["success"]["metal_coordination"], [])
        self.assertNotIn("## The metal", readme)


class TestYamlEmitter(unittest.TestCase):
    def test_empty_collections_are_not_quoted_strings(self):
        from rxn2backbone.bundle import _yaml

        self.assertEqual(_yaml({"a": [], "b": {}}), "a: []\nb: {}")

    def test_a_literal_bracket_string_stays_quoted(self):
        # Otherwise an empty list and the string "[]" would be indistinguishable.
        from rxn2backbone.bundle import _yaml

        self.assertEqual(_yaml({"a": "[]"}), 'a: "[]"')

    def test_no_dipole_groups_reads_as_an_empty_list(self):
        cs = examples.zinc_hydrolase(general_base=True)
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(cs, tmp, JobSpec(slurm=False))
            with open(os.path.join(tmp, "config", "job.yaml")) as fh:
                yaml_text = fh.read()
        self.assertIn("dipole_groups: []", yaml_text)
        self.assertNotIn('dipole_groups: "[]"', yaml_text)


class TestCLIBundle(unittest.TestCase):
    def test_bundle_subcommand(self):
        from rxn2backbone import cli

        with tempfile.TemporaryDirectory() as tmp:
            code = cli.main(
                ["bundle", "zinc_hydrolase", "--outdir", tmp,
                 "--backbones", "4", "--no-slurm", "--env", "module load cuda"]
            )
            self.assertEqual(code, 0)
            self.assertTrue(os.path.exists(os.path.join(tmp, "manifest.json")))


class TestDipoleGroups(unittest.TestCase):
    """A dipole group's backbone is the functional element, so it is measured."""

    POSITIONS = [("A", 1), ("A", 2), ("A", 3), ("A", 4), ("A", 5)]

    def _cs(self):
        return examples.cysteine_hydrolase()

    def _pair(self, dipole_shift=0.0, sidechain_shift=0.0):
        """Design and prediction over the full five-group constellation."""
        residues = ("CYS", "HIS", "ASN", "GLN", "GLY")
        # The dipole group is N/CA/C only: no sidechain to fall back on, which
        # is exactly why it was invisible to screening before.
        design = [
            r for r in _triad(residues=residues)
            if not (r[3] == "GLY" and r[2] not in ("N", "CA", "C"))
        ]
        moved = []
        for r in design:
            dx = 0.0
            if r[3] == "GLY":
                dx = dipole_shift
            elif r[2] not in ("N", "CA", "C"):
                dx = sidechain_shift
            moved.append(
                (r[0], r[1], r[2], r[3], r[4], r[5],
                 (r[6][0] + dx, r[6][1], r[6][2]), r[7])
            )
        return _pdb(design), _pdb(moved)

    def test_expected_residues_includes_the_dipole_group(self):
        cs = self._cs()
        self.assertEqual(expected_residues(cs), ["CYS", "HIS", "ASN", "GLN", "GLY"])
        self.assertEqual(dipole_flags(cs), [False, False, False, False, True])

    def test_split_positions_picks_the_dipole_by_motif_order(self):
        cs = self._cs()
        self.assertEqual(split_positions(cs, self.POSITIONS), [("A", 5)])

    def test_split_positions_rejects_a_short_list(self):
        with self.assertRaises(PDBError):
            split_positions(self._cs(), self.POSITIONS[:4])

    def test_dipole_backbone_is_measured_not_fitted_on(self):
        cs = self._cs()
        design, prediction = self._pair()
        d = design_from_pdbs(
            design_id="dip",
            mechanism_id=cs.mechanism_id,
            design_pdb=design,
            prediction_pdb=prediction,
            catalytic_positions=self.POSITIONS,
            dipole_positions=split_positions(cs, self.POSITIONS),
        )
        # The Gly N/CA/C are measured...
        for name in ("N", "CA", "C"):
            self.assertIn(f"A5:{name}", d.catalytic_atoms)
            self.assertNotIn(f"A5:{name}", d.catalytic_backbone)
        # ...and the sidechain-bearing residues' backbones are what we fit on.
        self.assertIn("A1:CA", d.catalytic_backbone)
        self.assertEqual(len(d.catalytic_backbone), 12)  # 4 residues x N/CA/C

    def test_displaced_oxyanion_hole_now_fails(self):
        """The gap this closes: before, this design scored as perfect."""
        cs = self._cs()
        design, prediction = self._pair(dipole_shift=4.0)
        kwargs = dict(
            design_id="dip2",
            mechanism_id=cs.mechanism_id,
            design_pdb=design,
            prediction_pdb=prediction,
            catalytic_positions=self.POSITIONS,
        )
        margin = cs.product_margin_min + 1.0

        unchecked = design_from_pdbs(**kwargs)
        checked = design_from_pdbs(
            **kwargs, dipole_positions=split_positions(cs, self.POSITIONS)
        )
        # Fitting on the Gly backbone absorbs most of the error into the
        # superposition: a 4 A displacement reports as 0.80 A and passes.
        # Measuring it reports 2.62 A and fails.
        self.assertTrue(screen(unchecked, cs, product_margin=margin).passed)
        self.assertFalse(screen(checked, cs, product_margin=margin).passed)

    def test_dipole_position_must_be_a_catalytic_position(self):
        cs = self._cs()
        design, prediction = self._pair()
        with self.assertRaises(PDBError) as caught:
            design_from_pdbs(
                design_id="dip3",
                mechanism_id=cs.mechanism_id,
                design_pdb=design,
                prediction_pdb=prediction,
                catalytic_positions=self.POSITIONS[:4],
                dipole_positions=[("A", 5)],
            )
        self.assertIn("not among the catalytic positions", str(caught.exception))

    def test_all_dipole_motif_has_nothing_left_to_fit_on(self):
        cs = self._cs()
        design, prediction = self._pair()
        with self.assertRaises(PDBError) as caught:
            design_from_pdbs(
                design_id="dip4",
                mechanism_id=cs.mechanism_id,
                design_pdb=design,
                prediction_pdb=prediction,
                catalytic_positions=self.POSITIONS,
                dipole_positions=self.POSITIONS,
            )
        self.assertIn("measured, not fitted on", str(caught.exception))

    def test_bundle_names_the_dipole_group(self):
        cs = self._cs()
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_bundle(cs, tmp, JobSpec(slurm=False))
            with open(os.path.join(tmp, "README.md")) as fh:
                readme = fh.read()
        self.assertEqual(manifest["motif"]["dipole_groups"], ["GLY"])
        self.assertIn("GLY", manifest["motif"]["expected_residues"])
        self.assertIn("dipole group", readme)

    def test_bundle_without_dipole_groups_says_so(self):
        cs = examples.zinc_hydrolase(general_base=True)
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_bundle(cs, tmp, JobSpec(slurm=False))
            with open(os.path.join(tmp, "README.md")) as fh:
                readme = fh.read()
        self.assertEqual(manifest["motif"]["dipole_groups"], [])
        self.assertIn("no dipole groups", readme)


# --------------------------------------------------------------------------
# Stage 01: reading what the quantum chemistry program produced
# --------------------------------------------------------------------------

# Layout copied from real ORCA 6.0 output (cclib's regression corpus), with a
# small molecule and a genuine imaginary mode substituted in.
ORCA6_TS = """
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     -1.415253    0.230222    0.000000
  O      1.415253   -0.230222    0.000000
  O     -0.495133    1.314461    0.000000
  H      0.495133   -1.314461    0.000000

-------------
DIPOLE MOMENT
-------------

Method             : SCF
                                X                 Y                 Z
Electronic contribution:     -0.100000000      -0.000000000      -0.000000000
Nuclear contribution   :      0.000000000       0.000000000       0.000000000
                        -----------------------------------------
Total Dipole Moment    :      1.500000000       0.500000000       0.000000000
                        -----------------------------------------
Magnitude (a.u.)       :      1.581138830

FINAL SINGLE POINT ENERGY      -382.000000000000

-----------------------
VIBRATIONAL FREQUENCIES
-----------------------

Scaling factor for frequencies =  1.000000000  (already applied!)
Point group:  C1
                             Irrep
     0:       0.00 cm**-1    1-A
     1:       0.00 cm**-1    2-A
     2:       0.00 cm**-1    3-A
     3:       0.00 cm**-1    4-A
     4:       0.00 cm**-1    5-A
     5:       0.00 cm**-1    6-A
     6:    -512.34 cm**-1    7-A   ***imaginary mode***
     7:     877.06 cm**-1    8-A
     8:    1150.56 cm**-1    9-A
    9:     1779.77 cm**-1   10-A
    10:    2264.46 cm**-1   11-A
    11:    3301.31 cm**-1   12-A

-----------
NORMAL MODES
-----------
"""

# Same content in the ORCA 2 layout: no scaling factor, point group or Irrep.
ORCA2_TS = (
    ORCA6_TS.replace("Scaling factor for frequencies =  1.000000000  (already applied!)\n", "")
    .replace("Point group:  C1\n", "")
    .replace("                             Irrep\n", "")
)

ORCA6_REACTANT = ORCA6_TS.replace(
    "FINAL SINGLE POINT ENERGY      -382.000000000000",
    "FINAL SINGLE POINT ENERGY      -382.040000000000",
).replace(
    "Total Dipole Moment    :      1.500000000       0.500000000       0.000000000",
    "Total Dipole Moment    :      0.500000000       0.100000000       0.000000000",
).replace("     6:    -512.34 cm**-1    7-A   ***imaginary mode***",
          "     6:     512.34 cm**-1    7-A")

ORCA_IRC = """
                    *** THE IRC HAS CONVERGED ***
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C      0.000000    0.000000    0.000000
"""


class TestOrcaParser(unittest.TestCase):
    def _write(self, tmp, name, text):
        path = os.path.join(tmp, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path

    def test_geometry_frequencies_energy_dipole(self):
        r = parse_orca(ORCA6_TS)
        self.assertEqual(len(r.geometry), 4)
        self.assertEqual(r.geometry[0][0], "C")
        self.assertAlmostEqual(r.geometry[0][1][0], -1.415253)
        self.assertEqual(len(r.frequencies), 12)
        self.assertEqual(r.imaginary_modes, 1)
        self.assertAlmostEqual(r.energy, -382.0)
        # Dipole is reported in a.u. and converted to Debye.
        self.assertAlmostEqual(r.dipole[0], 1.5 * 2.541746473, places=6)

    def test_older_orca_layout_parses_identically(self):
        new, old = parse_orca(ORCA6_TS), parse_orca(ORCA2_TS)
        self.assertEqual(new.frequencies, old.frequencies)
        self.assertEqual(new.imaginary_modes, old.imaginary_modes)

    def test_near_zero_modes_are_not_counted_as_imaginary(self):
        # The six rigid-body modes print as 0.00, sometimes as tiny negatives.
        r = parse_orca(ORCA6_TS.replace("     0:       0.00 cm**-1", "     0:      -0.31 cm**-1"))
        self.assertEqual(r.imaginary_modes, 1)

    def test_two_imaginary_modes_are_not_one(self):
        r = parse_orca(ORCA6_TS.replace("     7:     877.06 cm**-1", "     7:    -220.10 cm**-1"))
        self.assertEqual(r.imaginary_modes, 2)

    def test_a_file_that_is_not_orca_output_is_refused(self):
        with self.assertRaises(OrcaParseError):
            parse_orca("Gaussian 16 output\n Normal termination\n")

    def test_the_last_geometry_wins(self):
        # An optimization prints one block per cycle; the final one is the
        # stationary point.
        two = ORCA6_TS + ORCA6_TS.replace("-1.415253    0.230222", "-9.999999    0.230222")
        self.assertAlmostEqual(parse_orca(two).geometry[0][1][0], -9.999999)

    def test_ts_record_needs_both_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts = self._write(tmp, "ts.out", ORCA6_TS)
            reactant = self._write(tmp, "r.out", ORCA6_REACTANT)
            record = ts_record_from_orca(
                mechanism_id="m", step_index=0, rate_determining=True,
                ts_path=ts, reactant_path=reactant,
            )
        self.assertEqual(record.imaginary_modes, 1)
        # Barrier is TS minus reactant, in kcal/mol: 0.04 Eh.
        self.assertAlmostEqual(record.barrier, 0.04 * 627.5094740631, places=4)
        # delta_mu is the change in dipole, which is what dipole groups target.
        self.assertAlmostEqual(record.delta_mu[0], 1.0 * 2.541746473, places=6)

    def test_without_an_irc_the_record_will_not_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts = self._write(tmp, "ts.out", ORCA6_TS)
            reactant = self._write(tmp, "r.out", ORCA6_REACTANT)
            record = ts_record_from_orca(
                mechanism_id="m", step_index=0, rate_determining=True,
                ts_path=ts, reactant_path=reactant,
            )
            self.assertFalse(record.irc_verified)
            with self.assertRaises(ValueError):
                record.validate()

            irc = self._write(tmp, "irc.out", ORCA_IRC)
            verified = ts_record_from_orca(
                mechanism_id="m", step_index=0, rate_determining=True,
                ts_path=ts, reactant_path=reactant, irc_path=irc,
            )
        self.assertTrue(verified.irc_verified)
        verified.validate()

    def test_a_minimum_is_refused_as_a_transition_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts = self._write(tmp, "min.out", ORCA6_REACTANT)
            reactant = self._write(tmp, "r.out", ORCA6_REACTANT)
            record = ts_record_from_orca(
                mechanism_id="m", step_index=0, rate_determining=True,
                ts_path=ts, reactant_path=reactant,
            )
        self.assertEqual(record.imaginary_modes, 0)
        with self.assertRaises(ValueError):
            record.validate()

    def test_missing_frequency_block_is_named(self):
        no_freq = ORCA6_TS.split("VIBRATIONAL FREQUENCIES")[0]
        with tempfile.TemporaryDirectory() as tmp:
            ts = self._write(tmp, "ts.out", no_freq)
            reactant = self._write(tmp, "r.out", ORCA6_REACTANT)
            with self.assertRaises(OrcaParseError) as caught:
                ts_record_from_orca(
                    mechanism_id="m", step_index=0, rate_determining=True,
                    ts_path=ts, reactant_path=reactant,
                )
        self.assertIn("frequency calculation", str(caught.exception))

    def test_adapter_parses_without_orca_on_path(self):
        from rxn2backbone.adapters import ExternalSaddlePoint

        mechanism = enumerate_mechanisms(
            Reaction("CC(=O)OCC>>CC(=O)O.CCO", reaction_class="ester_hydrolysis")
        )[0]
        with tempfile.TemporaryDirectory() as tmp:
            ts = self._write(tmp, "ts.out", ORCA6_TS)
            reactant = self._write(tmp, "r.out", ORCA6_REACTANT)
            adapter = ExternalSaddlePoint(reactant_output=reactant)
            record = adapter.parse(mechanism, 0, ts)
        self.assertEqual(record.mechanism_id, mechanism.id)
        self.assertEqual(record.imaginary_modes, 1)

    def test_reactant_is_required_for_a_difference(self):
        from rxn2backbone.adapters import ExternalSaddlePoint

        mechanism = enumerate_mechanisms(
            Reaction("CC(=O)OCC>>CC(=O)O.CCO", reaction_class="ester_hydrolysis")
        )[0]
        with tempfile.TemporaryDirectory() as tmp:
            ts = self._write(tmp, "ts.out", ORCA6_TS)
            with self.assertRaises(OrcaParseError):
                ExternalSaddlePoint().parse(mechanism, 0, ts)


# --------------------------------------------------------------------------
# Stage 04: recovering the catalytic positions from RFdiffusion2's own record
# --------------------------------------------------------------------------


class TestTrb(unittest.TestCase):
    """Keys and semantics taken from rf_diffusion/contigs.py::get_mappings()."""

    def _trb(self, *, groups=5, chain="A", start=40, **extra):
        trb = {
            "con_ref_pdb_idx": [("A", i) for i in range(1, groups + 1)],
            "con_hal_pdb_idx": [(chain, start + 7 * i) for i in range(groups)],
        }
        trb.update(extra)
        return trb

    def _write_trb(self, tmp, name, trb):
        import pickle

        path = os.path.join(tmp, name)
        with open(path, "wb") as fh:
            pickle.dump(trb, fh)
        return path

    def test_positions_come_back_in_motif_order(self):
        cs = examples.cysteine_hydrolase()
        positions = positions_from_trb(self._trb(groups=len(cs.groups)), cs)
        self.assertEqual(len(positions), len(cs.groups))
        self.assertEqual(positions[0], ("A", 40))
        self.assertEqual(positions[-1], ("A", 40 + 7 * (len(cs.groups) - 1)))

    def test_shuffled_reference_order_is_still_motif_order(self):
        # The mapping is ordered by reference residue number, because
        # write_motif_pdb() numbers group i as residue i+1.
        cs = examples.cysteine_hydrolase()
        n = len(cs.groups)
        trb = {
            "con_ref_pdb_idx": [("A", i) for i in reversed(range(1, n + 1))],
            "con_hal_pdb_idx": [("A", 100 + i) for i in reversed(range(n))],
        }
        positions = positions_from_trb(trb, cs)
        self.assertEqual(positions[0], ("A", 100))

    def test_inferred_guidepost_locations_win_over_literal(self):
        # run_inference.py: with contig_as_guidepost the literal locations are
        # kept aside and con_hal_pdb_idx holds the inferred ones, which is
        # where the residues actually are.
        cs = examples.cysteine_hydrolase()
        n = len(cs.groups)
        trb = self._trb(groups=n)
        trb["con_hal_pdb_idx_literal"] = [("A", 900 + i) for i in range(n)]
        self.assertEqual(positions_from_trb(trb, cs)[0], ("A", 40))

    def test_literal_is_used_when_nothing_else_is_there(self):
        cs = examples.cysteine_hydrolase()
        n = len(cs.groups)
        trb = {
            "con_ref_pdb_idx": [("A", i) for i in range(1, n + 1)],
            "con_hal_pdb_idx_literal": [("A", 900 + i) for i in range(n)],
            "con_ref_pdb_idx_literal": [("A", i) for i in range(1, n + 1)],
        }
        self.assertEqual(positions_from_trb(trb, cs)[0], ("A", 900))

    def test_numpy_style_arrays_are_accepted(self):
        class FakeArray:
            def __init__(self, data):
                self._data = data

            def tolist(self):
                return self._data

        cs = examples.cysteine_hydrolase()
        n = len(cs.groups)
        trb = {
            "con_ref_pdb_idx": FakeArray([["A", i] for i in range(1, n + 1)]),
            "con_hal_pdb_idx": FakeArray([["A", 50 + i] for i in range(n)]),
        }
        self.assertEqual(positions_from_trb(trb, cs)[0], ("A", 50))

    def test_a_mapping_for_a_different_motif_is_refused(self):
        cs = examples.cysteine_hydrolase()
        with self.assertRaises(TrbError) as caught:
            positions_from_trb(self._trb(groups=2), cs)
        self.assertIn("different motif", str(caught.exception))

    def test_unequal_lists_are_refused(self):
        cs = examples.cysteine_hydrolase()
        trb = self._trb(groups=len(cs.groups))
        trb["con_hal_pdb_idx"] = trb["con_hal_pdb_idx"][:-1]
        with self.assertRaises(TrbError):
            positions_from_trb(trb, cs)

    def test_a_run_with_no_contig_map_says_so(self):
        cs = examples.cysteine_hydrolase()
        with self.assertRaises(TrbError) as caught:
            positions_from_trb({"config": {}, "device": "CPU"}, cs)
        self.assertIn("no motif to map", str(caught.exception))

    def test_not_a_dict_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            import pickle

            path = os.path.join(tmp, "bad.trb")
            with open(path, "wb") as fh:
                pickle.dump([1, 2, 3], fh)
            with self.assertRaises(TrbError) as caught:
                read_trb(path)
        self.assertIn("expected a dict", str(caught.exception))

    def test_a_directory_of_designs_writes_the_positions_file(self):
        cs = examples.cysteine_hydrolase()
        n = len(cs.groups)
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(3):
                self._write_trb(tmp, f"design_{i:04d}.trb",
                                self._trb(groups=n, start=40 + 100 * i))
            # One design whose mapping is for a different motif.
            self._write_trb(tmp, "design_0009.trb", self._trb(groups=2))
            out = os.path.join(tmp, "catalytic_positions.json")
            count, problems = write_positions_file(tmp, cs, out)
            with open(out) as fh:
                written = json.load(fh)
        self.assertEqual(count, 3)
        self.assertEqual(list(problems), ["design_0009"])
        self.assertEqual(len(written["design_0000"]), n)
        # JSON round-trips to the [[chain, resseq], ...] shape screen.py wants.
        self.assertEqual(written["design_0000"][0], ["A", 40])

    def test_an_empty_directory_names_the_likely_cause(self):
        cs = examples.cysteine_hydrolase()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TrbError) as caught:
                write_positions_file(tmp, cs, os.path.join(tmp, "p.json"))
        self.assertIn("write_trb", str(caught.exception))

    def test_cli_positions_subcommand(self):
        from rxn2backbone import cli

        cs = examples.zinc_hydrolase(general_base=True)
        with tempfile.TemporaryDirectory() as tmp:
            self._write_trb(tmp, "design_0001.trb", self._trb(groups=len(cs.groups)))
            out = os.path.join(tmp, "positions.json")
            code = cli.main(
                ["positions", "--trb-dir", tmp, "--example", "zinc_hydrolase",
                 "--out", out]
            )
            self.assertEqual(code, 0)
            with open(out) as fh:
                self.assertEqual(len(json.load(fh)["design_0001"]), len(cs.groups))


class TestCovalentLinks(unittest.TestCase):
    """A covalent mechanism needs the bond declared, not just the distance."""

    def test_a_covalent_link_must_name_a_real_ligand_atom(self):
        cs = examples.cysteine_hydrolase()
        cs.groups[0].covalent_to = "NOPE"
        with self.assertRaises(ValueError) as caught:
            cs.validate()
        self.assertIn("the ligand does not have", str(caught.exception))

    def test_a_covalent_link_to_a_real_atom_validates(self):
        cs = examples.cysteine_hydrolase()
        cs.groups[0].covalent_to = cs.ligand.atoms[0].name
        cs.validate()
        links = to_scaffolder_input(cs)["motif"]["covalent_links"]
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["ligand_atom"], cs.ligand.atoms[0].name)

    def test_only_the_nucleophile_can_be_covalently_bonded(self):
        from rxn2backbone.types import ConstraintAtom, Group

        with self.assertRaises(ValueError) as caught:
            Group(
                residue="HIS",
                atoms=[ConstraintAtom("NE2", (0.0, 0.0, 0.0), 1.0)],
                role=Role.BASE,
                pka_target=7.0,
                covalent_to="C1",
            )
        self.assertIn("is the nucleophile", str(caught.exception))

    def test_no_links_by_default(self):
        cs = examples.cysteine_hydrolase()
        self.assertEqual(to_scaffolder_input(cs)["motif"]["covalent_links"], [])

    def test_covalent_pairs_is_by_name_not_index(self):
        cs = self._bonded(1.36)
        self.assertEqual(set(cs.covalent_pairs), {("SG", "C1")})

    def test_the_worked_transition_state_is_accepted(self):
        """Guards the ceiling: at a saddle point the bond is half made.

        The cysteine triad's Cys SG sits 2.03 A from the carbonyl carbon. A
        window sized for a completed C-S bond would reject it, which would
        mean rejecting the geometry the pipeline exists to design against.
        """
        from rxn2backbone.linalg import distance

        cs = examples.cysteine_hydrolase()
        tip = cs.groups[0].atoms[0]
        partner = min(cs.ligand.atoms, key=lambda a: distance(a.xyz, tip.xyz))
        self.assertAlmostEqual(distance(partner.xyz, tip.xyz), 2.03, places=2)
        cs.groups[0].covalent_to = partner.name
        cs.validate()

    def test_a_bond_that_is_too_long_is_refused(self):
        cs = self._bonded(3.4)
        with self.assertRaises(ValueError) as caught:
            cs.validate()
        self.assertIn("not a bond", str(caught.exception))

    def test_a_bond_that_is_too_short_is_refused(self):
        cs = self._bonded(0.7)
        with self.assertRaises(ValueError) as caught:
            cs.validate()
        self.assertIn("atom clash", str(caught.exception))

    # -- the clash check ---------------------------------------------------

    BOND = 1.36          # a formed acyl-enzyme C-O, well under the 1.5 A cutoff
    POSITIONS = [("A", n) for n in range(1, 6)]

    def _bonded(self, length):
        """A cysteine triad whose Cys SG is `length` from ligand atom C1."""
        import dataclasses

        base = examples.cysteine_hydrolase()
        g0 = base.groups[0]
        tip = dataclasses.replace(g0.atoms[0], xyz=(0.0, 0.0, 0.0))
        groups = [
            dataclasses.replace(
                g0,
                atoms=[tip] + list(g0.atoms[1:]),
                covalent_to=base.ligand.atoms[0].name,
            )
        ] + base.groups[1:]
        atoms = [dataclasses.replace(base.ligand.atoms[0], xyz=(length, 0.0, 0.0))]
        atoms += base.ligand.atoms[1:]
        return dataclasses.replace(
            base, groups=groups, ligand=dataclasses.replace(base.ligand, atoms=atoms)
        )

    def _design(self):
        """A prediction whose Cys SG is bonded to the ligand carbonyl."""
        sidechains = [
            ("CYS", (0.0, 0.0, 0.0), ("SG", "S")),
            ("HIS", (6.0, 0.0, 0.0), ("NE2", "N")),
            ("ASN", (12.0, 0.0, 0.0), ("OD1", "O")),
            ("GLN", (18.0, 0.0, 0.0), ("NE2", "N")),
            ("GLY", (24.0, 0.0, 0.0), ("O", "O")),
        ]
        rows, serial = [], 0
        for n, (res, (sx, sy, sz), (name, element)) in enumerate(sidechains, start=1):
            serial += 1
            rows.append(("ATOM", serial, name, res, "A", n, (sx, sy, sz), element))
            for off, (nm, el) in enumerate((("N", "N"), ("CA", "C"), ("C", "C"))):
                serial += 1
                rows.append(("ATOM", serial, nm, res, "A", n,
                             (sx + 1.3 * (off - 1), sy + 0.6 * off + 3.0, sz - 1.1), el))
        ligand = [
            ("HETATM", 900, "C1", "TSA", "B", 1, (self.BOND, 0.0, 0.0), "C"),
            ("HETATM", 901, "O2", "TSA", "B", 1, (self.BOND + 1.3, 0.6, 0.0), "O"),
        ]
        return design_from_pdbs(
            design_id="cov",
            mechanism_id="covalent-triad",
            design_pdb=_pdb(rows),
            prediction_pdb=_pdb(rows + ligand),
            catalytic_positions=self.POSITIONS,
            ligand_resnames=["TSA"],
        )

    def test_an_undeclared_bond_reads_as_the_worst_clash(self):
        """Why the exemption has to exist at all."""
        d = self._design()
        result = screen(d, examples.cysteine_hydrolase(), product_margin=9.0)
        self.assertFalse(result.passed)
        self.assertAlmostEqual(result.min_ligand_distance, self.BOND, places=2)
        self.assertTrue(any("ligand clash" in r for r in result.reasons))

    def test_a_declared_bond_is_exempt(self):
        d = self._design()
        result = screen(d, self._bonded(self.BOND), product_margin=9.0)
        self.assertTrue(result.passed, result.reasons)
        # The next closest contact is measured instead of the bond.
        self.assertGreater(result.min_ligand_distance, LIGAND_CLASH_CUTOFF)

    def test_only_the_bonded_pair_is_exempt(self):
        """A buried ligand still fails; the exemption is one pair, not a pass."""
        d = self._design()
        cs = self._bonded(self.BOND)
        d.protein_atoms["A2:NE2"] = (self.BOND + 1.3, 1.1, 0.0)
        result = screen(d, cs, product_margin=9.0)
        self.assertFalse(result.passed)
        self.assertLess(result.min_ligand_distance, 1.0)

    def test_without_a_constraint_set_nothing_is_exempt(self):
        from rxn2backbone.filters import min_ligand_distance

        d = self._design()
        self.assertAlmostEqual(min_ligand_distance(d), self.BOND, places=2)
        self.assertAlmostEqual(
            min_ligand_distance(d, examples.cysteine_hydrolase()), self.BOND, places=2
        )


class TestFakeOutput(unittest.TestCase):
    """The fabricator: exercises steps 4 and 5 with no GPU."""

    def _run(self, cs, tmp):
        """Fabricate, recover positions, screen. The whole CPU half."""
        from rxn2backbone.fake import write_fake_output
        from rxn2backbone.pdb import design_from_pdbs, split_positions
        from rxn2backbone.trb import positions_from_directory

        cases = write_fake_output(cs, tmp)
        backbones = os.path.join(tmp, "outputs", "backbones")
        predictions = os.path.join(tmp, "outputs", "predictions")
        positions, problems = positions_from_directory(backbones, cs)
        self.assertEqual(problems, {})

        designs = []
        for design_id, cat in sorted(positions.items()):
            with open(os.path.join(backbones, f"{design_id}.pdb")) as fh:
                design_pdb = fh.read()
            with open(os.path.join(predictions, f"{design_id}.pdb")) as fh:
                prediction_pdb = fh.read()
            designs.append(
                design_from_pdbs(
                    design_id=design_id,
                    mechanism_id=cs.mechanism_id,
                    design_pdb=design_pdb,
                    prediction_pdb=prediction_pdb,
                    catalytic_positions=cat,
                    dipole_positions=split_positions(cs, cat),
                    ligand_resnames=[cs.ligand.name[:3].upper()],
                    metal_resname=cs.metal.value if cs.metal else None,
                )
            )
        results = {r.design_id: r for r in screen_all(designs, cs, product_margin=9.0)}
        return cases, results

    def test_cases_are_derived_from_the_constraint_set(self):
        from rxn2backbone.fake import plan_cases

        zinc = plan_cases(examples.zinc_hydrolase(general_base=True))
        described = " ".join(c.description for c in zinc)
        self.assertIn("coordination sphere", described)
        self.assertIn("no ZN", described)
        self.assertNotIn("oxyanion", described)

        cys = plan_cases(examples.cysteine_hydrolase())
        described = " ".join(c.description for c in cys)
        self.assertIn("oxyanion hole", described)
        # No metal, so no metal cases to fabricate.
        self.assertNotIn("coordination sphere", described)
        self.assertTrue(all(c.has_metal for c in cys))

    def test_every_case_gets_a_design_a_prediction_and_a_trb(self):
        cs = examples.zinc_hydrolase(general_base=True)
        with tempfile.TemporaryDirectory() as tmp:
            from rxn2backbone.fake import write_fake_output

            cases = write_fake_output(cs, tmp)
            for case in cases:
                for sub, ext in (("backbones", ".pdb"), ("backbones", ".trb"),
                                 ("predictions", ".pdb")):
                    path = os.path.join(tmp, "outputs", sub, case.design_id + ext)
                    self.assertTrue(os.path.exists(path), f"missing {path}")

    def test_it_says_in_writing_that_it_is_fabricated(self):
        cs = examples.cysteine_hydrolase()
        with tempfile.TemporaryDirectory() as tmp:
            from rxn2backbone.fake import write_fake_output

            cases = write_fake_output(cs, tmp)
            with open(os.path.join(tmp, "outputs", "FABRICATED.md")) as fh:
                note = fh.read()
        self.assertIn("fabricated", note.lower())
        self.assertIn("No scaffolding model ran", note)
        for case in cases:
            self.assertIn(case.design_id, note)

    def test_positions_are_not_motif_numbering(self):
        """Guards an assumption: motif residue i+1 is not design residue i+1.

        A bug that carried motif numbering straight through would pass against
        1..N and fail against anything a real model chose.
        """
        cs = examples.cysteine_hydrolase()
        with tempfile.TemporaryDirectory() as tmp:
            from rxn2backbone.fake import write_fake_output
            from rxn2backbone.trb import positions_from_directory

            write_fake_output(cs, tmp)
            positions, _ = positions_from_directory(
                os.path.join(tmp, "outputs", "backbones"), cs
            )
        resseqs = [resseq for _, resseq in next(iter(positions.values()))]
        self.assertNotEqual(resseqs, list(range(1, len(cs.groups) + 1)))
        self.assertEqual(len(set(resseqs)), len(cs.groups))

    def test_the_clean_case_passes_and_the_rest_fail_for_their_own_reason(self):
        cs = examples.zinc_hydrolase(general_base=True)
        with tempfile.TemporaryDirectory() as tmp:
            cases, results = self._run(cs, tmp)

        self.assertTrue(results["design_0001"].passed, results["design_0001"].reasons)
        # The metal 3 A out of its sphere fails on coordination, not on luck.
        displaced = results["design_0003"]
        self.assertFalse(displaced.passed)
        self.assertTrue(any("coordination" in r for r in displaced.reasons))
        # A prediction with no metal is not a pass by default.
        absent = results["design_0004"]
        self.assertFalse(absent.passed)
        self.assertTrue(any("no ZN in the prediction" in r for r in absent.reasons))
        # Scattered sidechains fail on RMSD.
        scattered = results["design_0009"]
        self.assertFalse(scattered.passed)
        self.assertTrue(any("RMSD" in r for r in scattered.reasons))

    def test_the_oxyanion_hole_case_is_caught(self):
        cs = examples.cysteine_hydrolase()
        with tempfile.TemporaryDirectory() as tmp:
            _, results = self._run(cs, tmp)
        self.assertTrue(results["design_0001"].passed, results["design_0001"].reasons)
        moved = results["design_0002"]
        self.assertFalse(moved.passed)
        self.assertTrue(any("RMSD" in r for r in moved.reasons))

    def test_the_clean_case_is_not_failed_by_fabrication_artifacts(self):
        """The ligand is parked clear, so a clash means the design, not the fake."""
        for builder in (examples.cysteine_hydrolase,
                        lambda: examples.zinc_hydrolase(general_base=True)):
            cs = builder()
            with tempfile.TemporaryDirectory() as tmp:
                _, results = self._run(cs, tmp)
            clean = results["design_0001"]
            self.assertGreater(clean.min_ligand_distance, LIGAND_CLASH_CUTOFF,
                               f"{cs.theozyme_id}: {clean.reasons}")

    def test_the_tool_entry_point_runs(self):
        import importlib.util

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        spec = importlib.util.spec_from_file_location(
            "fake_stage04", os.path.join(root, "tools", "fake_stage04.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(module.main([tmp, "--example", "zinc_hydrolase"]), 0)
            self.assertTrue(
                os.path.exists(os.path.join(tmp, "outputs", "FABRICATED.md"))
            )
            # Without a bundle and without --example there is nothing to build.
            self.assertEqual(module.main([tmp]), 2)


if __name__ == "__main__":
    unittest.main()
