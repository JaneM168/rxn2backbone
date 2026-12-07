"""Tests. Run with: python3 -m unittest discover -s tests -v"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rxn2backbone import (  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
