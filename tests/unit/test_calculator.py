import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from ase import Atoms
from ase.calculators.calculator import (
    CalculationFailed,
    StandardProfile,
    kpts2sizeandoffsets,
)
from ase.calculators.calculator import EnvironmentError as CalculatorEnvironmentError
from ase.dft.kpoints import monkhorst_pack
from ase.units import Bohr, Hartree

from sphinx_parser.calculator import SphinxDft, _kpts_to_folding
from sphinx_parser.output import SphinxLogParser

POTENTIAL_DIR = tempfile.TemporaryDirectory()
POTENTIALS = {}
for symbol in ("Al", "Fe"):
    POTENTIALS[symbol] = {
        "potential": Path(POTENTIAL_DIR.name) / f"{symbol}_GGA.atomicdata",
        "potType": "AtomPAW",
    }
    POTENTIALS[symbol]["potential"].touch()


def tearDownModule():
    POTENTIAL_DIR.cleanup()


LOG = """\
Enter Main Loop
| SCF calculation
F(1)=-1.25e+00
Convergence reached.
Species: 0\tAtom: 0\t{1,2,3}
Species: 0\tAtom: 1\t{4,5,6}
Species: 1\tAtom: 0\t{7,8,9}
| Program exited normally.
"""


def make_atoms():
    return Atoms(
        "FeAlFe", positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0]], cell=[5] * 3, pbc=True
    )


class TestCalculator(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.tmp_path = Path(self.tempdir.name)

    def test_ase_calculation_and_parameters(self):
        log_literal = repr(LOG).replace("{", "{{").replace("}", "}}")
        command = (
            f"{shlex.quote(sys.executable)} -c {shlex.quote(f'print({log_literal})')}"
        )
        atoms = make_atoms()
        atoms.calc = calc = SphinxDft(
            directory=self.tmp_path,
            command=command,
            potentials=POTENTIALS,
            eCut=30,
            input_overrides={"basis": {"eCut": 42}},
        )
        self.assertAlmostEqual(atoms.get_potential_energy(), -1.25 * Hartree)
        self.assertAlmostEqual(
            atoms.get_potential_energy(force_consistent=True), -1.25 * Hartree
        )
        np.testing.assert_allclose(
            atoms.get_forces(),
            np.array([[4, 5, 6], [1, 2, 3], [7, 8, 9]]) * Hartree / Bohr,
        )
        text = (self.tmp_path / "input.sx").read_text()
        self.assertIn("eCut = 42;", text)
        self.assertIn("kPoint", text)
        self.assertLess(text.index("scfDiag"), text.index("evalForces"))
        self.assertIn('file = "forces.sx";', text)
        self.assertEqual(calc.parameters.input_overrides, {"basis": {"eCut": 42}})

        (self.tmp_path / "sphinx.log").write_text("cached")
        self.assertAlmostEqual(atoms.get_potential_energy(), -1.25 * Hartree)
        calc.set(input_overrides=None, eCut=35)
        self.assertAlmostEqual(atoms.get_potential_energy(), -1.25 * Hartree)
        self.assertIn("eCut = 35;", (self.tmp_path / "input.sx").read_text())
        (self.tmp_path / "sphinx.log").write_text("cached")
        atoms.positions[0, 0] += 0.1
        self.assertAlmostEqual(atoms.get_potential_energy(), -1.25 * Hartree)
        self.assertIn(
            "Program exited normally.", (self.tmp_path / "sphinx.log").read_text()
        )

    def test_read_real_log(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "static/v_3_1/Al_nonmag_static/sphinx.log"
        )
        (self.tmp_path / "sphinx.log").write_text(path.read_text())
        atoms = Atoms("Al4", cell=[5] * 3, pbc=True)
        calc = SphinxDft(directory=self.tmp_path)
        calc.atoms = atoms
        parser = SphinxLogParser.load_from_path(path)
        calc.read_results()
        self.assertAlmostEqual(
            calc.results["energy"], parser.get_energy_free()[-1][-1] * Hartree
        )
        np.testing.assert_allclose(
            calc.results["forces"], parser.get_forces()[-1] * Hartree / Bohr
        )

    def test_read_failed_calculation(self):
        contents = [
            None,
            LOG.replace("| Program exited normally.", ""),
            LOG.replace(
                "Convergence reached.", "WARNING: Maximum number of steps exceeded"
            ),
            LOG.replace("F(1)=-1.25e+00", ""),
            LOG.replace("Convergence reached.", "F(2)=nan\nConvergence reached."),
            "\n".join(
                line for line in LOG.splitlines() if not line.startswith("Species:")
            ),
            LOG.replace("Species: 1\tAtom: 0\t{7,8,9}", ""),
        ]
        for content in contents:
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp:
                if content is not None:
                    (Path(tmp) / "sphinx.log").write_text(content)
                calc = SphinxDft(directory=tmp)
                calc.atoms = make_atoms()
                calc.results = {"energy": 123}
                with self.assertRaises(CalculationFailed):
                    calc.read_results()
                self.assertFalse(calc.results)

    def test_parser_permutation_with_multiple_force_steps(self):
        forces = "\n".join(
            line for line in LOG.splitlines() if line.startswith("Species:")
        )
        parser = SphinxLogParser(
            LOG.replace(
                "| Program exited normally.", forces + "\n| Program exited normally."
            ),
            index_permutation=np.array([1, 0, 2]),
        )
        self.assertEqual(parser.get_forces().shape, (2, 3, 3))
        np.testing.assert_array_equal(parser.get_forces()[-1, 0], [4, 5, 6])

    def test_reject_overrides_that_change_atoms(self):
        for overrides in [{"structure": {}}, {"pawPot": {}}]:
            with self.subTest(overrides=overrides):
                calc = SphinxDft(
                    directory=self.tmp_path,
                    potentials=POTENTIALS,
                    input_overrides=overrides,
                )
                with self.assertRaises(ValueError):
                    calc.write_input(make_atoms())

    def test_command_and_profile(self):
        self.assertEqual(SphinxDft().profile.command, "sphinx")
        self.assertEqual(SphinxDft(command="sx -v").profile.command, "sx -v")
        profile = StandardProfile(command="mpirun -n 2 sphinx")
        self.assertIs(SphinxDft(profile=profile).profile, profile)
        with self.assertRaises(ValueError):
            SphinxDft(command="sphinx", profile=profile)

    def test_allow_sphinx_geometry_optimization(self):
        calc = SphinxDft(
            directory=self.tmp_path,
            potentials=POTENTIALS,
            input_overrides={"main": {"scfDiag": None, "linQN": {"maxSteps": 5}}},
        )
        calc.write_input(make_atoms())
        text = (self.tmp_path / "input.sx").read_text()
        self.assertIn("linQN", text)
        self.assertNotIn("scfDiag", text)
        self.assertLess(text.index("linQN"), text.index("evalForces"))

    def test_overrides_merge_into_groups(self):
        calc = SphinxDft(
            directory=self.tmp_path,
            potentials=POTENTIALS,
            input_overrides={
                "main": {"scfDiag": {"rhoMixing": 0.5, "blockCCG": None}},
                "PAWHamiltonian": {"ekt": 0.1},
            },
        )
        calc.write_input(make_atoms())
        text = (self.tmp_path / "input.sx").read_text()
        self.assertIn("rhoMixing = 0.5;", text)
        self.assertIn("maxSteps = 30;", text)
        self.assertNotIn("blockCCG", text)
        self.assertIn("ekt = 0.1;", text)
        self.assertIn("xc = 1;", text)
        self.assertEqual(
            calc.parameters.input_overrides["main"]["scfDiag"]["blockCCG"], None
        )

    def test_kpts_match_ase_mesh(self):
        def sorted_mod1(k):
            k = np.round(np.mod(k, 1.0), 10) % 1.0
            return k[np.lexsort(k.T)]

        atoms = make_atoms()
        for kpts in [
            (4, 4, 4),
            (3, 3, 3),
            (2, 3, 1),
            {"size": (4, 4, 4), "gamma": True},
            {"size": (3, 2, 1), "gamma": False},
            {"density": 2.0},
        ]:
            with self.subTest(kpts=kpts):
                coords, folding = _kpts_to_folding(kpts, atoms)
                grid = np.indices(folding).reshape(3, -1).T
                sphinx_k = (np.asarray(coords) + grid) / folding
                spec = kpts if isinstance(kpts, dict) else {"size": kpts}
                size, offsets = kpts2sizeandoffsets(atoms=atoms, **spec)
                ase_k = monkhorst_pack(size) + offsets
                np.testing.assert_allclose(sorted_mod1(sphinx_k), sorted_mod1(ase_k))

    def test_kpts_written(self):
        calc = SphinxDft(directory=self.tmp_path, potentials=POTENTIALS, kpts=(4, 4, 4))
        calc.write_input(make_atoms())
        text = (self.tmp_path / "input.sx").read_text()
        self.assertIn("folding = [4, 4, 4];", text)
        self.assertIn("coords = [0.5, 0.5, 0.5];", text)
        self.assertIn("relative = true;", text)
        for kwargs in [
            {"kpts": (4, 4, 4), "k_point_coords": [0, 0, 0]},
            {"kpts": (4, 4)},
            {"kpts": (4.0, 4.0, 4.0)},
            {"kpts": (0, 4, 4)},
        ]:
            with self.subTest(kwargs=kwargs):
                calc = SphinxDft(
                    directory=self.tmp_path, potentials=POTENTIALS, **kwargs
                )
                with self.assertRaises(ValueError):
                    calc.write_input(make_atoms())

    def test_potential_template_and_missing_files(self):
        template = str(Path(POTENTIAL_DIR.name) / "{element}_GGA.atomicdata")
        calc = SphinxDft(directory=self.tmp_path, potentials=template)
        calc.write_input(make_atoms())
        text = (self.tmp_path / "input.sx").read_text()
        for symbol in ("Al", "Fe"):
            self.assertIn(str(POTENTIALS[symbol]["potential"]), text)
        (self.tmp_path / "input.sx").unlink()
        for potentials in [
            {"Fe": POTENTIALS["Fe"], "Al": "/does/not/exist"},
            str(Path(POTENTIAL_DIR.name) / "{element}.missing"),
        ]:
            with self.subTest(potentials=potentials):
                calc = SphinxDft(directory=self.tmp_path, potentials=potentials)
                with self.assertRaisesRegex(FileNotFoundError, "Al"):
                    calc.write_input(make_atoms())
                self.assertFalse((self.tmp_path / "input.sx").exists())

    def test_reject_unknown_parameters(self):
        with self.assertRaisesRegex(TypeError, "bogus"):
            SphinxDft(bogus=1)
        calc = SphinxDft()
        with self.assertRaisesRegex(TypeError, "ecut"):
            calc.set(ecut=30)
        calc.set(eCut=30)
        self.assertEqual(calc.parameters.eCut, 30)

    def test_missing_executable(self):
        atoms = make_atoms()
        atoms.calc = SphinxDft(
            directory=self.tmp_path,
            potentials=POTENTIALS,
            command="no-such-sphinx-binary",
        )
        with self.assertRaisesRegex(
            CalculatorEnvironmentError, "no-such-sphinx-binary"
        ):
            atoms.get_potential_energy()

    def test_missing_executable_without_filename(self):
        calc = SphinxDft(profile=StandardProfile(command="no-such-sphinx-binary -v"))
        with mock.patch(
            "ase.calculators.calculator.FileIOCalculator.execute",
            side_effect=FileNotFoundError(
                2, "The system cannot find the file specified"
            ),
        ):
            with self.assertRaisesRegex(
                CalculatorEnvironmentError, "no-such-sphinx-binary"
            ):
                calc.execute()

    def test_reject_nonperiodic_atoms(self):
        atoms = make_atoms()
        atoms.pbc = [True, True, False]
        with self.assertRaisesRegex(ValueError, "periodic"):
            SphinxDft(directory=self.tmp_path, potentials=POTENTIALS).write_input(atoms)

    def test_override_force_evaluation_follows_scf(self):
        calc = SphinxDft(
            directory=self.tmp_path,
            potentials=POTENTIALS,
            input_overrides={
                "main": {"evalForces": {"file": '"custom.sx"'}, "scfDiag": {}}
            },
        )
        calc.write_input(make_atoms())
        text = (self.tmp_path / "input.sx").read_text()
        self.assertLess(text.index("scfDiag"), text.index("evalForces"))
        self.assertIn('file = "custom.sx";', text)


if __name__ == "__main__":
    unittest.main()
