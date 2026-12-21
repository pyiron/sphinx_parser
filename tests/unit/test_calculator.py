import shlex
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import CalculationFailed
from ase.units import Bohr, Hartree

from sphinx_parser.calculator import SphinxDft
from sphinx_parser.output import SphinxLogParser

POTENTIALS = {
    symbol: {"potential": f"/pots/{symbol}", "potType": "AtomPAW"}
    for symbol in ("Al", "Fe")
}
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


def test_ase_calculation_and_parameters(tmp_path):
    log_literal = repr(LOG).replace("{", "{{").replace("}", "}}")
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(f'print({log_literal})')}"
    atoms = make_atoms()
    atoms.calc = calc = SphinxDft(
        directory=tmp_path,
        command=command,
        potentials=POTENTIALS,
        eCut=30,
        input_overrides={"basis": {"eCut": 42}},
    )
    assert atoms.get_potential_energy() == pytest.approx(-1.25 * Hartree)
    assert atoms.get_potential_energy(force_consistent=True) == pytest.approx(
        -1.25 * Hartree
    )
    np.testing.assert_allclose(
        atoms.get_forces(), np.array([[4, 5, 6], [1, 2, 3], [7, 8, 9]]) * Hartree / Bohr
    )
    text = (tmp_path / "input.sx").read_text()
    assert "eCut = 42;" in text
    assert text.index("scfDiag") < text.index("evalForces")
    assert 'file = "forces.sx";' in text
    assert calc.parameters.input_overrides == {"basis": {"eCut": 42}}

    (tmp_path / "sphinx.log").write_text("cached")
    assert atoms.get_potential_energy() == pytest.approx(-1.25 * Hartree)
    calc.set(input_overrides=None, eCut=35)
    assert atoms.get_potential_energy() == pytest.approx(-1.25 * Hartree)
    assert "eCut = 35;" in (tmp_path / "input.sx").read_text()
    (tmp_path / "sphinx.log").write_text("cached")
    atoms.positions[0, 0] += 0.1
    assert atoms.get_potential_energy() == pytest.approx(-1.25 * Hartree)
    assert "Program exited normally." in (tmp_path / "sphinx.log").read_text()


def test_read_real_log(tmp_path):
    path = (
        Path(__file__).resolve().parents[1] / "static/v_3_1/Al_nonmag_static/sphinx.log"
    )
    (tmp_path / "sphinx.log").write_text(path.read_text())
    atoms = Atoms("Al4", cell=[5] * 3, pbc=True)
    calc = SphinxDft(directory=tmp_path)
    calc.atoms = atoms
    parser = SphinxLogParser.load_from_path(path)
    calc.read_results()
    assert calc.results["energy"] == pytest.approx(
        parser.get_energy_free()[-1][-1] * Hartree
    )
    np.testing.assert_allclose(
        calc.results["forces"], parser.get_forces()[-1] * Hartree / Bohr
    )


@pytest.mark.parametrize(
    "content",
    [
        None,
        LOG.replace("| Program exited normally.", ""),
        LOG.replace(
            "Convergence reached.", "WARNING: Maximum number of steps exceeded"
        ),
        LOG.replace("F(1)=-1.25e+00", ""),
        LOG.replace("Convergence reached.", "F(2)=nan\nConvergence reached."),
        "\n".join(line for line in LOG.splitlines() if not line.startswith("Species:")),
        LOG.replace("Species: 1\tAtom: 0\t{7,8,9}", ""),
    ],
)
def test_read_failed_calculation(tmp_path, content):
    if content is not None:
        (tmp_path / "sphinx.log").write_text(content)
    calc = SphinxDft(directory=tmp_path)
    calc.atoms = make_atoms()
    calc.results = {"energy": 123}
    with pytest.raises(CalculationFailed):
        calc.read_results()
    assert not calc.results


def test_parser_permutation_with_multiple_force_steps():
    forces = "\n".join(line for line in LOG.splitlines() if line.startswith("Species:"))
    parser = SphinxLogParser(
        LOG.replace(
            "| Program exited normally.", forces + "\n| Program exited normally."
        ),
        index_permutation=np.array([1, 0, 2]),
    )
    assert parser.get_forces().shape == (2, 3, 3)
    np.testing.assert_array_equal(parser.get_forces()[-1, 0], [4, 5, 6])


@pytest.mark.parametrize(
    "overrides",
    [{"structure": {}}, {"pawPot": {}}, {"main": {"linQN": {}}}],
)
def test_reject_overrides_that_change_atoms(tmp_path, overrides):
    calc = SphinxDft(
        directory=tmp_path, potentials=POTENTIALS, input_overrides=overrides
    )
    with pytest.raises(ValueError):
        calc.write_input(make_atoms())


def test_reject_nonperiodic_atoms(tmp_path):
    atoms = make_atoms()
    atoms.pbc = [True, True, False]
    with pytest.raises(ValueError, match="periodic"):
        SphinxDft(directory=tmp_path, potentials=POTENTIALS).write_input(atoms)


def test_override_force_evaluation_follows_scf(tmp_path):
    calc = SphinxDft(
        directory=tmp_path,
        potentials=POTENTIALS,
        input_overrides={
            "main": {"evalForces": {"file": '"custom.sx"'}, "scfDiag": {}}
        },
    )
    calc.write_input(make_atoms())
    text = (tmp_path / "input.sx").read_text()
    assert text.index("scfDiag") < text.index("evalForces")
    assert 'file = "custom.sx";' in text
