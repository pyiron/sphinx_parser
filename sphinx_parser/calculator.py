from copy import deepcopy
from pathlib import Path
from typing import ClassVar

import numpy as np
from ase.calculators.calculator import (
    CalculationFailed,
    FileIOCalculator,
    FileIORules,
    StandardProfile,
    kpts2sizeandoffsets,
)
from ase.calculators.calculator import (
    EnvironmentError as CalculatorEnvironmentError,
)
from ase.units import Bohr, Hartree

from sphinx_parser.ase import id_spx_to_ase
from sphinx_parser.input import sphinx
from sphinx_parser.jobs import set_base_parameters
from sphinx_parser.output import SphinxLogParser
from sphinx_parser.potential import resolve_potentials
from sphinx_parser.toolkit import to_sphinx


def _merge_groups(base: dict, overrides: dict) -> dict:
    """Merge ``overrides`` into ``base`` in place.

    Nested dicts are merged key by key, other values replace the entry in
    ``base``, and ``None`` removes it.
    """
    for key, value in overrides.items():
        if value is None:
            base.pop(key, None)
        elif isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge_groups(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def _kpts_to_folding(kpts, atoms) -> tuple[list[float], list[int]]:
    """Translate an ASE ``kpts`` mesh into SPHInX k-point coords and folding.

    ASE meshes are ``monkhorst_pack(size) + offsets``; SPHInX folds the
    relative k-point ``coords`` into ``(coords + i) / size``.
    """
    if isinstance(kpts, dict):
        size, offsets = kpts2sizeandoffsets(atoms=atoms, **kpts)
    else:
        size = np.asarray(kpts)
        if size.shape != (3,) or not np.issubdtype(size.dtype, np.integer):
            raise ValueError(f"kpts must be three integers or a dict, got {kpts!r}")
        size, offsets = kpts2sizeandoffsets(size=size, atoms=atoms)
    size = np.asarray(size, dtype=int)
    if (size < 1).any():
        raise ValueError(f"k-point mesh must be positive, got {size.tolist()}")
    coords = np.mod(0.5 * (1 - size) + np.asarray(offsets) * size, 1.0)
    return [float(c) for c in coords], [int(n) for n in size]


class SphinxDft(FileIOCalculator):
    """ASE FileIOCalculator interface for the Sphinx DFT code.

    Writes a Sphinx input file, runs the Sphinx binary, and parses the
    resulting log for energy and forces. Both ``energy`` and ``free_energy``
    report the electronic free energy.

    Args:
        command (str | None): Sphinx command line. Defaults to "sphinx".
        profile (ase.calculators.calculator.StandardProfile | None): Profile
            that runs Sphinx; use instead of ``command``.
        potentials (dict | str | Path | None): PAW potentials, see
            :func:`sphinx_parser.potential.resolve_potentials`. Either a path
            template such as ``"/pots/jth/{element}_GGA.atomicdata"``, or a
            dict mapping each element to a path or to
            ``{"potential": path, "potType": "AtomPAW" | "VASP" | ...}``.
            Paths without ``potType`` are ``"AtomPAW"``. Elements not covered
            fall back to the JTH potentials of the sphinxdft conda package
            under ``$CONDA_PREFIX``. Missing files raise
            ``FileNotFoundError`` before SPHInX is started.
        eCut, xc, maxSteps, ekt, k_point_coords: Parameters forwarded to
            :func:`sphinx_parser.jobs.set_base_parameters`. ``eCut`` is in
            Rydberg and ``ekt`` is in eV. ``k_point_coords`` sets a single
            k-point.
        kpts (tuple[int, int, int] | dict | None): Monkhorst-Pack k-point mesh
            in ASE convention, e.g. ``(4, 4, 4)``, or a dict for
            :func:`ase.calculators.calculator.kpts2sizeandoffsets` such as
            ``{"size": (4, 4, 4), "gamma": True}`` or ``{"density": 3.5}``.
            Exclusive with ``k_point_coords``.
        input_overrides (dict | None): Sphinx input groups applied on top of
            the input from :func:`sphinx_parser.jobs.set_base_parameters`.
            Nested dicts are merged key by key, other values replace the
            generated entry, and ``None`` removes it, e.g.
            ``{"main": {"scfDiag": {"rhoMixing": 0.5}}}`` changes one
            setting. ``structure`` and ``pawPot`` cannot be overridden; use
            the ASE atoms and ``potentials``. The calculator adds
            ``main.evalForces`` if absent. If ``main`` runs a SPHInX geometry
            optimization, the results are those of the last ionic step and the
            ASE atoms keep their input positions.
        *args, **kwargs: Forwarded to :class:`ase.calculators.calculator.FileIOCalculator`.

    Example::

        calc = SphinxDft(
            directory="./run",
            potentials="/pots/jth-pbe-v2.0/{element}_GGA.atomicdata",
            kpts=(4, 4, 4),
        )

        calc = SphinxDft(
            directory="./run",
            potentials={
                "Fe": {"potential": Path("/pots/Fe_GGA.atomicdata"), "potType": "AtomPAW"},
                "Al": {"potential": Path("/pots/Al_VASP.POTCAR"), "potType": "VASP"},
            },
        )
    """

    implemented_properties: ClassVar = ["energy", "free_energy", "forces"]
    discard_results_on_any_change = True
    default_parameters: ClassVar = {
        "eCut": 25,
        "xc": 1,
        "maxSteps": 30,
        "ekt": 0.2,
        "k_point_coords": None,
        "kpts": None,
        "potentials": None,
        "input_overrides": None,
    }

    def __init__(self, *args, command=None, profile=None, potentials=None, **kwargs):
        if profile is None:
            profile = StandardProfile(command=command or "sphinx")
        elif command is not None:
            raise ValueError("Pass either command or profile, not both")
        super().__init__(*args, **kwargs, potentials=potentials, profile=profile)
        self.fileio_rules = FileIORules(stdout_name="sphinx.log")

    def execute(self):
        try:
            super().execute()
        except FileNotFoundError as exc:
            executable = exc.filename or getattr(self.profile, "command", None)
            raise CalculatorEnvironmentError(
                f"SPHInX executable {executable!r} not found; "
                "pass command or profile to SphinxDft"
            ) from exc

    def set(self, **kwargs):
        unknown = set(kwargs) - set(self.default_parameters) - {"parameters"}
        if unknown:
            raise TypeError(
                f"Unknown SphinxDft parameters {sorted(unknown)}; "
                f"known: {sorted(self.default_parameters)}"
            )
        return super().set(**kwargs)

    def write_input(self, atoms, properties=None, system_changes=None):
        super().write_input(atoms, properties, system_changes)
        if not atoms.pbc.all():
            raise ValueError("SPHInX requires periodic boundary conditions")
        params = dict(self.parameters)
        overrides = params.pop("input_overrides")
        kpts = params.pop("kpts")
        potentials = resolve_potentials(
            atoms.get_chemical_symbols(), params["potentials"]
        )
        missing = {
            element: entry["potential"]
            for element, entry in potentials.items()
            if not Path(entry["potential"]).is_file()
        }
        if missing:
            raise FileNotFoundError(
                f"SPHInX potential files not found: {missing}; "
                "set potentials to a dict or a path template with {element}"
            )
        params["potentials"] = potentials
        if kpts is not None:
            if params["k_point_coords"] is not None:
                raise ValueError("Pass either kpts or k_point_coords, not both")
            params["k_point_coords"], params["k_point_folding"] = _kpts_to_folding(
                kpts, atoms
            )
        input_sx = set_base_parameters(atoms, **params)
        if overrides is not None:
            if any(key.split("___")[0] in ("structure", "pawPot") for key in overrides):
                raise ValueError("Use ASE atoms and potentials to define species")
            _merge_groups(input_sx, overrides)
        input_sx["main"]["evalForces"] = input_sx["main"].pop(
            "evalForces", sphinx.main.evalForces(file="forces.sx")
        )

        cwd = self.directory
        with open(Path(cwd) / "input.sx", "w") as f:
            f.write(to_sphinx(input_sx))

    def read_results(self):
        self.results = {}
        path = Path(self.directory) / "sphinx.log"
        try:
            parser = SphinxLogParser.load_from_path(
                path, index_permutation=id_spx_to_ase(self.atoms)
            )
            if not parser.job_finished():
                raise CalculationFailed(f"SPHInX did not finish normally: {path}")
            convergence = parser.get_convergence()
            if not convergence or not convergence[-1]:
                raise CalculationFailed(f"SPHInX SCF did not converge: {path}")
            energies = parser.get_energy_free()
            forces = parser.get_forces()
            if not energies or not energies[-1] or len(forces) == 0:
                raise CalculationFailed(f"SPHInX energy or forces missing: {path}")
            energy = energies[-1][-1] * Hartree
            forces = np.asarray(forces[-1]) * Hartree / Bohr
            if forces.shape != (len(self.atoms), 3) or not (
                np.isfinite(energy) and np.isfinite(forces).all()
            ):
                raise CalculationFailed(f"Invalid SPHInX energy or forces: {path}")
        except (OSError, AssertionError, ValueError, IndexError) as exc:
            raise CalculationFailed(f"Could not read SPHInX results: {path}") from exc
        self.results = {"energy": energy, "free_energy": energy, "forces": forces}
