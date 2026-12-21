from __future__ import annotations

from sphinx_parser.ase import get_structure_group
from sphinx_parser.input import sphinx
from sphinx_parser.potential import get_paw_from_structure


def set_base_parameters(
    structure,
    eCut: float = 25,
    xc: int = 1,
    maxSteps: int = 30,
    ekt: float = 0.2,
    k_point_coords: list | None = None,
    potentials=None,
    k_point_folding: list[int] | None = None,
) -> dict:
    """
    Set the base parameters for the sphinx input file

    Args:
        structure (ase.Atoms): ASE Atoms object
        eCut (float, optional): Plane-wave cutoff in Rydberg. Defaults to 25.
        xc (int, optional): Exchange-correlation functional. Defaults to 1.
        maxSteps (int, optional): Maximum number of steps. Defaults to 30.
        ekt (float, optional): Electronic temperature in eV. Defaults to 0.2.
        k_point_coords (list, optional): K-point coordinates. Cartesian in
            1/bohr without ``k_point_folding``, relative to the reciprocal cell
            of the folded mesh with it. Defaults to [0.5, 0.5, 0.5].
        k_point_folding (list[int], optional): Monkhorst-Pack folding. SPHInX
            then uses the k-points ``(k_point_coords + i) / k_point_folding``
            in units of the reciprocal cell vectors, so the default coords give
            a mesh without the Gamma point. Defaults to a single k-point.

    Returns:
        dict: Sphinx input dictionary
    """
    if k_point_coords is None:
        k_point_coords = [0.5, 0.5, 0.5]
    struct_group, spin_lst = get_structure_group(structure)
    spinPolarized = spin_lst is not None
    main_group = sphinx.main(
        scfDiag=sphinx.main.scfDiag(
            maxSteps=maxSteps, blockCCG=sphinx.main.scfDiag.blockCCG()
        )
    )
    pawPot_group = get_paw_from_structure(structure, potentials)
    if k_point_folding is None:
        k_point_group = sphinx.basis.kPoint(coords=k_point_coords)
    else:
        k_point_folding = [int(n) for n in k_point_folding]
        k_point_group = sphinx.basis.kPoint(coords=k_point_coords, relative=True)
    basis_group = sphinx.basis(
        eCut=eCut, kPoint=k_point_group, folding=k_point_folding
    )
    paw_group = sphinx.PAWHamiltonian(xc=xc, spinPolarized=spinPolarized, ekt=ekt)
    initial_guess_group = sphinx.initialGuess(
        waves=sphinx.initialGuess.waves(lcao=sphinx.initialGuess.waves.lcao()),
        rho=sphinx.initialGuess.rho(atomicOrbitals=True, atomicSpin=spin_lst),
    )
    input_sx = sphinx(
        pawPot=pawPot_group,
        structure=struct_group,
        main=main_group,
        basis=basis_group,
        PAWHamiltonian=paw_group,
        initialGuess=initial_guess_group,
    )
    return input_sx


def apply_minimization(
    sphinx_input: dict, mode: str = "linQN", dEnergy: float = 1.0e-6, maxSteps: int = 50
) -> dict:
    """
    Apply minimization to the sphinx input file

    Args:
        sphinx_input (dict): Sphinx input dictionary
        mode (str, optional): Minimization mode. Defaults to "linQN".
        dEnergy (float, optional): Energy tolerance. Defaults to 1.0e-6.
        maxSteps (int, optional): Maximum number of steps. Defaults to 50.

    Returns:
        dict: Sphinx input dictionary
    """
    input_sx = sphinx_input.copy()
    if "main" not in input_sx or "scfDiag" not in input_sx["main"]:
        raise ValueError("main group not found - run set_base_parameters first")
    if mode == "linQN":
        input_sx["main"] = sphinx.main(
            linQN=sphinx.main.linQN(
                dEnergy=dEnergy,
                maxSteps=maxSteps,
                bornOppenheimer=sphinx.main.linQN.bornOppenheimer(
                    scfDiag=input_sx["main"]["scfDiag"]
                ),
            )
        )
    elif mode == "QN":
        input_sx["main"] = sphinx.main(
            QN=sphinx.main.QN(
                dEnergy=dEnergy,
                maxSteps=maxSteps,
                bornOppenheimer=sphinx.main.QN.bornOppenheimer(
                    scfDiag=input_sx["main"]["scfDiag"]
                ),
            )
        )
    elif mode == "ricQN":
        input_sx["main"] = sphinx.main(
            ricQN=sphinx.main.ricQN(
                dEnergy=dEnergy,
                maxSteps=maxSteps,
                bornOppenheimer=sphinx.main.ricQN.bornOppenheimer(
                    scfDiag=input_sx["main"]["scfDiag"]
                ),
            )
        )
    elif mode == "ricTS":
        input_sx["main"] = sphinx.main(
            ricTS=sphinx.main.ricTS(
                dEnergy=dEnergy,
                maxSteps=maxSteps,
                bornOppenheimer=sphinx.main.ricTS.bornOppenheimer(
                    scfDiag=input_sx["main"]["scfDiag"]
                ),
            )
        )
    else:
        raise ValueError("mode not recognized")
    return input_sx
