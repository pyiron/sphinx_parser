import os
import re
import warnings

import numpy as np

from sphinx_parser.input import sphinx


def get_paw_from_structure(structure, potentials=None) -> dict:
    return get_paw_from_chemical_symbols(
        structure.get_chemical_symbols(), potentials=potentials
    )


def get_paw_from_chemical_symbols(chemical_symbols: list[str], potentials=None) -> dict:
    def _species(element):
        if potentials and element in potentials:
            entry = potentials[element]
            return sphinx.pawPot.species(
                potential=str(entry["potential"]),
                potType=entry["potType"],
                element=element,
            )
        return sphinx.pawPot.species(
            potential=get_potential_path(element),
            potType="AtomPAW",
            element=element,
        )

    return sphinx.pawPot(species=[_species(c) for c in np.unique(chemical_symbols)])


def get_potential_path(element: str) -> str:
    """
    Get the path to the potential file for the given element.

    Args:
        element (str): The element symbol.

    Returns:
        str: The path to the potential file.
    """
    path = os.path.join(os.environ["CONDA_PREFIX"], "share", "sphinxdft", "jth-gga-pbe")
    return os.path.join(path, f"{element}_GGA.atomicdata")


def _remove_hash_tag(text: str) -> str:
    """
    Remove all lines starting with a hash tag.

    Args:
        text (str): The text to process.

    Returns:
        str: The processed text.
    """
    result = re.sub(r"^#.*$", "", text, flags=re.MULTILINE)
    return re.sub(r"\n+", "\n", result).strip()


def _is_vasp_potential(file_content: str, min_hits: int = 2) -> bool:
    """
    Check if the file content is a VASP potential.

    Args:
        file_content (str): The content of the file.
        min_hits (int): The minimum number of expected terms.

    Returns:
        bool: True if the file content is a VASP potential.
    """
    exp_terms = ["Georg Kresse", "VASP", "PAW", "TITEL"]
    terms_404 = [term for term in exp_terms if term not in file_content]
    if len(terms_404) == 0:
        return True
    if len(exp_terms) - len(terms_404) > min_hits:
        warnings.warn(
            f"Potential file is a VASP potential, but missing terms: {terms_404}"
        )
        return True
    return False


def _is_jth_potential(file_content: str, min_hits: int = 9) -> bool:
    """
    Check if the file content is a JTH potential.

    Args:
        file_content (str): The content of the file.

    Returns:
        bool: True if the file content is a JTH potential.
    """
    exp_terms = [
        "ORBITALS",
        "ATOMIC_CHARGE",
        "OVERLAP_MATRIX",
        "INITOCC",
        "TPHI",
        "ATOMXCTYPE",
        "Ryd",
        "V_HARTREE",
        "EAION",
        "CORE_DENSITY",
        "DENVHAT_SIZE",
    ]
    terms_404 = [term for term in exp_terms if term not in file_content]
    return len(terms_404) == 0
