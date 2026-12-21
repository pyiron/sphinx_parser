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
    resolved = resolve_potentials(chemical_symbols, potentials)
    return sphinx.pawPot(
        species=[
            sphinx.pawPot.species(
                potential=entry["potential"], potType=entry["potType"], element=el
            )
            for el, entry in resolved.items()
        ]
    )


def resolve_potentials(chemical_symbols: list[str], potentials=None) -> dict:
    """
    Choose the PAW potential file and type for each element.

    Args:
        chemical_symbols (list[str]): Chemical symbols; duplicates are ignored.
        potentials (dict | str | os.PathLike | None): Where to find the
            potentials. A path containing ``{element}``, e.g.
            ``"/pots/{element}_GGA.atomicdata"``, is filled in per element. A
            dict maps an element to a path or to
            ``{"potential": path, "potType": str}``. Paths given without a
            ``potType`` are ``"AtomPAW"``. Elements not covered fall back to
            :func:`get_potential_path`.

    Returns:
        dict: ``{element: {"potential": str, "potType": str}}``
    """
    template = None
    if isinstance(potentials, (str, os.PathLike)):
        template = str(potentials)
        if "{element}" not in template:
            raise ValueError(
                f"Potential path template must contain '{{element}}': {template!r}"
            )
        potentials = None
    elif potentials is not None and not isinstance(potentials, dict):
        raise TypeError(
            f"potentials must be a dict, a path template or None, not {potentials!r}"
        )
    resolved = {}
    for element in np.unique(chemical_symbols):
        element = str(element)
        if potentials and element in potentials:
            entry = potentials[element]
        elif template is not None:
            entry = template.replace("{element}", element)
        else:
            entry = get_potential_path(element)
        if not isinstance(entry, dict):
            entry = {"potential": entry, "potType": "AtomPAW"}
        resolved[element] = {
            "potential": os.path.expanduser(str(entry["potential"])),
            "potType": entry["potType"],
        }
    return resolved


def get_potential_path(element: str) -> str:
    """
    Get the path to the JTH potential file for the given element in the
    active conda environment.

    Args:
        element (str): The element symbol.

    Returns:
        str: The path to the potential file.
    """
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix is None:
        raise FileNotFoundError(
            f"No potential given for {element} and CONDA_PREFIX is not set to "
            "look up a default; pass potentials explicitly"
        )
    path = os.path.join(prefix, "share", "sphinxdft", "jth-gga-pbe")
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
