import unittest
from pathlib import Path

from ase.build import bulk

from sphinx_parser.jobs import apply_minimization, set_base_parameters
from sphinx_parser.toolkit import to_sphinx


class TestJobs(unittest.TestCase):
    def test_magnetic_bulk(self):
        structure = bulk("Fe", cubic=True)
        self.assertTrue("atomicSpin" in to_sphinx(set_base_parameters(structure)))
        structure = bulk("Al", cubic=True)
        self.assertFalse("atomicSpin" in to_sphinx(set_base_parameters(structure)))

    def test_potentials_forwarded(self):
        structure = bulk("Al", cubic=True)
        custom_path = Path("/custom/Al_GGA.atomicdata")
        input_sx = set_base_parameters(
            structure,
            potentials={"Al": {"potential": custom_path, "potType": "AtomPAW"}},
        )
        output = to_sphinx(input_sx)
        self.assertIn(str(custom_path), output)
        self.assertIn("AtomPAW", output)

    def test_k_point_folding(self):
        structure = bulk("Al", cubic=True)
        output = to_sphinx(set_base_parameters(structure))
        self.assertNotIn("folding", output)
        self.assertNotIn("relative", output)
        output = to_sphinx(
            set_base_parameters(
                structure, k_point_coords=[0, 0, 0], k_point_folding=(4, 4, 2)
            )
        )
        self.assertIn("folding = [4, 4, 2];", output)
        self.assertIn("coords = [0, 0, 0];", output)
        self.assertIn("relative = true;", output)

    def test_calc_minimize(self):
        structure = bulk("Fe", cubic=True)
        input_sx = set_base_parameters(structure)
        default_input_sx = to_sphinx(apply_minimization(input_sx))
        self.assertTrue("linQN" in default_input_sx)
        for term in ["ricQN", "QN", "ricTS"]:
            self.assertEqual(
                to_sphinx(apply_minimization(input_sx, mode=term)),
                default_input_sx.replace("linQN", term),
            )
        with self.assertRaises(ValueError):
            apply_minimization(input_sx, mode="not_a_valid_mode")
        input_sx.pop("main")
        with self.assertRaises(ValueError):
            apply_minimization(input_sx)


if __name__ == "__main__":
    unittest.main()
