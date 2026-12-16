import subprocess
import sys

import pytest

import cartanq


def run(code):
    """Run code in a fresh interpreter, where no other test has imported a subpackage yet."""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_import_does_not_load_qiskit():
    run("import sys, cartanq; assert not {'qiskit', 'pytket'} & set(sys.modules)")


@pytest.mark.parametrize(
    "name",
    [
        "basics.CanonicalGate",
        "synthesis.two_qubit_unitary_to_b_circuit",
        "transforms.rebase.rebase_to_sqisw",
    ],
)
def test_subpackages_are_attributes(name):
    run(f"import cartanq; assert callable(cartanq.{name})")


def test_attributes():
    assert {"basics", "pulse", "synthesis", "transforms", "utils"} <= set(dir(cartanq))
    with pytest.raises(AttributeError, match="no attribute 'nonsense'"):
        cartanq.nonsense
