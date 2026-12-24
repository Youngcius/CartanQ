import inspect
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
        "gates.CanonicalGate",
        "synthesis.synthesize_2q_to_b",
        "transforms.rebase.rebase_to_sqisw",
    ],
)
def test_subpackages_are_attributes(name):
    run(f"import cartanq; assert callable(cartanq.{name})")


def test_top_level_has_what_all_parts_share():
    assert all(hasattr(cartanq, name) for name in cartanq.__all__)
    assert len(set(cartanq.__all__)) == len(cartanq.__all__)
    # The solver of the AshN scheme and general helpers are in their subpackages only.
    for name in ("solve_pulse", "gate_duration", "infidelity", "random_hermitian"):
        assert not hasattr(cartanq, name), name
    assert set(dir(cartanq)) == {*cartanq.__all__, "__version__"}
    assert cartanq.pulse.AshN is cartanq.AshN
    assert cartanq.pulse.ashn_pulse is cartanq.ashn_pulse
    assert cartanq.pulse.SingularTargetError is cartanq.SingularTargetError
    assert cartanq.pulse.Subscheme is cartanq.Subscheme
    assert cartanq.utils.circuit_cost is cartanq.circuit_cost
    assert cartanq.pulse.pmw_pulses is cartanq.pmw_pulses
    assert cartanq.linalg.weyl_coordinates is cartanq.weyl_coordinates


def test_top_level_has_the_gates():
    run(
        "import sys; from cartanq import AshNGate, BGate, CanonicalGate, SQiSWGate; import cartanq; "
        "assert 'qiskit' in sys.modules and cartanq.CanonicalGate is CanonicalGate; "
        "assert (AshNGate, BGate, CanonicalGate, SQiSWGate) == tuple("
        "getattr(cartanq.gates, name) for name in cartanq.gates.__all__)"
    )
    run("import cartanq; assert cartanq.CanonicalGate(0.5, 0, 0).num_qubits == 2")


def test_top_level_has_the_functions_of_synthesis_and_transforms():
    from cartanq import synthesis
    from cartanq.transforms import lowering, mapping, optimize, rebase

    for module in (synthesis, rebase, mapping, optimize, lowering):
        for name in module.__all__:
            value = getattr(module, name)
            if inspect.isfunction(value) or name == "SynthesisCost":
                assert getattr(cartanq, name) is value, name
                assert name in cartanq.__all__, name
    # The passes behind the functions are in their subpackages only.
    for name in ("OptimizeLocals", "CanopusMapping", "CXSynthesis", "GenericThreeQubitSynthesis", "AshNLowering"):
        assert not hasattr(cartanq, name), name


def test_top_level_functions_are_loaded_on_first_use():
    run(
        "import sys, cartanq; assert 'qiskit' not in sys.modules; "
        "from cartanq import optimize_locals, rebase_to_canonical, synthesize_2q_to_cx; "
        "assert 'qiskit' in sys.modules and 'pytket' not in sys.modules; "
        "assert optimize_locals is cartanq.transforms.optimize.optimize_locals; "
        "assert cartanq.map_to_target is cartanq.transforms.mapping.map_to_target"
    )


def test_star_import_has_the_subpackages():
    run("from cartanq import *; transforms.rebase.rebase_to_cx, pulse.solve_pulse, AshN, CanonicalGate")


def test_attributes():
    assert {"gates", "linalg", "pulse", "synthesis", "transforms", "utils"} <= set(dir(cartanq))
    with pytest.raises(AttributeError, match="no attribute 'nonsense'"):
        cartanq.nonsense  # noqa: B018
