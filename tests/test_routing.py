import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Parameter
from qiskit.circuit.library import CXGate, UGate, iSwapGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis import synth_qft_full
from qiskit.transpiler import (
    CouplingMap,
    InstructionProperties,
    Layout,
    PassManager,
    Target,
)
from qiskit.transpiler.exceptions import TranspilerError

import cartanq
from cartanq.basics import SQiSWGate
from cartanq.synthesis import SynthesisCost
from cartanq.transforms.mapping import (
    CanopusMapping,
    CanopusSwap,
    _model,
    absorb_swaps,
    map_to_target,
)
from cartanq.transforms.rebase import rebase_to_canonical, rebase_to_sqisw
from cartanq.utils import circuit_cost, gene_square_coupling_map

CX_COST = SynthesisCost([CXGate()], [1.0])
METHODS = {"canopus": {"cost": CX_COST}, "sabre": {"method": "sabre"}}
FAST = {"layout_trials": 2, "trials": 2, "iterations": 2}


@pytest.fixture(params=METHODS)
def options(request):
    return METHODS[request.param] | FAST


def random_circuit(num_qubits, num_gates, seed):
    rng = np.random.default_rng(seed)
    circuit = QuantumCircuit(num_qubits, global_phase=rng.uniform(0, 6))
    for _ in range(num_gates):
        a, b = (int(q) for q in rng.permutation(num_qubits)[:2])
        kind = rng.integers(5)
        if kind == 0:
            circuit.cx(a, b)
        elif kind == 1:
            circuit.cp(rng.uniform(0.1, 3), a, b)
        elif kind == 2:
            circuit.append(random_unitary(4, seed=rng).to_instruction(), [a, b])
        elif kind == 3:
            circuit.swap(a, b)
        else:
            circuit.h(a)
    return circuit


def two_qubit_gates(circuit):
    return [
        (i.operation, tuple(sorted(circuit.find_bit(q).index for q in i.qubits)))
        for i in circuit.data
        if len(i.qubits) == 2 and i.operation.name != "barrier"
    ]


def assert_fits(circuit, coupling_map):
    edges = {tuple(sorted(edge)) for edge in coupling_map.get_edges()}
    assert {pair for _, pair in two_qubit_gates(circuit)} <= edges


def total_cost(circuit):
    return circuit_cost(circuit, CX_COST)[0]


def line_target(num_qubits, *gates):
    """A chain with the given gates, each with its duration on every edge (False: not there)."""
    target = Target(num_qubits=num_qubits)
    parameters = [Parameter(name) for name in "abc"]
    target.add_instruction(UGate(*parameters), {(q,): None for q in range(num_qubits)})
    for gate, durations in gates:
        target.add_instruction(
            gate,
            {
                (q, q + 1): InstructionProperties(duration=duration)
                for q, duration in enumerate(durations)
                if duration is not False
            },
        )
    return target


@pytest.mark.parametrize(
    "num_qubits, device",
    [
        (4, CouplingMap.from_line(4)),
        (5, CouplingMap.from_ring(5)),
        (6, CouplingMap.from_grid(2, 3)),
        (3, CouplingMap.from_line(6)),  # idle qubits
    ],
)
@pytest.mark.parametrize("absorb", [True, False])
def test_keeps_the_unitary_and_fits_the_device(options, num_qubits, device, absorb):
    for seed in range(4):
        circuit = random_circuit(num_qubits, 20, seed)
        result = map_to_target(circuit, device, seed=seed, absorb=absorb, **options)
        assert result.num_qubits == device.size()
        assert_fits(result, device)
        mapped = Operator.from_circuit(result)
        idle = np.eye(2 ** (device.size() - num_qubits))
        assert mapped.equiv(Operator(np.kron(idle, Operator(circuit).data)))


def test_inserted_swaps_are_explicit_or_merged(options):
    circuit, device = random_circuit(5, 25, 1), CouplingMap.from_line(5)
    result = map_to_target(circuit, device, seed=1, absorb=False, **options)
    gates = result.count_ops()
    assert gates.pop("swap") > 0  # the SWAPs of the input are part of its canonical gates
    assert gates == rebase_to_canonical(circuit).count_ops()
    merged = map_to_target(circuit, device, seed=1, absorb=True, **options)
    assert "swap" not in merged.count_ops()
    assert Operator(merged).equiv(Operator(result))
    assert np.isclose(total_cost(merged), total_cost(absorb_swaps(result)))
    # Canopus chooses its SWAPs for the merged circuit; that of SABRE is as Qiskit returns it.
    by_default = map_to_target(circuit, device, seed=1, **options)
    assert by_default == (result if options.get("method") == "sabre" else merged)


def test_a_layout_without_swaps_is_found(options):
    circuit = QuantumCircuit(6)
    for a, b in ((3, 0), (0, 5), (5, 1), (1, 4), (4, 2)):
        circuit.cx(a, b)
    for seed in range(3):
        result = map_to_target(
            circuit, CouplingMap.from_grid(2, 3), seed=seed, absorb=False, **options
        )
        assert "swap" not in result.count_ops()
        assert Operator.from_circuit(result).equiv(Operator(circuit))


@pytest.mark.parametrize("device", [gene_square_coupling_map(27), CouplingMap.from_grid(10, 10)])
def test_a_layout_without_swaps_is_found_on_large_devices(options, device):
    # the search for it must neither end too early nor go on after it has found one
    circuit = QuantumCircuit(27)
    for qubit in range(26):
        circuit.cx(qubit, qubit + 1)
    for seed in range(8):
        result = map_to_target(circuit, device, seed=seed, absorb=False, **options)
        assert "swap" not in result.count_ops()
        assert_fits(result, device)


def test_qft_on_a_chain_needs_no_additional_gates():
    for n in range(4, 10):
        circuit = synth_qft_full(n, do_swaps=False)
        result = map_to_target(circuit, CouplingMap.from_line(n), absorb=True, cost=CX_COST, seed=123)
        assert result.num_nonlocal_gates() == n * (n - 1) // 2


def test_reported_cost_is_not_below_the_real_cost():
    circuits = [synth_qft_full(n, do_swaps=False) for n in (5, 6, 9)]
    circuits += [random_circuit(9, 40, seed) for seed in range(4)]
    exact = 0
    for circuit in circuits:
        n = circuit.num_qubits
        device = CouplingMap.from_grid(3, 3) if n == 9 else CouplingMap.from_line(n)
        manager = PassManager([CanopusMapping(device, CX_COST, seed=0, **FAST)])
        result = absorb_swaps(manager.run(rebase_to_canonical(circuit)))
        reported, real = manager.property_set["canopus_cost"][0], total_cost(result)
        assert reported >= real - 1e-9
        exact += np.isclose(reported, real)
    assert exact >= 3


def routed_cost(circuit, device, **options):
    """What CanopusSwap reports for a circuit on the qubits of the device, and what it costs."""
    manager = PassManager([CanopusSwap(device, CX_COST, **options)])
    result = absorb_swaps(manager.run(circuit))
    return manager.property_set["canopus_cost"][0], total_cost(result)


def test_a_swap_merges_with_a_gate_behind_it():
    # The SWAP for the first gate leaves qubits 0 and 1 on its edge. Their gate merges with it if
    # it commutes with the first gate, which is between them.
    for local, expected in (("z", 5), ("h", 7)):
        circuit = QuantumCircuit(3)
        circuit.cp(0.5, 0, 2)
        getattr(circuit, local)(0)
        circuit.cp(0.3, 0, 1)
        assert routed_cost(circuit, CouplingMap.from_line(3), seed=0) == (expected, expected)


def test_a_swap_is_chosen_for_the_gate_behind_it():
    # On the ring, the SWAPs of qubits 0 and 1 and of qubits 2 and 3 both make the first gate
    # possible and keep qubits 0 and 1 neighbors. Only the former merges with the second gate.
    circuit = QuantumCircuit(4)
    circuit.cp(0.5, 0, 2)
    circuit.cp(0.3, 0, 1)
    for seed in range(8):
        assert routed_cost(circuit, CouplingMap.from_ring(4), seed=seed, trials=1) == (5, 5)


def test_gates_with_parameters_keep_swaps_from_merging():
    for pairs in (((0, 1), (0, 2)), ((0, 2), (0, 1))):  # the SWAP is behind the gate, in front
        for angle, expected in ((0.3, 3), (Parameter("θ"), 5)):
            circuit = QuantumCircuit(3)
            circuit.cx(*pairs[0])
            circuit.rz(angle, 0)
            circuit.cx(*pairs[1])
            assert routed_cost(circuit, CouplingMap.from_line(3), seed=0) == (expected, expected)


def test_only_the_seed_matters(options):
    circuit, device = random_circuit(6, 30, 3), CouplingMap.from_grid(2, 3)
    first = map_to_target(circuit, device, seed=5, **options)
    np.random.seed(1)
    assert map_to_target(circuit, device, seed=5, **options) == first
    assert any(map_to_target(circuit, device, seed=s, **options) != first for s in range(4))


def test_measurements_barriers_and_classical_registers(options):
    data, result_bits = QuantumRegister(4, "data"), ClassicalRegister(4, "result")
    circuit = QuantumCircuit(data, ClassicalRegister(1, "flag"), result_bits)
    circuit.x(0)
    circuit.cx(0, 3)
    circuit.cx(3, 1)
    circuit.measure(1, 0)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.x(2)
    circuit.barrier()
    circuit.cx(2, 0)
    circuit.ccx(1, 3, 2)
    circuit.swap(0, 3)
    circuit.measure(data, result_bits)
    mapped = map_to_target(circuit, CouplingMap.from_line(5), seed=2, **options)
    assert_fits(mapped, CouplingMap.from_line(5))
    assert mapped.cregs == circuit.cregs
    names = [i.operation.name for i in mapped.data if i.operation.name not in ("u", "can", "swap")]
    assert names == ["measure", "if_else", "barrier"] + 4 * ["measure"]
    where = {
        mapped.find_bit(i.clbits[0]).index: mapped.find_bit(i.qubits[0]).index
        for i in mapped.data
        if i.operation.name == "measure" and i.clbits[0] in result_bits
    }
    assert [where[1 + qubit] for qubit in range(4)] == mapped.layout.final_index_layout()


def test_samples_of_a_mapped_circuit(options):
    circuit = QuantumCircuit(5)
    circuit.x([0, 3])
    for a, b in ((0, 2), (3, 1), (2, 4), (4, 0), (1, 4), (3, 2)):
        circuit.cx(a, b)
    circuit.measure_all()
    mapped = map_to_target(circuit, CouplingMap.from_line(6), seed=4, **options)
    expected, found = (
        job.data.meas.get_counts()
        for job in StatevectorSampler(seed=0).run([circuit, mapped], shots=50).result()
    )
    assert expected == found


def test_layout_survives_a_rebase():
    circuit = random_circuit(5, 20, 8)
    mapped = map_to_target(circuit, CouplingMap.from_line(5), cost=CX_COST, seed=1, **FAST)
    result = rebase_to_sqisw(mapped)
    assert set(result.count_ops()) <= {"u", "sqisw"}
    assert Operator.from_circuit(result).equiv(Operator(circuit))


def test_costs_come_from_the_target():
    # A CX is cheapest on the last edge, which has an iSWAP gate in addition.
    target = line_target(
        4, (CXGate(), [300e-9, 200e-9, 80e-9]), (iSwapGate(), [False, False, 50e-9])
    )
    cx, iswap = CXGate().to_matrix(), iSwapGate().to_matrix()
    for edge, expected in (((0, 1), (300, 600)), ((2, 1), (200, 400)), ((2, 3), (80, 50))):
        cost = SynthesisCost.from_target(target, edge)
        np.testing.assert_allclose([1e9 * cost(cx), 1e9 * cost(iswap)], expected)
    with pytest.raises(ValueError, match="no two-qubit gate"):
        SynthesisCost.from_target(target, (0, 2))
    # Without durations every gate counts once.
    target = line_target(3, (CXGate(), [None, False]), (SQiSWGate(), [False, None]))
    assert SynthesisCost.from_target(target, (0, 1))(cx) == 1
    assert SynthesisCost.from_target(target, (1, 2))(cx) == 2

    # A layout without SWAPs is not the end of the search if edges differ in cost.
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    for seed in range(5):
        mapped = map_to_target(circuit, target, seed=seed)
        assert [pair for _, pair in two_qubit_gates(mapped)] == [(0, 1)]


def test_pulse_durations_as_costs():
    scheme = cartanq.AshN(cartanq.xy_coupling(1.0))
    circuit, device = synth_qft_full(6, do_swaps=False), CouplingMap.from_grid(2, 3)
    for depth_driven in (False, True):
        mapped = map_to_target(
            circuit, device, cost=scheme.duration, seed=0, depth_driven=depth_driven, **FAST
        )
        assert Operator.from_circuit(mapped).equiv(Operator(circuit))


def test_the_search_leaves_a_loop(monkeypatch):
    circuit, device = random_circuit(6, 20, 2), CouplingMap.from_line(6)
    for owner, name, value in (
        # The heuristic insists on one edge, which would swap the same two qubits for ever.
        (CanopusSwap, "_best_swap", (0, 1)),
        # All edges next to the front layer have just been swapped.
        (_model._Schedule, "is_swapped", True),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, lambda self, *_, value=value: value)
            mapped = map_to_target(circuit, device, seed=0, cost=CX_COST, **FAST)
        assert_fits(mapped, device)
        assert Operator.from_circuit(mapped).equiv(Operator(circuit))


def test_the_search_sees_the_same_costs_as_the_circuit():
    """The layout is searched for a circuit without single-qubit gates; routing must not notice."""
    device = CouplingMap.from_grid(2, 4)
    for seed in range(5):
        circuit = rebase_to_canonical(random_circuit(6, 30, seed))
        circuit.barrier(0, 1)
        circuit.cx(1, 2)
        circuit.measure_all()
        mapping = CanopusMapping(device, CX_COST, seed=seed)
        outline = dag_to_circuit(mapping._outline(circuit_to_dag(circuit)))
        assert outline.num_nonlocal_gates() == circuit.num_nonlocal_gates()
        assert "u" in circuit.count_ops() and "u" not in outline.count_ops()
        layout = Layout(dict(zip(circuit.qubits, (7, 2, 4, 0, 3, 5), strict=True)))
        (_, expected), (_, found) = (mapping._route(c, layout) for c in (circuit, outline))
        assert found["canopus_cost"] == expected["canopus_cost"]
        assert list(layout.get_virtual_bits()) == circuit.qubits  # it can be used again


def test_rejects_what_it_cannot_map():
    circuit, device = synth_qft_full(4, do_swaps=False), CouplingMap.from_line(4)
    with pytest.raises(TranspilerError, match="4 qubits, the device 3"):
        map_to_target(circuit, CouplingMap.from_line(3), cost=CX_COST)
    with pytest.raises(TranspilerError, match="4 qubits, the device 5"):
        PassManager([CanopusSwap(CouplingMap.from_line(5), CX_COST)]).run(circuit)
    with pytest.raises(TranspilerError, match="disjoint"):
        map_to_target(circuit, CouplingMap([(0, 1), (2, 3)]), cost=CX_COST)
    with pytest.raises(ValueError, match="has no gates"):
        CanopusMapping(device)
    with pytest.raises(ValueError, match="without parameters"):
        target = Target(num_qubits=2)
        target.add_instruction(
            cartanq.basics.CanonicalGate(*(Parameter(name) for name in "abc")), {(0, 1): None}
        )
        CanopusMapping(target)
    with pytest.raises(ValueError, match="positive"):
        CanopusMapping(device, CX_COST, trials=0)
    with pytest.raises(ValueError, match="cost of a SWAP"):
        map_to_target(circuit, device, cost=lambda v: np.zeros(len(v)))
    with pytest.raises(ValueError, match="unknown method"):
        map_to_target(circuit, device, method="other")
    three, unbound = QuantumCircuit(4), QuantumCircuit(4)
    three.ccx(0, 1, 2)
    with pytest.raises(TranspilerError, match="unroll it first"):
        PassManager([CanopusSwap(device, CX_COST)]).run(three)
    unbound.rzz(Parameter("θ"), 0, 1)
    for method in ("canopus", "sabre"):
        with pytest.raises(ValueError, match="unbound parameters"):
            map_to_target(unbound, device, method=method, cost=CX_COST)


def test_commuting_blocks_are_found_through_single_qubit_gates():
    def axes(circuit):
        dag = circuit_to_dag(circuit)
        nodes = list(dag.topological_op_nodes())
        gates = CanopusSwap(CouplingMap.from_line(3), CX_COST)._costs.analyze(nodes)
        return [a for a, gate in zip(_model._Circuit(dag, nodes, gates).axes, gates) if gate]

    for local, commute in (("z", True), ("x", True), ("s", True), ("h", False), ("sx", False)):
        circuit = QuantumCircuit(3)
        circuit.cp(0.7, 0, 1)
        getattr(circuit, local)(1)
        circuit.cp(0.5, 1, 2)
        first, second = axes(circuit)
        assert first.isdisjoint(second) is not commute, local


def test_round_off_does_not_change_the_result():
    """The same circuit and seed give equal circuits also where the arithmetic rounds differently."""
    circuit, device = random_circuit(6, 30, 3), CouplingMap.from_grid(2, 3)
    rng = np.random.default_rng(0)
    options = METHODS["canopus"] | FAST
    expected = map_to_target(circuit, device, seed=5, **options)
    assert "swap" not in expected.count_ops() and len(expected.data) > 40
    for _ in range(3):
        other = QuantumCircuit(6, global_phase=circuit.global_phase)
        for instruction in circuit.data:
            matrix = Operator(instruction.operation).data
            matrix = matrix * (1 + 4e-16 * rng.normal(size=matrix.shape))
            other.unitary(matrix, instruction.qubits)
        assert map_to_target(other, device, seed=5, **options) == expected
