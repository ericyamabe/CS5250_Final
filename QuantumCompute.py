import numpy as np
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
from qiskit_ibm_runtime.fake_provider import FakeBrisbane
from qiskit_aer import AerSimulator
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit.circuit.library import ZZFeatureMap
from qiskit_algorithms.state_fidelities import ComputeUncompute as FidelityCompute
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.primitives.base import BaseSamplerV2
from sklearn.svm import SVC
from collections import Counter

class TranspilingV2Sampler(BaseSamplerV2):
    def __init__(self, backend, pm):
        self._backend = backend
        self._pm = pm
        self._sampler = Sampler(mode=backend)

    def run(self, pubs, *, shots=None):
        transpiled_pubs = []
        for pub in pubs:
            circuit = pub.circuit
            params = pub.parameter_values
            s = pub.shots if shots is None else shots
            transpiled_circuit = self._pm.run(circuit)
            transpiled_pubs.append((transpiled_circuit, params, s))

        return self._sampler.run(transpiled_pubs, shots=shots)


class QuantumCompute:
    def __init__(self, simulate=True):
        self.simulate = simulate

        if simulate:
            print("[QuantumCompute] Running in SIMULATION mode (FakeBrisbane)")
            self.backend = AerSimulator.from_backend(FakeBrisbane())
        else:
            print("[QuantumCompute] Running on REAL IBM hardware")
            self.service = QiskitRuntimeService(channel="ibm_quantum_platform")
            self.backend = self.service.least_busy(simulator=False, operational=True)

        self.data_header = []

    def predict_food_reaction(self, food_data: list, symptom: str):
        self._build_header(food_data)
        food, symptoms = self._prepare_food_and_headache_data(food_data, symptom)

        if len(set(symptoms)) < 2:
            print("Symptoms length is less than 2")
            return []

        food_matrix = np.array(food, dtype=float)
        symptoms_matrix = np.array(symptoms)

        n_features = food_matrix.shape[1]

        pm = generate_preset_pass_manager(
            optimization_level=1,
            backend=self.backend
        )

        feature_map = ZZFeatureMap(
            feature_dimension=n_features,
            reps=2,
            entanglement='linear'
        )

        transpiling_sampler = TranspilingV2Sampler(self.backend, pm)
        fidelity = FidelityCompute(sampler=transpiling_sampler)

        q_kernel = FidelityQuantumKernel(
            feature_map=feature_map,
            fidelity=fidelity
        )

        qsvm = SVC(kernel=q_kernel.evaluate)
        qsvm.fit(food_matrix, symptoms_matrix)

        predictions = qsvm.predict(food_matrix)

        results = []

        for i, p in enumerate(predictions):
            if p == 1:
                results.append(food_data[i]["name"])

        return self._percentages_of_occurence(results)

    def _build_header(self, food_data: list):
        self.data_header = []
        for entry in food_data:
            if entry["name"] not in self.data_header:
                self.data_header.append(entry["name"])

    def _prepare_food_and_headache_data(self, food_data: list, symptom: str):
        food = []
        symptoms = []
        table_width = len(self.data_header)

        for entry in food_data:
            row = [0] * table_width
            if entry["name"] in self.data_header:
                pos = self.data_header.index(entry["name"])
                row[pos] = 1
            food.append(row)
            symptoms.append(1 if entry["symptom"] == symptom else 0)

        return food, symptoms

    def _percentages_of_occurence(self, data: list):
        total_items = len(data)
        counts = Counter(data)
        percentages = {item: (count / total_items) * 100 for item, count in counts.items()}
        return percentages
