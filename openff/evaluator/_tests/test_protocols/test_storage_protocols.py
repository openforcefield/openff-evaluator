"""
Units tests for openff.evaluator.protocols.storage
"""

import json
import os
import tempfile

import pytest
from openff.units import unit

from openff.evaluator._tests.utils import (
    build_tip3p_smirnoff_force_field,
    create_dummy_simulation_data,
    create_dummy_substance,
)
from openff.evaluator.attributes import UNDEFINED
from openff.evaluator.backends import ComputeResources
from openff.evaluator.layers.preequilibrated_simulation import (
    PreequilibratedSimulationLayer,
)
from openff.evaluator.properties import Density, EnthalpyOfMixing
from openff.evaluator.protocols.storage import (
    UnpackStoredEquilibrationData,
    UnpackStoredSimulationData,
)
from openff.evaluator.storage.localfile import LocalFileStorage
from openff.evaluator.substances import Substance
from openff.evaluator.thermodynamics import ThermodynamicState
from openff.evaluator.utils.serialization import TypedJSONEncoder
from openff.evaluator.workflow import Workflow, WorkflowGraph


def test_unpack_stored_simulation_data():
    """A test that compatible simulation data gets merged
    together within the`LocalStorage` system."""

    with tempfile.TemporaryDirectory() as directory:
        force_field_path = os.path.join(directory, "ff.json")

        with open(force_field_path, "w") as file:
            file.write(build_tip3p_smirnoff_force_field().json())

        dummy_substance = create_dummy_substance(1)

        dummy_directory_path = os.path.join(directory, "data")
        dummy_data_path = os.path.join(directory, "data.json")

        data_coordinate_name = "data_1.pdb"

        data_object = create_dummy_simulation_data(
            directory_path=dummy_directory_path,
            substance=dummy_substance,
            force_field_id="ff_id_1",
            coordinate_file_name=data_coordinate_name,
            statistical_inefficiency=1.0,
        )

        with open(dummy_data_path, "w") as file:
            json.dump(data_object, file, cls=TypedJSONEncoder)

        unpack_stored_data = UnpackStoredSimulationData("unpack_data")
        unpack_stored_data.simulation_data_path = (
            dummy_data_path,
            dummy_directory_path,
            force_field_path,
        )
        unpack_stored_data.execute(directory, None)


@pytest.mark.parametrize(
    "protocol_cls",
    [UnpackStoredEquilibrationData, UnpackStoredSimulationData],
)
@pytest.mark.parametrize("empty_path", [[], (), UNDEFINED])
def test_unpack_stored_data_empty_does_not_merge(protocol_cls, empty_path):
    """Protocols with empty or undefined simulation_data_path must not merge."""
    protocol_a = protocol_cls("unpack_a")
    protocol_a.simulation_data_path = empty_path

    protocol_b = protocol_cls("unpack_b")
    protocol_b.simulation_data_path = empty_path

    assert not protocol_a.can_merge(protocol_b)
    assert not protocol_b.can_merge(protocol_a)


@pytest.mark.parametrize(
    "protocol_cls",
    [UnpackStoredEquilibrationData, UnpackStoredSimulationData],
)
def test_unpack_stored_data_populated_merges_when_equal(protocol_cls):
    """Protocols with identical populated simulation_data_path still merge."""
    path_1 = ("data_1.json", "data_1_dir", "ff.json")
    path_2 = ("data_2.json", "data_2_dir", "ff.json")

    protocol_a = protocol_cls("unpack_a")
    protocol_a.simulation_data_path = path_1

    protocol_b = protocol_cls("unpack_b")
    protocol_b.simulation_data_path = path_1

    protocol_c = protocol_cls("unpack_c")
    protocol_c.simulation_data_path = path_2

    assert protocol_a.can_merge(protocol_b)
    assert not protocol_a.can_merge(protocol_c)


def test_preequilibrated_workflow_graph_empty_stored_data(tmp_path):
    """Regression test for #698: empty stored_data must not cause merge collisions."""
    state = ThermodynamicState(298.15 * unit.kelvin, 1.0 * unit.atmosphere)
    density = Density(
        thermodynamic_state=state,
        substance=Substance.from_components("O"),
        value=1.0 * unit.gram / unit.milliliter,
        uncertainty=0.01 * unit.gram / unit.milliliter,
    )
    dhmix = EnthalpyOfMixing(
        thermodynamic_state=state,
        substance=Substance.from_components("O", "CCCO"),
        value=-0.5 * unit.kilojoule / unit.mole,
        uncertainty=0.05 * unit.kilojoule / unit.mole,
    )

    storage = LocalFileStorage(root_directory=str(tmp_path / "empty_stored_data"))
    dens_schema = Density.default_preequilibrated_simulation_schema(n_molecules=256)
    dhmix_schema = EnthalpyOfMixing.default_preequilibrated_simulation_schema(
        n_molecules=256
    )

    dens_meta = PreequilibratedSimulationLayer._get_workflow_metadata(
        str(tmp_path), density, "ff.json", [], storage, dens_schema
    )
    dhmix_meta = PreequilibratedSimulationLayer._get_workflow_metadata(
        str(tmp_path), dhmix, "ff.json", [], storage, dhmix_schema
    )

    # Order 1: EnthalpyOfMixing and Density added together.
    wf_dens_1 = Workflow.from_schema(
        dens_schema.workflow_schema, metadata=dens_meta, unique_id="dens_1"
    )
    wf_dhmix_1 = Workflow.from_schema(
        dhmix_schema.workflow_schema, metadata=dhmix_meta, unique_id="dhmix_1"
    )
    graph_1 = WorkflowGraph()
    graph_1.add_workflows(wf_dhmix_1, wf_dens_1)
    unpack_ids_1 = [
        pid
        for pid, proto in graph_1.protocols.items()
        if isinstance(proto, UnpackStoredEquilibrationData)
    ]
    assert len(unpack_ids_1) == 4

    # Executing each unpack protocol should fail cleanly with a ValueError about
    # the missing simulation data path rather than crashing during graph setup.
    for pid in unpack_ids_1:
        with pytest.raises(ValueError, match="simulation data path"):
            graph_1.protocols[pid].execute(
                str(tmp_path), ComputeResources(number_of_threads=1)
            )

    # Order 2: Workflows added incrementally.
    wf_dens_2 = Workflow.from_schema(
        dens_schema.workflow_schema, metadata=dens_meta, unique_id="dens_2"
    )
    wf_dhmix_2 = Workflow.from_schema(
        dhmix_schema.workflow_schema, metadata=dhmix_meta, unique_id="dhmix_2"
    )
    graph_2 = WorkflowGraph()
    graph_2.add_workflows(wf_dens_2)
    graph_2.add_workflows(wf_dhmix_2)
    assert (
        sum(
            isinstance(proto, UnpackStoredEquilibrationData)
            for proto in graph_2.protocols.values()
        )
        == 4
    )

    # Order 3: Two multi-box EnthalpyOfMixing workflows.
    wf_dhmix_a = Workflow.from_schema(
        dhmix_schema.workflow_schema, metadata=dhmix_meta, unique_id="dhmix_a"
    )
    wf_dhmix_b = Workflow.from_schema(
        dhmix_schema.workflow_schema, metadata=dhmix_meta, unique_id="dhmix_b"
    )
    graph_3 = WorkflowGraph()
    graph_3.add_workflows(wf_dhmix_a, wf_dhmix_b)
    assert (
        sum(
            isinstance(proto, UnpackStoredEquilibrationData)
            for proto in graph_3.protocols.values()
        )
        == 6
    )


def test_preequilibrated_workflow_graph_partial_stored_data(tmp_path):
    """Shared populated boxes still merge while missing boxes stay distinct."""
    state = ThermodynamicState(298.15 * unit.kelvin, 1.0 * unit.atmosphere)
    density = Density(
        thermodynamic_state=state,
        substance=Substance.from_components("O"),
        value=1.0 * unit.gram / unit.milliliter,
        uncertainty=0.01 * unit.gram / unit.milliliter,
    )
    dhmix = EnthalpyOfMixing(
        thermodynamic_state=state,
        substance=Substance.from_components("O", "CCCO"),
        value=-0.5 * unit.kilojoule / unit.mole,
        uncertainty=0.05 * unit.kilojoule / unit.mole,
    )

    storage = LocalFileStorage(root_directory=str(tmp_path / "empty_stored_data"))
    dens_schema = Density.default_preequilibrated_simulation_schema(n_molecules=256)
    dhmix_schema = EnthalpyOfMixing.default_preequilibrated_simulation_schema(
        n_molecules=256
    )

    dens_meta = PreequilibratedSimulationLayer._get_workflow_metadata(
        str(tmp_path), density, "ff.json", [], storage, dens_schema
    )
    dhmix_meta = PreequilibratedSimulationLayer._get_workflow_metadata(
        str(tmp_path), dhmix, "ff.json", [], storage, dhmix_schema
    )

    # Provide a valid stored box for water only; propanol and mixture remain missing.
    water_stored = ("water.json", "water_dir", "ff.json")
    dens_meta["full_system_data"] = water_stored
    dhmix_meta["component_data"] = [water_stored, []]
    dhmix_meta["full_system_data"] = []

    wf_dens = Workflow.from_schema(
        dens_schema.workflow_schema, metadata=dens_meta, unique_id="dens_partial"
    )
    wf_dhmix = Workflow.from_schema(
        dhmix_schema.workflow_schema, metadata=dhmix_meta, unique_id="dhmix_partial"
    )

    graph = WorkflowGraph()
    graph.add_workflows(wf_dhmix, wf_dens)

    unpack_protocols = [
        proto
        for proto in graph.protocols.values()
        if isinstance(proto, UnpackStoredEquilibrationData)
    ]
    # 1 merged water box + 1 missing component_1 + 1 missing mixture = 3
    assert len(unpack_protocols) == 3
