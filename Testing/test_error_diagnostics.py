"""
MIT License

Copyright (c) 2020 D. Craig Brinck, SE; tamalone1

Tests for the model diagnostics in Diagnostics.py, through `FEModel3D.diagnose` and the
`AnalysisError` raised when an analysis fails. These tests verify that the report names what is
wrong with a model, and that it stays quiet about models that are sound.
"""

from rustest import approx, mark, raises
from Pynite import FEModel3D
from Pynite.Analysis import AnalysisError


def problems(model):
    """The titles of the errors and warnings `diagnose` reports for a model."""
    return [issue['title'] for issue in model.diagnose().to_dict_list()]


@mark.filterwarnings('error')
class TestDiagnoseSingularity:
    """Tests for the errors raised when a model's stiffness matrix is singular."""

    def _create_basic_model(self):
        """Helper to create a basic model with material and section defined."""
        model = FEModel3D()
        model.add_material('Steel', 29000, 11200, 0.3, 490/1000/12**3)
        model.add_section('W8x31', 9.13, 37.1, 110, 0.536)
        return model

    def test_no_supports_defined(self):
        """Test that missing supports are correctly identified."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.add_load_combo('Combo 1', {'Case 1': 1.0})
        model.add_member_dist_load('M1', 'FY', -1, -1, case='Case 1')

        with raises(AnalysisError) as context:
            model.analyze_linear(check_stability=False)

        assert 'No supports defined' in str(context.value)

    def test_disconnected_node(self):
        """Test that disconnected nodes are correctly identified."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_node('N3', 240, 0, 0)  # Disconnected node
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.def_support('N1', True, True, True, True, True, True)
        model.def_support('N2', False, True, True, True, True, True)
        model.add_load_combo('Combo 1', {'Case 1': 1.0})
        model.add_member_dist_load('M1', 'FY', -1, -1, case='Case 1')

        with raises(AnalysisError) as context:
            model.analyze_linear(check_stability=False)

        assert 'Unconnected nodes' in str(context.value)
        assert 'N3' in str(context.value)

    def test_multiple_disconnected_nodes(self):
        """Test that multiple disconnected nodes are identified."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_node('N3', 240, 0, 0)  # Disconnected
        model.add_node('N4', 360, 0, 0)  # Disconnected
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.def_support('N1', True, True, True, True, True, True)
        model.def_support('N2', False, True, True, True, True, True)
        model.add_load_combo('Combo 1', {'Case 1': 1.0})
        model.add_member_dist_load('M1', 'FY', -1, -1, case='Case 1')

        with raises(AnalysisError) as context:
            model.analyze_linear(check_stability=False)

        error_msg = str(context.value)
        assert 'Unconnected nodes' in error_msg
        assert 'N3' in error_msg
        assert 'N4' in error_msg

    def test_unstable_dof_rotation(self):
        """Test that unstable rotational DOFs are identified for a truss-like model."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_node('N3', 60, 60, 0)

        # Create truss members with moment releases at both ends
        model.add_member('M1', 'N1', 'N3', 'Steel', 'W8x31')
        model.add_member('M2', 'N2', 'N3', 'Steel', 'W8x31')

        # Release moments at all ends (truss behavior)
        model.def_releases('M1', Ryi=True, Rzi=True, Ryj=True, Rzj=True)
        model.def_releases('M2', Ryi=True, Rzi=True, Ryj=True, Rzj=True)

        model.def_support('N1', True, True, True, True, True, True)
        model.def_support('N2', True, True, True, True, True, True)
        # N3 has no rotational support and no rotational stiffness from members

        model.add_load_combo('Combo 1', {'Case 1': 1.0})
        model.add_node_load('N3', 'FY', -10, case='Case 1')

        with raises(AnalysisError) as context:
            model.analyze_linear(check_stability=False)

        error_msg = str(context.value)
        # N3 is free to spin about both bending axes
        assert 'Moment release mechanisms — My axis' in error_msg
        assert 'Moment release mechanisms — Mz axis' in error_msg
        assert 'N3' in error_msg

    def test_unsupported_translation(self):
        """Test that unsupported translational DOFs are identified."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_node('N3', 240, 0, 0)
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.add_member('M2', 'N2', 'N3', 'Steel', 'W8x31')

        # Only partially support - missing X translation restraint globally
        model.def_support('N1', False, True, True, True, True, True)  # DX not supported
        model.def_support('N3', False, True, True, True, True, True)  # DX not supported
        model.add_load_combo('Combo 1', {'Case 1': 1.0})
        model.add_member_dist_load('M1', 'FY', -1, -1, case='Case 1')

        with raises(AnalysisError) as context:
            model.analyze_linear(check_stability=False, sparse=True)

        error_msg = str(context.value)
        # X is the only direction the structure can slide in
        assert 'Translation in X' in error_msg
        assert 'Translation in Y' not in error_msg
        assert 'Translation in Z' not in error_msg

    def test_cantilever_without_support(self):
        """Test that a cantilever without proper support is identified."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')

        # Only support one DOF - not enough to prevent all rigid body motion
        model.def_support('N1', True, False, False, False, False, False)  # Only DX
        model.add_load_combo('Combo 1', {'Case 1': 1.0})
        model.add_member_dist_load('M1', 'FY', -1, -1, case='Case 1')

        with raises(AnalysisError) as context:
            model.analyze_linear(check_stability=False, sparse=True)

        error_msg = str(context.value)
        assert 'Insufficient boundary conditions (1 restrained DOFs)' in error_msg
        assert 'Translation in Y' in error_msg

    def test_valid_model_no_error(self):
        """Test that a valid, stable model does not trigger diagnostics."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.def_support('N1', True, True, True, True, True, True)
        model.def_support('N2', False, True, True, True, True, True)
        model.add_load_combo('Combo 1', {'Case 1': 1.0})
        model.add_member_dist_load('M1', 'FY', -1, -1, case='Case 1')

        # This should not raise an exception
        model.analyze_linear(check_stability=False)

        # Check that the model was solved
        assert model.solution == 'Linear'

    def test_analyze_method_diagnostics(self):
        """Test that the analyze() method also uses diagnostics."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        # No supports - should fail
        model.add_load_combo('Combo 1', {'Case 1': 1.0})
        model.add_member_dist_load('M1', 'FY', -1, -1, case='Case 1')

        with raises(AnalysisError) as context:
            model.analyze(check_stability=False)

        assert 'No supports defined' in str(context.value)

    def test_partially_supported_disconnected_node(self):
        """Test that a partially supported disconnected node is identified."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_node('N3', 240, 0, 0)  # Disconnected
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.def_support('N1', True, True, True, True, True, True)
        model.def_support('N2', False, True, True, True, True, True)
        # Partially support N3 - still disconnected
        model.def_support('N3', True, False, False, False, False, False)
        model.add_load_combo('Combo 1', {'Case 1': 1.0})
        model.add_member_dist_load('M1', 'FY', -1, -1, case='Case 1')

        with raises(AnalysisError) as context:
            model.analyze_linear(check_stability=False)

        # N3 is disconnected but partially supported - should still be flagged
        assert 'Unconnected nodes' in str(context.value)

    def test_fully_supported_disconnected_node_ignored(self):
        """Test that a fully supported disconnected node is NOT flagged."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_node('N3', 240, 0, 0)  # Disconnected but fully supported
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.def_support('N1', True, True, True, True, True, True)
        model.def_support('N2', False, True, True, True, True, True)
        # Fully support N3 - should not cause issues
        model.def_support('N3', True, True, True, True, True, True)
        model.add_load_combo('Combo 1', {'Case 1': 1.0})
        model.add_member_dist_load('M1', 'FY', -1, -1, case='Case 1')

        # This should not raise an exception because N3 is fully supported
        model.analyze_linear(check_stability=False)
        assert model.solution == 'Linear'

    def test_error_message_format(self):
        """Test that error messages follow expected format."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.add_load_combo('Combo 1', {'Case 1': 1.0})

        with raises(AnalysisError) as context:
            model.analyze_linear(check_stability=False)

        # The message says what failed, why, and how to fix it
        lines = str(context.value).splitlines()
        assert lines[0] == 'The stiffness matrix is singular (structure is unstable)'
        assert lines[1] == 'No supports defined'
        assert 'Add support conditions' in lines[2]

        # Apps read the same findings as data
        assert context.value.issues[0]['title'] == 'No supports defined'
        assert context.value.issues[0]['severity'] == 'ERROR'


@mark.filterwarnings('error')
class TestDiagnoseSingularityWithPlates:
    """Tests for diagnostics with plate elements."""

    def test_disconnected_node_with_plates(self):
        """Test that disconnected nodes are identified even with plate models."""
        model = FEModel3D()
        model.add_material('Concrete', 3600, 1500, 0.17, 150/1000/12**3)

        # Create a simple plate
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 10, 0, 0)
        model.add_node('N3', 10, 10, 0)
        model.add_node('N4', 0, 10, 0)
        model.add_node('N5', 20, 0, 0)  # Disconnected

        model.add_plate('P1', 'N1', 'N2', 'N3', 'N4', 0.5, 'Concrete')

        model.def_support('N1', True, True, True, True, True, True)
        model.def_support('N2', True, True, True, True, True, True)
        model.def_support('N3', False, False, True, True, True, True)
        model.def_support('N4', False, False, True, True, True, True)

        model.add_load_combo('Combo 1', {'Case 1': 1.0})

        with raises(AnalysisError) as context:
            model.analyze_linear(check_stability=False)

        assert 'Unconnected nodes' in str(context.value)
        assert 'N5' in str(context.value)


@mark.filterwarnings('error')
class TestDiagnoseSingularityWithSprings:
    """Tests for diagnostics with spring elements."""

    def test_spring_connects_node(self):
        """Test that springs properly connect nodes."""
        model = FEModel3D()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 10, 0, 0)

        # Connect with a spring instead of a member
        model.add_spring('S1', 'N1', 'N2', 1000, tension_only=False, comp_only=False)

        model.def_support('N1', True, True, True, True, True, True)
        model.def_support('N2', False, True, True, True, True, True)

        model.add_load_combo('Combo 1', {'Case 1': 1.0})
        model.add_node_load('N2', 'FX', 10, case='Case 1')

        # This should work - spring connects the nodes
        model.analyze_linear(check_stability=False)
        assert model.solution == 'Linear'


@mark.filterwarnings('error')
class TestAdditionalDiagnostics:
    """Tests for additional diagnostic scenarios."""

    def _create_basic_model(self):
        """Helper to create a basic model with material and section defined."""
        model = FEModel3D()
        model.add_material('Steel', 29000, 11200, 0.3, 490/1000/12**3)
        model.add_section('W8x31', 9.13, 37.1, 110, 0.536)
        return model

    def test_unsupported_part_detected(self):
        """Test that a member with no path to a support is identified."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_node('N3', 240, 0, 0)
        model.add_node('N4', 360, 0, 0)

        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.add_member('M2', 'N3', 'N4', 'Steel', 'W8x31')  # Not joined to M1 or to a support

        model.def_support('N1', True, True, True, True, True, True)
        model.def_support('N2', False, True, True, True, True, True)
        model.add_load_combo('Combo 1', {'Case 1': 1.0})
        model.add_member_dist_load('M1', 'FY', -1, -1, case='Case 1')

        with raises(AnalysisError) as context:
            model.analyze_linear(check_stability=False)

        issue, = context.value.issues
        assert issue['title'] == 'Disconnected and unsupported structure'
        assert set(issue['affected']) == {'N3', 'N4'}

    def test_near_coincident_nodes_detected(self):
        """Test that nodes a hair apart are reported as a pair that may need merging."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 0.005, 0, 0)  # Very close to N1 but not coincident
        model.add_node('N3', 120, 0, 0)
        model.add_member('M1', 'N1', 'N3', 'Steel', 'W8x31')

        issue, = [issue for issue in model.diagnose().issues if 'Near-coincident' in issue.title]
        assert 'N1' in issue.affected_entities[0] and 'N2' in issue.affected_entities[0]

    def test_unmerged_nodes_detected(self):
        """Test that a stud stopping just short of its plate is reported as unmerged nodes."""
        model = self._create_basic_model()

        # Bottom plate, and a stud whose own bottom node sits slightly above the plate's node
        model.add_node('BP_N1', 0, 0, 0)
        model.add_node('BP_N2', 144, 0, 0)
        model.add_node('S1_i', 0, 0, 0.005)  # Should be at BP_N1
        model.add_node('S1_j', 0, 0, 108)
        model.add_member('BP', 'BP_N1', 'BP_N2', 'Steel', 'W8x31')
        model.add_member('S1', 'S1_i', 'S1_j', 'Steel', 'W8x31')
        model.def_support('BP_N1', True, True, True, True, True, True)
        model.def_support('BP_N2', True, True, True, False, False, False)
        model.add_node_load('S1_j', 'FX', 1)

        with raises(AnalysisError) as context:
            model.analyze_linear(check_stability=False)

        issue, = [issue for issue in context.value.issues if 'unmerged' in issue['title']]
        assert any('S1_i near BP_N1' in suggestion for suggestion in issue['suggestions'])

        # Merging the two nodes, as the report suggests, fixes the model
        model.merge_duplicate_nodes(tolerance=0.01)
        model.analyze_linear()

    def test_duplicate_nodes_detected(self):
        """Test that two nodes at one point are reported for merging."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_node('N2b', 120, 0, 0)  # Duplicate of N2
        model.add_node('N3', 240, 0, 0)
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.add_member('M2', 'N2b', 'N3', 'Steel', 'W8x31')

        issue, = [issue for issue in model.diagnose().issues if 'same location' in issue.title]
        assert issue.affected_entities == ['N2', 'N2b']

    def test_very_short_member_detected(self):
        """Test that a member with next to no length is reported by name."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 1e-7, 0, 0)
        model.add_node('N3', 120, 0, 0)
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.add_member('M2', 'N2', 'N3', 'Steel', 'W8x31')

        titles = problems(model)
        assert any("Very short member 'M1'" in title for title in titles)
        assert not any("'M2'" in title for title in titles)

    def test_model_without_elements_handled(self):
        """Test that a model with nodes but no elements is reported instead of crashing."""
        model = FEModel3D()
        model.add_node('N1', 0, 0, 0)
        assert 'No structural elements defined' in problems(model)

class TestWallConnectivity:
    """Tests for framed walls, where studs land on the plates between the plates' end nodes."""

    def _wall(self, pinned_studs=False):
        """A sound wall with a stud at each end and one in the middle. `SB` and `ST` split the plates."""
        model = FEModel3D()
        model.add_material('Wood', 1600, 100, 0.3, 0.000017)
        model.add_section('2x6', 8.25, 2.06, 20.8, 1.0)
        for name, X, Y in [('BP1', 0, 0), ('SB', 24, 0), ('BP2', 48, 0),
                           ('TP1', 0, 96), ('ST', 24, 96), ('TP2', 48, 96)]:
            model.add_node(name, X, Y, 0)
        model.add_member('BPlate', 'BP1', 'BP2', 'Wood', '2x6')
        model.add_member('TPlate', 'TP1', 'TP2', 'Wood', '2x6')
        for name, i_node, j_node in [('Stud1', 'BP1', 'TP1'), ('Stud2', 'SB', 'ST'), ('Stud3', 'BP2', 'TP2')]:
            model.add_member(name, i_node, j_node, 'Wood', '2x6')
        if pinned_studs:
            model.def_releases('Stud2', Ryi=True, Rzi=True, Ryj=True, Rzj=True)
        model.def_support('BP1', True, True, True, True, True, True)
        model.def_support('BP2', True, True, True, True, True, True)
        model.add_node_load('ST', 'FY', -1)
        return model

    @mark.parametrize('pinned_studs', [False, True])
    @mark.parametrize('analyzed', [False, True])
    def test_sound_wall_has_no_problems(self, pinned_studs, analyzed):
        """Test that a stud landing partway along the plates counts as connected to them."""
        model = self._wall(pinned_studs)
        if analyzed:
            model.analyze_linear(check_statics=False)
            assert sum(node.RxnFY['Combo 1'] for node in model.nodes.values()) == approx(1)
        assert problems(model) == []

    def test_only_the_loose_node_is_blamed(self):
        """Test that a failed analysis reports the node at fault and none of the sound studs."""
        model = self._wall()
        model.add_node('Loose', 10, 200, 0)
        with raises(AnalysisError) as context:
            model.analyze_linear(check_stability=False)
        issue, = context.value.issues
        assert issue['affected'] == ['Loose']

    def test_diagnosing_keeps_results(self):
        """Test that diagnosing a solved model leaves a slack tension-only brace slack."""
        model = self._wall()
        model.add_member('Brace', 'BP1', 'TP2', 'Wood', '2x6', tension_only=True)
        model.add_node_load('TP2', 'FX', -1)  # Puts the brace in compression
        model.analyze(check_statics=False)
        assert model.members['Brace'].max_axial('Combo 1') == 0
        model.diagnose()
        assert model.members['Brace'].max_axial('Combo 1') == 0


class TestRotationRestraint:
    """Tests for finding which rotations the supports leave free."""

    def _create_basic_model(self):
        """Helper to create a basic model with material and section defined."""
        model = FEModel3D()
        model.add_material('Steel', 29000, 11200, 0.3, 490/1000/12**3)
        model.add_section('W8x31', 9.13, 37.1, 110, 0.536)
        return model

    def test_wall_on_single_pin_can_rotate(self):
        """Test that a framed wall on one pin is reported as free to rotate about every axis."""
        model = self._create_basic_model()

        # Simple framed wall in the XZ plane
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 144, 0, 0)
        model.add_node('N3', 0, 0, 108)
        model.add_node('N4', 144, 0, 108)
        model.add_member('BP', 'N1', 'N2', 'Steel', 'W8x31')
        model.add_member('TP', 'N3', 'N4', 'Steel', 'W8x31')
        model.add_member('S1', 'N1', 'N3', 'Steel', 'W8x31')
        model.add_member('S2', 'N2', 'N4', 'Steel', 'W8x31')
        model.def_support('N1', True, True, True, False, False, False)

        report = model.diagnose()
        assert 'Insufficient boundary conditions (3 restrained DOFs)' in [issue.title for issue in report.issues]
        assert [mode[:16] for mode in report.supports.rigid_body_modes] == \
            ['Rotation about X', 'Rotation about Y', 'Rotation about Z']

    def test_fixed_3d_model_has_no_problems(self):
        """Test that cantilevers off one fixed node, out of any one plane, are not reported."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_node('N3', 0, 120, 0)
        model.add_node('N4', 0, 0, 120)  # Out of XY plane
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.add_member('M2', 'N1', 'N3', 'Steel', 'W8x31')
        model.add_member('M3', 'N1', 'N4', 'Steel', 'W8x31')
        model.def_support('N1', True, True, True, True, True, True)

        assert problems(model) == []

    def test_triangle_pins_no_rotation_warning(self):
        """Test that 3 pin supports in a triangle restrain every rotation between them."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_node('N3', 60, 100, 0)
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.add_member('M2', 'N2', 'N3', 'Steel', 'W8x31')
        model.add_member('M3', 'N3', 'N1', 'Steel', 'W8x31')
        for name in ('N1', 'N2', 'N3'):
            model.def_support(name, True, True, True, False, False, False)

        assert problems(model) == []

    def test_collinear_pins_warns_rotation(self):
        """Test that 2 pin supports in line leave only rotation about that line free."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.def_support('N1', True, True, True, False, False, False)
        model.def_support('N2', True, True, True, False, False, False)

        mode, = model.diagnose().supports.rigid_body_modes
        assert mode.startswith('Rotation about X')
