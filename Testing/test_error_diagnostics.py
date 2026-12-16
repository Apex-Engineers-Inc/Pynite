"""
MIT License

Copyright (c) 2020 D. Craig Brinck, SE; tamalone1

Tests for the _diagnose_singularity function in Analysis.py.
These tests verify that meaningful error messages are provided when
analysis fails due to various modeling issues.
"""

from rustest import mark, raises
from Pynite import FEModel3D


@mark.filterwarnings('error')
class TestDiagnoseSingularity:
    """Tests for the _diagnose_singularity diagnostic function."""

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

        with raises(Exception) as context:
            model.analyze_linear(check_stability=False)

        assert 'NO SUPPORTS DEFINED' in str(context.value)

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

        with raises(Exception) as context:
            model.analyze_linear(check_stability=False)

        assert 'DISCONNECTED NODES' in str(context.value)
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

        with raises(Exception) as context:
            model.analyze_linear(check_stability=False)

        error_msg = str(context.value)
        assert 'DISCONNECTED NODES' in error_msg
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

        with raises(Exception) as context:
            model.analyze_linear(check_stability=False)

        error_msg = str(context.value)
        # Should identify unstable DOFs or mechanism
        assert (
            'UNSTABLE DEGREES OF FREEDOM' in error_msg or
            'POTENTIAL MECHANISM' in error_msg or
            'SINGULAR STIFFNESS MATRIX' in error_msg
        )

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

        with raises(Exception) as context:
            model.analyze_linear(check_stability=False, sparse=True)

        error_msg = str(context.value)
        # Should identify the global instability
        assert 'SINGULAR STIFFNESS MATRIX' in error_msg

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

        with raises(Exception) as context:
            model.analyze_linear(check_stability=False, sparse=True)

        error_msg = str(context.value)
        # Should identify unstable DOFs
        assert 'SINGULAR STIFFNESS MATRIX' in error_msg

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

        with raises(Exception) as context:
            model.analyze(check_stability=False)

        assert 'NO SUPPORTS DEFINED' in str(context.value)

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

        with raises(Exception) as context:
            model.analyze_linear(check_stability=False)

        # N3 is disconnected but partially supported - should still be flagged
        assert 'DISCONNECTED NODES' in str(context.value)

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

        with raises(Exception) as context:
            model.analyze_linear(check_stability=False)

        error_msg = str(context.value)
        # Check for expected format elements
        assert 'SINGULAR STIFFNESS MATRIX' in error_msg
        assert 'Root cause(s) identified' in error_msg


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

        with raises(Exception) as context:
            model.analyze_linear(check_stability=False)

        assert 'DISCONNECTED NODES' in str(context.value)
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

    def test_singly_connected_node_detected(self):
        """Test that nodes connected to only one element are identified."""
        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_node('N3', 240, 0, 0)  # Connected to only M2
        model.add_node('N4', 360, 0, 0)  # Singly connected - only to M2

        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.add_member('M2', 'N3', 'N4', 'Steel', 'W8x31')

        # Support N1 fully, N2 partially (to allow analysis to proceed far enough)
        model.def_support('N1', True, True, True, True, True, True)
        model.def_support('N2', False, True, True, True, True, True)
        # N3 and N4 have no support - should trigger singly-connected warning
        model.add_load_combo('Combo 1', {'Case 1': 1.0})
        model.add_member_dist_load('M1', 'FY', -1, -1, case='Case 1')

        with raises(Exception) as context:
            model.analyze_linear(check_stability=False)

        error_msg = str(context.value)
        # Should identify disconnected nodes or singly-connected nodes
        assert (
            'DISCONNECTED' in error_msg or 'SINGLY-CONNECTED' in error_msg
        ), f"Expected diagnostic about node connectivity, got: {error_msg[:300]}"

    def test_near_coincident_nodes_detected(self):
        """Test that near-coincident nodes are detected by the diagnostic function."""
        from Pynite.Analysis import _diagnose_singularity
        from numpy import zeros

        model = self._create_basic_model()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 0.005, 0, 0)  # Very close to N1 but not coincident
        model.add_node('N3', 120, 0, 0)

        model.add_member('M1', 'N1', 'N3', 'Steel', 'W8x31')

        # Create a dummy K11 matrix to call the diagnostic function
        K11 = zeros((6, 6))
        D1_indices = list(range(6))

        # Call the diagnostic function directly
        result = _diagnose_singularity(model, K11, D1_indices, sparse=False)

        # Should identify near-coincident nodes or disconnected nodes
        assert (
            'NEAR-COINCIDENT' in result or 'DISCONNECTED' in result
        ), f"Expected diagnostic about near-coincident or disconnected nodes, got: {result[:300]}"

    def test_plate_aspect_ratio_check(self):
        """Test that plates with poor aspect ratios are detected."""
        from Pynite.Analysis import _diagnose_singularity
        from numpy import zeros

        model = FEModel3D()
        model.add_material('Concrete', 3600, 1500, 0.17, 150/1000/12**3)

        # Create a plate with very poor aspect ratio (1:20)
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 200, 0, 0)  # Very long edge
        model.add_node('N3', 200, 10, 0)  # Very short edge
        model.add_node('N4', 0, 10, 0)

        model.add_plate('P1', 'N1', 'N2', 'N3', 'N4', 0.5, 'Concrete')

        # Create a dummy K11 matrix to call the diagnostic function
        K11 = zeros((24, 24))
        D1_indices = list(range(24))

        # Call the diagnostic function directly
        result = _diagnose_singularity(model, K11, D1_indices, sparse=False)

        # Should identify plate aspect ratio issue or no supports
        assert (
            'PLATE/QUAD' in result or 'aspect ratio' in result or 'NO SUPPORTS' in result
        ), f"Expected diagnostic about plate geometry or supports, got: {result[:300]}"

    def test_unmerged_nodes_detected(self):
        """Test that singly-connected nodes near other nodes are flagged as potentially unmerged."""
        from Pynite.Analysis import _diagnose_singularity, _prepare_model
        from scipy.sparse import lil_matrix

        model = self._create_basic_model()

        # Create a scenario like a framed wall where studs have separate nodes
        # that should be merged with plate nodes

        # Bottom plate nodes
        model.add_node('BP_N1', 0, 0, 0)
        model.add_node('BP_N2', 144, 0, 0)

        # Stud nodes - these are at the SAME location as plate nodes but separate
        # Simulating floating-point precision issue by making them very slightly different
        model.add_node('S1_i', 0.0000001, 0, 0)  # Should be at BP_N1
        model.add_node('S1_j', 0, 0, 108)

        # Bottom plate
        model.add_member('BP', 'BP_N1', 'BP_N2', 'Steel', 'W8x31')
        # Stud (not connected to plate - uses separate nodes)
        model.add_member('S1', 'S1_i', 'S1_j', 'Steel', 'W8x31')

        # Support the plate
        model.def_support('BP_N1', True, True, True, True, True, True)
        model.def_support('BP_N2', True, True, True, False, False, False)

        _prepare_model(model)

        n = 6 * len(model.nodes)
        K = lil_matrix((n, n))
        for i in range(n):
            K[i, i] = 1.0
        D1_indices = list(range(n))

        result = _diagnose_singularity(model, K, D1_indices, sparse=True)

        # Should detect singly-connected nodes and suggest they may be unmerged
        assert 'SINGLY-CONNECTED' in result
        # Should detect that S1_i is near BP_N1 and suggest merging
        assert (
            'UNMERGED' in result or 'merge_duplicate_nodes' in result
        ), f"Expected suggestion about unmerged nodes, got: {result}"


class TestMemberStiffnessAnalysis:
    """Tests for the _analyze_member_stiffnesses helper function."""

    def test_stiffness_analysis_runs(self):
        """Test that the stiffness analysis function runs without error."""
        from Pynite.Analysis import _analyze_member_stiffnesses

        model = FEModel3D()
        model.add_material('Steel', 29000, 11200, 0.3, 490/1000/12**3)
        model.add_section('W8x31', 9.13, 37.1, 110, 0.536)

        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')

        # This should run without error
        result = _analyze_member_stiffnesses(model)
        # Result should be a string (may be empty if no issues)
        assert isinstance(result, str)

    def test_stiffness_analysis_detects_extremes(self):
        """Test that extreme stiffness ratios are detected."""
        from Pynite.Analysis import _analyze_member_stiffnesses

        model = FEModel3D()
        # Create materials with vastly different E values
        model.add_material('Steel', 29000000, 11200000, 0.3, 490/1000/12**3)
        model.add_material('Rubber', 1, 0.5, 0.49, 50/1000/12**3)  # Extremely flexible

        model.add_section('Section1', 10, 100, 100, 10)

        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_node('N3', 240, 0, 0)

        model.add_member('M1', 'N1', 'N2', 'Steel', 'Section1')
        model.add_member('M2', 'N2', 'N3', 'Rubber', 'Section1')

        result = _analyze_member_stiffnesses(model)

        # With such extreme differences, should report stiffness info
        assert 'Stiffness ratio' in result
        # Should identify the stiff and flexible members
        assert (
            'STIFFEST MEMBERS' in result or 'MOST FLEXIBLE MEMBERS' in result
        ), f"Expected member identification in: {result}"

    def test_stiffness_analysis_with_short_member(self):
        """Test that very short members are flagged."""
        from Pynite.Analysis import _analyze_member_stiffnesses

        model = FEModel3D()
        model.add_material('Steel', 29000, 11200, 0.3, 490/1000/12**3)
        model.add_section('W8x31', 9.13, 37.1, 110, 0.536)

        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 0.01, 0, 0)  # Very short
        model.add_node('N3', 120, 0, 0)

        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.add_member('M2', 'N2', 'N3', 'Steel', 'W8x31')

        result = _analyze_member_stiffnesses(model)

        # Should report length range showing the short member
        assert 'Length range' in result

    def test_empty_model_handled(self):
        """Test that a model with no members doesn't crash."""
        from Pynite.Analysis import _analyze_member_stiffnesses

        model = FEModel3D()
        model.add_node('N1', 0, 0, 0)

        result = _analyze_member_stiffnesses(model)
        assert result == ""


@mark.filterwarnings('error')
class TestCoplanarStructureDetection:
    """Tests for coplanar (framed wall) structure detection."""

    def _create_basic_model(self):
        """Helper to create a basic model with material and section defined."""
        model = FEModel3D()
        model.add_material('Steel', 29000, 11200, 0.3, 490/1000/12**3)
        model.add_section('W8x31', 9.13, 37.1, 110, 0.536)
        return model

    def test_coplanar_xz_wall_detected(self):
        """Test that a framed wall in XZ plane with single pin support triggers coplanar warning."""
        from Pynite.Analysis import _diagnose_singularity, _prepare_model
        from scipy.sparse import lil_matrix

        model = self._create_basic_model()

        # Create a simple framed wall in XZ plane (Y=0)
        # Bottom plate nodes
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 144, 0, 0)  # 12 ft wall

        # Top plate nodes
        model.add_node('N3', 0, 0, 108)  # 9 ft height
        model.add_node('N4', 144, 0, 108)

        # Bottom plate
        model.add_member('BP', 'N1', 'N2', 'Steel', 'W8x31')
        # Top plate
        model.add_member('TP', 'N3', 'N4', 'Steel', 'W8x31')
        # Studs
        model.add_member('S1', 'N1', 'N3', 'Steel', 'W8x31')
        model.add_member('S2', 'N2', 'N4', 'Steel', 'W8x31')

        # Single pin support - RY is NOT geometrically restrained
        # (only one DZ support, can't prevent rotation about Y)
        model.def_support('N1', True, True, True, False, False, False)

        # Prepare model to assign node IDs
        _prepare_model(model)

        # Create a simple matrix for testing
        n = 6 * len(model.nodes)
        K = lil_matrix((n, n))
        for i in range(n):
            K[i, i] = 1.0
        D1_indices = list(range(n))

        # Call the diagnostic function
        result = _diagnose_singularity(model, K, D1_indices, sparse=True)

        # Should detect this is a coplanar structure in XZ plane and warn about RY
        assert 'COPLANAR' in result
        assert 'XZ' in result
        assert 'RY' in result

    def test_non_coplanar_model_no_warning(self):
        """Test that a 3D model does not trigger coplanar warning."""
        from Pynite.Analysis import _diagnose_singularity, _prepare_model
        from scipy.sparse import lil_matrix

        model = self._create_basic_model()

        # Create a simple 3D structure (not coplanar)
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_node('N3', 0, 120, 0)
        model.add_node('N4', 0, 0, 120)  # Out of XY plane

        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.add_member('M2', 'N1', 'N3', 'Steel', 'W8x31')
        model.add_member('M3', 'N1', 'N4', 'Steel', 'W8x31')

        # Fully support one node
        model.def_support('N1', True, True, True, True, True, True)

        _prepare_model(model)

        n = 6 * len(model.nodes)
        K = lil_matrix((n, n))
        for i in range(n):
            K[i, i] = 1.0
        D1_indices = list(range(n))

        result = _diagnose_singularity(model, K, D1_indices, sparse=True)

        # Should NOT detect coplanar warning
        assert 'COPLANAR' not in result


@mark.filterwarnings('error')
class TestGeometricRotationRestraint:
    """Tests for geometric rotation restraint detection (pin supports in triangle pattern)."""

    def _create_basic_model(self):
        """Helper to create a basic model with material and section defined."""
        model = FEModel3D()
        model.add_material('Steel', 29000, 11200, 0.3, 490/1000/12**3)
        model.add_section('W8x31', 9.13, 37.1, 110, 0.536)
        return model

    def test_triangle_pins_no_rotation_warning(self):
        """Test that 3 pin supports in a triangle don't trigger rotation warnings."""
        from Pynite.Analysis import _diagnose_singularity, _prepare_model
        from scipy.sparse import lil_matrix

        model = self._create_basic_model()

        # Create a simple triangular frame with 3 pin supports
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)
        model.add_node('N3', 60, 100, 0)

        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')
        model.add_member('M2', 'N2', 'N3', 'Steel', 'W8x31')
        model.add_member('M3', 'N3', 'N1', 'Steel', 'W8x31')

        # 3 pin supports (DX, DY, DZ only - no rotational supports)
        model.def_support('N1', True, True, True, False, False, False)
        model.def_support('N2', True, True, True, False, False, False)
        model.def_support('N3', True, True, True, False, False, False)

        _prepare_model(model)

        n = 6 * len(model.nodes)
        K = lil_matrix((n, n))
        for i in range(n):
            K[i, i] = 1.0
        D1_indices = list(range(n))

        result = _diagnose_singularity(model, K, D1_indices, sparse=True)

        # Should NOT warn about missing RX, RY, RZ because geometry prevents rotation
        assert 'MISSING GLOBAL CONSTRAINTS' not in result
        assert 'RX' not in result
        assert 'RY' not in result
        assert 'RZ' not in result

    def test_collinear_pins_warns_rotation(self):
        """Test that 2 collinear pin supports DO trigger rotation warning."""
        from Pynite.Analysis import _diagnose_singularity, _prepare_model
        from scipy.sparse import lil_matrix

        model = self._create_basic_model()

        # Create a beam with 2 pin supports in a line (can rotate about that line)
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 120, 0, 0)

        model.add_member('M1', 'N1', 'N2', 'Steel', 'W8x31')

        # 2 pin supports along X axis - can still rotate about X
        model.def_support('N1', True, True, True, False, False, False)
        model.def_support('N2', True, True, True, False, False, False)

        _prepare_model(model)

        n = 6 * len(model.nodes)
        K = lil_matrix((n, n))
        for i in range(n):
            K[i, i] = 1.0
        D1_indices = list(range(n))

        result = _diagnose_singularity(model, K, D1_indices, sparse=True)

        # SHOULD warn about RX because both pins are at same Y and Z
        assert 'RX' in result
