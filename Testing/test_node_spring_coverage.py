"""
Test coverage improvements for Node3D and Spring3D classes.
"""

from rustest import approx, fixture
from Pynite import FEModel3D


class TestNode3D:
    """Tests for Node3D class."""

    @fixture
    def model(self):
        model = FEModel3D()
        model.add_node('N1', 0, 0, 0)
        return model

    @fixture
    def node(self, model):
        return model.nodes['N1']

    def test_node_creation(self, node):
        """Test basic node creation."""
        assert node.name == 'N1'
        assert node.X == 0
        assert node.Y == 0
        assert node.Z == 0

    def test_node_coordinates(self, model):
        """Test node with different coordinates."""
        model.add_node('N2', 10, 20, 30)
        node = model.nodes['N2']
        assert node.X == 10
        assert node.Y == 20
        assert node.Z == 30

    def test_node_model_reference(self, model, node):
        """Test that node holds reference to model."""
        assert node.model is model

    def test_node_supports_initialized_false(self, node):
        """Test that all supports start as False."""
        assert not node.support_DX
        assert not node.support_DY
        assert not node.support_DZ
        assert not node.support_RX
        assert not node.support_RY
        assert not node.support_RZ

    def test_node_springs_initialized_none(self, node):
        """Test that all springs start as None."""
        assert node.spring_DX[0] is None
        assert node.spring_DY[0] is None
        assert node.spring_DZ[0] is None
        assert node.spring_RX[0] is None
        assert node.spring_RY[0] is None
        assert node.spring_RZ[0] is None

    def test_node_enforced_displacements_none(self, node):
        """Test that enforced displacements start as None."""
        assert node.EnforcedDX is None
        assert node.EnforcedDY is None
        assert node.EnforcedDZ is None
        assert node.EnforcedRX is None
        assert node.EnforcedRY is None
        assert node.EnforcedRZ is None

    def test_node_distance_zero(self, node):
        """Test distance calculation between same node."""
        distance = node.distance(node)
        assert distance == 0

    def test_node_distance_simple(self, model, node):
        """Test distance calculation between two nodes."""
        model.add_node('N2', 3, 4, 0)
        node2 = model.nodes['N2']
        distance = node.distance(node2)
        assert distance == 5  # 3-4-5 triangle

    def test_node_distance_3d(self, model, node):
        """Test distance calculation in 3D."""
        model.add_node('N2', 1, 2, 2)
        node2 = model.nodes['N2']
        distance = node.distance(node2)
        expected = (1**2 + 2**2 + 2**2)**0.5
        assert distance == approx(expected, abs=0.000005)

    def test_node_load_lists_initialized(self, node):
        """Test that node load lists are initialized."""
        assert node.NodeLoads == []

    def test_node_displacement_dicts_initialized(self, node):
        """Test that displacement dictionaries are initialized empty."""
        assert node.DX == {}
        assert node.DY == {}
        assert node.DZ == {}
        assert node.RX == {}
        assert node.RY == {}
        assert node.RZ == {}

    def test_node_reaction_dicts_initialized(self, node):
        """Test that reaction dictionaries are initialized empty."""
        assert node.RxnFX == {}
        assert node.RxnFY == {}
        assert node.RxnFZ == {}
        assert node.RxnMX == {}
        assert node.RxnMY == {}
        assert node.RxnMZ == {}

    def test_node_contour_list(self, node):
        """Test that contour list is initialized."""
        assert node.contour == []


class TestSpring3D:
    """Tests for Spring3D class."""

    @fixture
    def model(self):
        model = FEModel3D()
        model.add_node('N1', 0, 0, 0)
        model.add_node('N2', 10, 0, 0)
        return model

    def test_spring_creation(self, model):
        """Test basic spring creation."""
        model.add_spring('S1', 'N1', 'N2', 1000)
        spring = model.springs['S1']
        assert spring.name == 'S1'
        assert spring.ks == 1000
        assert spring.i_node is model.nodes['N1']
        assert spring.j_node is model.nodes['N2']

    def test_two_way_spring(self, model):
        """Test two-way spring (default)."""
        model.add_spring('S1', 'N1', 'N2', 1000, tension_only=False, comp_only=False)
        spring = model.springs['S1']
        assert not spring.tension_only
        assert not spring.comp_only

    def test_tension_only_spring(self, model):
        """Test tension-only spring."""
        model.add_spring('S1', 'N1', 'N2', 1000, tension_only=True)
        spring = model.springs['S1']
        assert spring.tension_only

    def test_compression_only_spring(self, model):
        """Test compression-only spring."""
        model.add_spring('S1', 'N1', 'N2', 1000, comp_only=True)
        spring = model.springs['S1']
        assert spring.comp_only

    def test_spring_length(self, model):
        """Test spring length calculation."""
        model.add_node('N3', 3, 4, 0)
        model.add_node('N4', 0, 0, 0)
        model.add_spring('S2', 'N4', 'N3', 1000)
        spring = model.springs['S2']
        # Distance should be 5 (3-4-5 triangle)
        assert spring.L() == 5

    def test_spring_active_dict(self, model):
        """Test spring active dictionary initialization."""
        model.add_spring('S1', 'N1', 'N2', 1000)
        spring = model.springs['S1']
        # Active dict should be initialized
        assert spring.active == {}
