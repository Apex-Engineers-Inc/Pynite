"""
Test coverage improvements for Material, Section, and LoadCombo classes.
"""

from rustest import approx, fixture, raises
import numpy as np
from Pynite import FEModel3D
from Pynite.Material import Material
from Pynite.Section import Section, SteelSection


class TestMaterial:
    """Tests for Material class."""

    @fixture
    def model(self):
        return FEModel3D()

    def test_material_creation(self, model):
        """Test basic material creation."""
        mat = Material(model, 'Steel', 29000, 11200, 0.3, 0.490)
        assert mat.name == 'Steel'
        assert mat.E == 29000
        assert mat.G == 11200
        assert mat.nu == 0.3
        assert mat.rho == 0.490
        assert mat.fy is None

    def test_material_with_yield_strength(self, model):
        """Test material creation with yield strength."""
        mat = Material(model, 'Steel', 29000, 11200, 0.3, 0.490, fy=50)
        assert mat.fy == 50

    def test_material_model_reference(self, model):
        """Test that material holds reference to model."""
        mat = Material(model, 'Steel', 29000, 11200, 0.3, 0.490)
        assert mat.model is model


class TestSection:
    """Tests for Section class."""

    @fixture
    def model(self):
        return FEModel3D()

    def test_section_creation(self, model):
        """Test basic section creation."""
        section = Section(model, 'W8x31', 9.13, 37.1, 110, 0.536)
        assert section.name == 'W8x31'
        assert section.A == 9.13
        assert section.Iy == 37.1
        assert section.Iz == 110
        assert section.J == 0.536

    def test_section_model_reference(self, model):
        """Test that section holds reference to model."""
        section = Section(model, 'W8x31', 9.13, 37.1, 110, 0.536)
        assert section.model is model

    def test_section_phi_not_implemented(self, model):
        """Test that base Section.Phi() raises NotImplementedError."""
        section = Section(model, 'W8x31', 9.13, 37.1, 110, 0.536)
        with raises(NotImplementedError):
            section.Phi(100, 50, 50)

    def test_section_gradient_calculation(self, model):
        """Test gradient calculation for base Section class."""
        # Create a subclass that implements Phi for testing
        class TestSection(Section):
            def Phi(self, fx=0, my=0, mz=0):
                return (fx**2 + my**2 + mz**2) / 1000
        
        test_section = TestSection(model, 'Test', 9.13, 37.1, 110, 0.536)
        gradient = test_section.G(100, 50, 25)
        
        # Gradient should be a 6x1 array in member end-force order [fx, fy, fz, mx, my, mz]
        assert gradient.shape == (6, 1)
        # Values should be numerical approximations of the derivatives 2*f/1000
        np.testing.assert_allclose(gradient.flatten(), [0.2, 0, 0, 0, 0.1, 0.05], rtol=1e-6)


class TestSteelSection:
    """Tests for SteelSection class."""

    @fixture
    def model(self):
        model = FEModel3D()
        model.add_material('Steel', 29000, 11200, 0.3, 0.490, fy=50)
        return model

    def test_steel_section_creation(self, model):
        """Test steel section creation."""
        section = SteelSection(
            model, 'W8x31', 9.13, 37.1, 110, 0.536, 14.1, 30.4, 'Steel'
        )
        assert section.name == 'W8x31'
        assert section.A == 9.13
        assert section.Zy == 14.1
        assert section.Zz == 30.4

    def test_steel_section_radii_of_gyration(self, model):
        """Test that radii of gyration are calculated correctly."""
        section = SteelSection(
            model, 'W8x31', 9.13, 37.1, 110, 0.536, 14.1, 30.4, 'Steel'
        )
        # ry = sqrt(Iy/A), rz = sqrt(Iz/A)
        expected_ry = np.sqrt(37.1 / 9.13)
        expected_rz = np.sqrt(110 / 9.13)
        assert section.ry == approx(expected_ry, abs=0.000005)
        assert section.rz == approx(expected_rz, abs=0.000005)

    def test_steel_section_phi_elastic(self, model):
        """Test Phi calculation when section is elastic."""
        section = SteelSection(
            model, 'W8x31', 9.13, 37.1, 110, 0.536, 14.1, 30.4, 'Steel'
        )
        # Small loads should result in Phi < 1
        phi = section.Phi(fx=10, my=5, mz=5)
        assert phi < 1.0

    def test_steel_section_phi_plastic(self, model):
        """Test Phi calculation when section is plastic."""
        section = SteelSection(
            model, 'W8x31', 9.13, 37.1, 110, 0.536, 14.1, 30.4, 'Steel'
        )
        # Large loads should result in Phi > 1
        phi = section.Phi(fx=200, my=500, mz=1000)
        assert phi > 1.0

    def test_steel_section_gradient_sign(self, model):
        """Test that the gradient takes the sign of each force, since Phi uses their magnitudes."""
        section = SteelSection(
            model, 'W8x31', 9.13, 37.1, 110, 0.536, 14.1, 30.4, 'Steel'
        )
        gradient = section.G(fx=200, my=500, mz=1000)
        gradient_reversed = section.G(fx=-200, my=-500, mz=-1000)
        assert gradient.shape == (6, 1)
        np.testing.assert_allclose(gradient_reversed, -gradient)

    def test_steel_section_gradient_plastic(self, model):
        """Test gradient calculation when section is plastic."""
        section = SteelSection(
            model, 'W8x31', 9.13, 37.1, 110, 0.536, 14.1, 30.4, 'Steel'
        )
        # Large loads should result in non-zero gradient
        gradient = section.G(fx=200, my=500, mz=1000)
        assert gradient.shape == (6, 1)
        # At least some components should be non-zero
        assert np.abs(gradient).max() > 0
