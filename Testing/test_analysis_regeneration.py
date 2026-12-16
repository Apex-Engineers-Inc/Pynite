"""
Test that analysis only regenerates meshes that need it.
"""

import sys
sys.path.insert(0, '..')

from Pynite.FEModel3D import FEModel3D


class TestAnalysisRegeneration:
    """Test cases for selective mesh regeneration during analysis."""

    def test_analysis_regenerates_mesh_needing_update(self):
        """Test that analysis regenerates a mesh when needs_update is True."""
        model = FEModel3D()
        model.add_material('Concrete', 3605, 1440, 0.17, 0.145)
        model.add_rectangle_mesh('M1', 1, 10, 10, 1, 'Concrete', 0.5, 1)
        
        mesh = model.meshes['M1']
        mesh.generate()
        
        # Record the number of elements after first generation
        initial_element_count = len(mesh.elements)
        
        # Add an opening - this sets needs_update to True
        mesh.add_rect_opening('O1', 2, 2, 2, 2)
        assert mesh.needs_update
        
        # Analyze the model - should regenerate the mesh
        model.analyze()
        
        # After analysis, needs_update should be False and mesh should have fewer elements
        assert not mesh.needs_update
        assert mesh.is_generated
        assert len(mesh.elements) < initial_element_count
        
    def test_analysis_skips_mesh_not_needing_update(self):
        """Test that analysis skips regeneration when mesh doesn't need it."""
        model = FEModel3D()
        model.add_material('Concrete', 3605, 1440, 0.17, 0.145)
        model.add_rectangle_mesh('M1', 1, 10, 10, 1, 'Concrete', 0.5, 1)
        
        mesh = model.meshes['M1']
        mesh.generate()
        
        # Store element IDs to verify they're not regenerated
        original_element_ids = set(mesh.elements.keys())
        
        # Analyze without making changes
        model.analyze()
        
        # Element IDs should be unchanged (no regeneration occurred)
        assert set(mesh.elements.keys()) == original_element_ids
        
    def test_analysis_generates_ungenerated_mesh(self):
        """Test that analysis generates meshes that haven't been generated yet."""
        model = FEModel3D()
        model.add_material('Concrete', 3605, 1440, 0.17, 0.145)
        model.add_rectangle_mesh('M1', 1, 10, 10, 1, 'Concrete', 0.5, 1)
        
        mesh = model.meshes['M1']
        assert not mesh.is_generated
        
        # Analyze without manually generating
        model.analyze()
        
        # Mesh should now be generated
        assert mesh.is_generated
        assert not mesh.needs_update
        assert len(mesh.elements) > 0
        
    def test_analysis_regenerates_shear_wall_needing_update(self):
        """Test that analysis regenerates a shear wall when needs_update is True."""
        model = FEModel3D()
        model.add_material('Concrete', 3605, 1440, 0.17, 0.145)
        model.add_shear_wall('SW1', 1, 20, 10, 0.25, 'Concrete')
        
        wall = model.shear_walls['SW1']
        wall.generate()
        
        initial_element_count = len(model.meshes['SW1'].elements)
        
        # Add an opening - sets needs_update to True
        wall.add_opening('D1', 5, 2, 3, 4)
        assert wall.needs_update
        
        # Analyze the model
        model.analyze()
        
        # After analysis, needs_update should be False
        assert not wall.needs_update
        assert wall.is_generated
        # Should have fewer elements due to opening
        assert len(model.meshes['SW1'].elements) < initial_element_count
        
    def test_analysis_regenerates_mat_foundation_needing_update(self):
        """Test that analysis regenerates a mat foundation when needs_update is True."""
        model = FEModel3D()
        model.add_material('Concrete', 3605, 1440, 0.17, 0.145)
        model.add_mat_foundation('Mat1', 2, 20, 30, 1, 'Concrete', 100)
        
        mat = model.mats['Mat1']
        mat.generate()
        
        initial_element_count = len(mat.elements)
        
        # Add an opening - sets needs_update to True
        mat.add_rect_opening('O1', 5, 5, 10, 10)
        assert mat.needs_update
        
        # Analyze the model
        model.analyze()
        
        # After analysis, needs_update should be False
        assert not mat.needs_update
        assert mat.is_generated
        # Element count might increase or decrease depending on mesh refinement,
        # but it should be different after regeneration with opening
        assert len(mat.elements) != initial_element_count
