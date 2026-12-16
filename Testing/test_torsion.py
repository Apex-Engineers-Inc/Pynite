"""
MIT License

Copyright (c) 2020 D. Craig Brinck, SE; tamalone1
"""

from rustest import approx
from Pynite import FEModel3D

class Test_End_Release:
    ''' Test torsion loads. '''

    def test_member_torque_load(self):
        TorqueBeam = FEModel3D()
        # Add nodes (14 ft = 168 in apart)
        TorqueBeam.add_node('N1', 0, 0, 0)
        TorqueBeam.add_node('N2', 168, 0, 0)
        # Add a material
        TorqueBeam.add_material('Steel', 29000, 11400, 0.5, 490/1000/12**3)
        # Add section
        TorqueBeam.add_section('Section', 20, 100, 150, 250)
        # Add a beam with the following properties:
        TorqueBeam.add_member('M1', 'N1', 'N2', 'Steel', 'Section')
        # Provide fixed supports
        TorqueBeam.def_support('N1', False, True, True, True, True, True)
        TorqueBeam.def_support('N2', True, True, True, True, True, True)
        # Add a point load of 5 kip-ft and 10 kip-ft at 3ft and 11 ft along the beam respectively
        TorqueBeam.add_member_pt_load('M1', 'Mx', 5, 3*12)
        TorqueBeam.add_member_pt_load('M1', 'Mx', 10, 11*12)
        TorqueBeam.analyze(check_statics=True)
        # Support reactions (around local x axis) at each end
        left_Rxn = TorqueBeam.nodes['N1'].RxnMX['Combo 1']
        assert left_Rxn == approx(-6.07, abs=0.005), 'left_Rxn'

        right_Rxn = TorqueBeam.nodes['N2'].RxnMX['Combo 1']
        assert right_Rxn == approx(-8.93, abs=0.005), 'right_Rxn'

        # Max/min torques on the beam
        max_torque = TorqueBeam.members['M1'].max_torque()
        assert max_torque == approx(8.93, abs=0.005), 'max_torque'

        min_torque = TorqueBeam.members['M1'].min_torque()
        assert min_torque == approx(-6.07, abs=0.005), 'min_torque'
