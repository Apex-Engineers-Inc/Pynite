from __future__ import annotations # Allows more recent type hints features
from typing import Literal, TYPE_CHECKING
from Pynite.Member3D import Member3D

if TYPE_CHECKING:

    from Pynite.Node3D import Node3D
    from Pynite.FEModel3D import FEModel3D
    from numpy import float64
    from numpy.typing import NDArray

from numpy import array, linspace, hstack, empty, maximum, minimum
from numpy.linalg import norm
from math import isclose, atan2

class PhysMember(Member3D):
    """
    A physical member.

    Physical members can detect internal nodes and subdivide themselves into sub-members at those
    nodes.
    """

    # '__plt' is used to store the 'pyplot' from matplotlib once it gets imported. Setting it to 'None' for now allows us to defer importing it until it's actually needed.
    __plt = None

    def __init__(self, model: FEModel3D, name: str, i_node: Node3D, j_node: Node3D, material_name: str, section_name: str, rotation: float = 0.0,
                 tension_only: bool = False, comp_only: bool = False) -> None:

        super().__init__(model, name, i_node, j_node, material_name, section_name, rotation, tension_only, comp_only)
        self.sub_members: dict[str, Member3D] = {}

    def __repr__(self) -> str:
        return f"PhysMember(name={self.name!r}, i_node={self.i_node.name!r}, j_node={self.j_node.name!r})"

    def descritize(self) -> None:
        """
        Subdivides the physical member into sub-members at each node along the physical member
        """

        # Clear out any old sub_members
        self.sub_members = {}

        # Start a new list of nodes along the member
        int_nodes: list[tuple[Node3D, float]] = []

        # Create a vector from the i-node to the j-node
        Xi, Yi, Zi = self.i_node.X, self.i_node.Y, self.i_node.Z
        Xj, Yj, Zj = self.j_node.X, self.j_node.Y, self.j_node.Z
        v_ij = array([Xj - Xi, Yj - Yi, Zj - Zi])
        L = norm(v_ij)

        # Guard against zero-length members
        if L == 0:
            return

        u = v_ij / L  # Unit vector along member axis

        # Add the i-node and j-node to the list
        int_nodes.append((self.i_node, 0.0))
        int_nodes.append((self.j_node, L))

        # Apex: a node is on the member when the angle between i->node and i->j is within
        # 1e-3 rad (~0.057 deg). Upstream uses a ~1e-12 perpendicular-distance test, which
        # misses nodes a few round-off units off the line in inch/foot models; Apex Member
        # Designer relies on this looser tolerance (matches its node-merge tolerance).
        angle_tol = 1e-3

        # Fast axis-aligned bounding box (AABB) prefilter to cull distant nodes quickly.
        # Must be at least as wide as the largest perpendicular offset `angle_tol` accepts.
        bb_tol = L * angle_tol + 1e-9 * (1.0 + L)
        xmin = min(Xi, Xj) - bb_tol
        xmax = max(Xi, Xj) + bb_tol
        ymin = min(Yi, Yj) - bb_tol
        ymax = max(Yi, Yj) + bb_tol
        zmin = min(Zi, Zj) - bb_tol
        zmax = max(Zi, Zj) + bb_tol

        # Step through each node in the model
        for node in self.model.nodes.values():

            # Skip the end nodes
            if node is self.i_node or node is self.j_node:
                continue

            # Bounding-box reject (very fast)
            if (
                node.X < xmin or node.X > xmax or
                node.Y < ymin or node.Y > ymax or
                node.Z < zmin or node.Z > zmax
            ):
                continue

            # Vector from i-node to this node
            dx = node.X - Xi
            dy = node.Y - Yi
            dz = node.Z - Zi

            # Parametric location along the member (projection onto axis)
            t = dx * u[0] + dy * u[1] + dz * u[2]
            if t <= 0.0:
                continue

            # Perpendicular distance from the member line
            px = dx - t * u[0]
            py = dy - t * u[1]
            pz = dz - t * u[2]
            d_perp = (px**2 + py**2 + pz**2) ** 0.5

            # Distance from the i-node; the node must lie short of the j-node
            dist = (t**2 + d_perp**2) ** 0.5
            if dist >= L:
                continue

            # Colinear within the angular tolerance
            if atan2(d_perp, t) <= angle_tol:
                int_nodes.append((node, dist))

        # Create a list of sorted intermediate nodes by distance from the i-node
        int_nodes = sorted(int_nodes, key=lambda x: x[1])

        # Break up the member into sub-members at each intermediate node
        for i in range(len(int_nodes) - 1):

            # Generate the sub-member's name (physical member name + a, b, c, etc.)
            name = self.name + chr(i+97)

            # Find the i and j nodes for the sub-member, and their positions along the physical
            # member's local x-axis
            i_node = int_nodes[i][0]
            j_node = int_nodes[i+1][0]
            xi = int_nodes[i][1]
            xj = int_nodes[i+1][1]

            # Create a new sub-member
            new_sub_member = Member3D(self.model, name, i_node, j_node, self.material.name, 
                                      self.section.name, self.rotation, self.tension_only, 
                                      self.comp_only)

            # Flag the sub-member as active
            for combo_name in self.model.load_combos.keys():
                new_sub_member.active[combo_name] = True

            # Apply end releases if applicable
            if i == 0:
                new_sub_member.Releases[0:6] = self.Releases[0:6]
            if i == len(int_nodes) - 2:
                new_sub_member.Releases[6:12] = self.Releases[6:12]

            # Add distributed to the sub-member
            for dist_load in self.DistLoads:

                # Find the start and end points of the distributed load in the physical member's
                # local coordinate system
                x1_load = dist_load[3]
                x2_load = dist_load[4]

                # Determine if the distributed load should be applied to this segment
                if x1_load <= xj and x2_load > xi: 

                    direction = dist_load[0]
                    w1 = dist_load[1]
                    w2 = dist_load[2]
                    case = dist_load[5]
                    self_weight = dist_load[6]

                    # Equation describing the load as a function of x
                    # Linear interpolation of distributed load
                    w = lambda x: (w2 - w1)/(x2_load - x1_load)*(x - x1_load) + w1

                    # Chop up the distributed load for the sub-member
                    if x1_load > xi:
                        x1 = x1_load - xi
                    else:
                        x1 = 0
                        w1 = w(xi)

                    if x2_load < xj:
                        x2 = x2_load - xi
                    else:
                        x2 = xj - xi
                        w2 = w(xj)

                    # Add the load to the sub-member
                    new_sub_member.DistLoads.append([direction, w1, w2, x1, x2, case, self_weight])

            # Add point loads to the sub-member
            for pt_load in self.PtLoads:

                direction = pt_load[0]
                P = pt_load[1]
                x = pt_load[2]
                case = pt_load[3]

                # Determine if the point load should be applied to this segment
                if x >= xi and x < xj or (isclose(x, xj) and isclose(xj, self.L())):

                    x = x - xi

                    # Add the load to the sub-member
                    new_sub_member.PtLoads.append([direction, P, x, case])

            # Add the new sub-member to the sub-member dictionary for this physical member
            self.sub_members[name] = new_sub_member

    def shear(self, Direction: Literal['Fy', 'Fz'], x: float, combo_name: str = 'Combo 1') -> float:
        """
        Returns the shear at a point along the member's length.

        Parameters
        ----------
        Direction : string
            The direction in which to find the shear. Must be one of the following:
                'Fy' = Shear acting on the local y-axis.
                'Fz' = Shear acting on the local z-axis.
        x : number
            The location at which to find the shear.
        combo_name : string
            The name of the load combination to get the results for (not the combination itself).
        """

        member, x_mod = self.find_member(x)
        return member.shear(Direction, x_mod, combo_name)

    def max_shear(self, Direction: Literal['Fy', 'Fz'], combo_tags: str | list[str] = 'Combo 1') -> float | tuple[float, str]:
        """
        Returns the maximum shear in the member for the given direction.

        Parameters
        ----------
        Direction : string
            The direction in which to find the maximum shear. Must be one of the following:
                'Fy' = Shear acting on the local y-axis
                'Fz' = Shear acting on the local z-axis
        combo_tags : str or list of str
            A single load combination name, or a list of combo tags.

        Returns
        -------
        float or tuple of (float, str)
            If a single combo name is provided, returns the maximum shear value.
            If a list of tags is provided, returns a tuple of the maximum shear
            value and the name of the governing load combination.
        """

        if isinstance(combo_tags, str):
            combo_names = [combo_tags]
        else:
            combo_names = [name for name, combo in self.model.load_combos.items()
                           if combo.combo_tags is not None and any(tag in combo.combo_tags for tag in combo_tags)]

        Vmax = None
        governing_combo = None
        for name in combo_names:
            for member in self.sub_members.values():
                V = member.max_shear(Direction, name)
                if Vmax is None or V > Vmax:
                    Vmax = V
                    governing_combo = name

        if Vmax is None:
            Vmax = 0
        if isinstance(combo_tags, list):
            return (Vmax, governing_combo)
        return Vmax

    def min_shear(self, Direction: Literal['Fy', 'Fz'], combo_tags: str | list[str] = 'Combo 1') -> float | tuple[float, str]:
        """
        Returns the minimum shear in the member for the given direction.

        Parameters
        ----------
        Direction : string
            The direction in which to find the minimum shear. Must be one of the following:
                'Fy' = Shear acting on the local y-axis
                'Fz' = Shear acting on the local z-axis
        combo_tags : str or list of str
            A single load combination name, or a list of combo tags.

        Returns
        -------
        float or tuple of (float, str)
            If a single combo name is provided, returns the minimum shear value.
            If a list of tags is provided, returns a tuple of the minimum shear
            value and the name of the governing load combination.
        """

        if isinstance(combo_tags, str):
            combo_names = [combo_tags]
        else:
            combo_names = [name for name, combo in self.model.load_combos.items()
                           if combo.combo_tags is not None and any(tag in combo.combo_tags for tag in combo_tags)]

        Vmin = None
        governing_combo = None
        for name in combo_names:
            for member in self.sub_members.values():
                V = member.min_shear(Direction, name)
                if Vmin is None or V < Vmin:
                    Vmin = V
                    governing_combo = name

        if Vmin is None:
            Vmin = 0
        if isinstance(combo_tags, list):
            return (Vmin, governing_combo)
        return Vmin

    def plot_shear(self, Direction: Literal['Fy', 'Fz'], combo_name: str | list[str] = 'Combo 1', n_points: int = 20,
                   figsize: tuple[float, float] = (7, 3)) -> None:
        """
        Plots the shear diagram for the member.

        Parameters
        ----------
        Direction : string
            The direction in which to plot the shear force. Must be one of the following:
                'Fy' = Shear in the local y-axis.
                'Fz' = Shear in the local z-axis.
        combo_name : string or list of strings
            A single load combination name, or a list of combo tags. When a
            list of tags is provided, each matching combo is plotted and a
            max/min envelope is shown.
        n_points: int
            The number of points used to generate the plot
        figsize : tuple of (float, float)
            Figure size in inches as (width, height).
        """

        # Import 'pyplot' if not already done
        if PhysMember.__plt is None:
            from matplotlib import pyplot as plt
            PhysMember.__plt = plt

        if isinstance(combo_name, str):
            combo_names = [combo_name]
        else:
            combo_names = [name for name, combo in self.model.load_combos.items()
                           if combo.combo_tags is not None and any(tag in combo.combo_tags for tag in combo_name)]

        fig, ax = PhysMember.__plt.subplots(figsize=figsize)
        ax.axhline(0, color='black', lw=1)
        ax.grid()

        if len(combo_names) == 1:
            x, V = self.shear_array(Direction, n_points, combo_names[0])
            ax.plot(x, V)
            ax.set_title('Member ' + self.name + '\n' + combo_names[0])
        else:
            env_max = None
            env_min = None
            for name in combo_names:
                x, V = self.shear_array(Direction, n_points, name)
                env_max = V if env_max is None else maximum(env_max, V)
                env_min = V if env_min is None else minimum(env_min, V)
            ax.plot(x, env_max, color='green', lw=2, label='Max Envelope')
            ax.plot(x, env_min, color='red', lw=2, label='Min Envelope')
            ax.legend(fontsize='small')
            ax.set_title('Member ' + self.name + '\nEnvelope')

        ax.set_ylabel(f'Shear ({Direction})')
        ax.set_xlabel('Location')
        PhysMember.__plt.show()

    def shear_array(self, Direction: Literal['Fy', 'Fz'], n_points: int, combo_name='Combo 1', x_array=None) -> NDArray[float64]:
        """
        Returns the array of the shear in the physical member for the given direction

        Parameters
        ----------
        Direction : string
            The direction to plot the shear for. Must be one of the following:
                'Fy' = Shear acting on the local y-axis.
                'Fz' = Shear acting on the local z-axis.
        n_points: int
            The number of points in the array to generate over the full length of the member.
        combo_name : string
            The name of the load combination to get the results for (not the load combination itself).
        x_array : array = None
            A custom array of x values that may be provided by the user, otherwise an array is generated. Values must be provided in local member coordinates (between 0 and L) and be in ascending order
        """

        # `v_array2` will be used to store the shear values for the overall member
        v_array2 = empty((2, 1))

        # Create an array of locations along the physical member to obtain results at
        L = self.L()
        if x_array is None:
            x_array = linspace(0, L, n_points)
        else:
            if any(x_array < 0) or any(x_array > L):
                raise ValueError(f"All x values must be in the range 0 to {L}")

        # Step through each submember in the physical member
        x_o = 0
        for i, submember in enumerate(self.sub_members.values()):

            # Segment the submember into segments with mathematically continuous loads if not already done
            if submember._solved_combo is None or combo_name != submember._solved_combo.name:
                submember._segment_member(combo_name)
                submember._solved_combo = self.model.load_combos[combo_name]

            # Check if this is the last submember
            if i == len(self.sub_members.values()) - 1:

                # Find any points from `x_array` that lie along this submember
                filter = (x_array >= x_o) & (x_array <= x_o + submember.L())

            # Not the last submember
            else:

                # Find any points from `x_array` that lie along this submember
                filter = (x_array >= x_o) & (x_array < x_o + submember.L())

            x_subm_array = x_array[filter] - x_o

            # Check which axis is of interest
            if Direction == 'Fz':
                v_array = self._extract_vector_results(submember.SegmentsY, x_subm_array, 'shear')
            elif Direction == 'Fy':
                v_array = self._extract_vector_results(submember.SegmentsZ, x_subm_array, 'shear')
            else:
                raise ValueError(f"Direction must be 'Fy' or 'Fz'. {Direction} was given.")

            # Adjust from the submember's coordinate system to the physical member's coordinate system
            v_array[0] = [x_o + x for x in v_array[0]]

            # Add the submember shear values to the overall member shear values in `v_array2`
            if i != 0:
                v_array2 = hstack((v_array2, v_array))
            else:
                v_array2 = v_array

            # Get the starting position of the next submember
            x_o += submember.L()

        # Return the results
        return v_array2

    def moment(self, Direction: Literal['My', 'Mz'], x: float, combo_name: str = 'Combo 1') -> float:
        """
        Returns the moment at a point along the member's length

        Parameters
        ----------
        Direction : string
            The direction in which to find the moment. Must be one of the following:
                'My' = Moment about the local y-axis.
                'Mz' = moment about the local z-axis.
        x : number
            The location at which to find the moment.
        combo_name : string
            The name of the load combination to get the results for (not the load combination itself).
        """

        member, x_mod = self.find_member(x)
        return member.moment(Direction, x_mod, combo_name)

    def max_moment(self, Direction: Literal['My', 'Mz'], combo_tags: str | list[str] = 'Combo 1') -> float | tuple[float, str]:
        """
        Returns the maximum moment in the member for the given direction.

        Parameters
        ----------
        Direction : string
            The direction in which to find the maximum moment. Must be one of the following:
                'My' = Moment about the local y-axis.
                'Mz' = Moment about the local z-axis.
        combo_tags : str or list of str
            A single load combination name, or a list of combo tags.

        Returns
        -------
        float or tuple of (float, str)
            If a single combo name is provided, returns the maximum moment value.
            If a list of tags is provided, returns a tuple of the maximum moment
            value and the name of the governing load combination.
        """

        if isinstance(combo_tags, str):
            combo_names = [combo_tags]
        else:
            combo_names = [name for name, combo in self.model.load_combos.items()
                           if combo.combo_tags is not None and any(tag in combo.combo_tags for tag in combo_tags)]

        Mmax = None
        governing_combo = None
        for name in combo_names:
            for member in self.sub_members.values():
                M = member.max_moment(Direction, name)
                if Mmax is None or M > Mmax:
                    Mmax = M
                    governing_combo = name

        if Mmax is None:
            Mmax = 0
        if isinstance(combo_tags, list):
            return (Mmax, governing_combo)
        return Mmax

    def min_moment(self, Direction: Literal['My', 'Mz'], combo_tags: str | list[str] = 'Combo 1') -> float | tuple[float, str]:
        """
        Returns the minimum moment in the member for the given direction.

        Parameters
        ----------
        Direction : string
            The direction in which to find the minimum moment. Must be one of the following:
                'My' = Moment about the local y-axis.
                'Mz' = Moment about the local z-axis.
        combo_tags : str or list of str
            A single load combination name, or a list of combo tags.

        Returns
        -------
        float or tuple of (float, str)
            If a single combo name is provided, returns the minimum moment value.
            If a list of tags is provided, returns a tuple of the minimum moment
            value and the name of the governing load combination.
        """

        if isinstance(combo_tags, str):
            combo_names = [combo_tags]
        else:
            combo_names = [name for name, combo in self.model.load_combos.items()
                           if combo.combo_tags is not None and any(tag in combo.combo_tags for tag in combo_tags)]

        Mmin = None
        governing_combo = None
        for name in combo_names:
            for member in self.sub_members.values():
                M = member.min_moment(Direction, name)
                if Mmin is None or M < Mmin:
                    Mmin = M
                    governing_combo = name

        if Mmin is None:
            Mmin = 0
        if isinstance(combo_tags, list):
            return (Mmin, governing_combo)
        return Mmin

    def plot_moment(self, Direction: Literal['My', 'Mz'], combo_name: str | list[str] = 'Combo 1', n_points: int = 20,
                    figsize: tuple[float, float] = (7, 3)) -> None:
        """
        Plots the moment diagram for the member.

        Parameters
        ----------
        Direction : string
            The direction in which to plot the moment. Must be one of the following:
                'My' = Moment about the local y-axis.
                'Mz' = Moment about the local z-axis.
        combo_name : string or list of strings
            A single load combination name, or a list of combo tags. When a
            list of tags is provided, each matching combo is plotted and a
            max/min envelope is shown.
        n_points: int
            The number of points used to generate the plot
        figsize : tuple of (float, float)
            Figure size in inches as (width, height).
        """

        # Import 'pyplot' if not already done
        if PhysMember.__plt is None:
            from matplotlib import pyplot as plt
            PhysMember.__plt = plt

        if isinstance(combo_name, str):
            combo_names = [combo_name]
        else:
            combo_names = [name for name, combo in self.model.load_combos.items()
                           if combo.combo_tags is not None and any(tag in combo.combo_tags for tag in combo_name)]

        fig, ax = PhysMember.__plt.subplots(figsize=figsize)
        ax.axhline(0, color='black', lw=1)
        ax.grid()

        if len(combo_names) == 1:
            x, M = self.moment_array(Direction, n_points, combo_names[0])
            ax.plot(x, M)
            ax.set_title('Member ' + self.name + '\n' + combo_names[0])
        else:
            env_max = None
            env_min = None
            for name in combo_names:
                x, M = self.moment_array(Direction, n_points, name)
                env_max = M if env_max is None else maximum(env_max, M)
                env_min = M if env_min is None else minimum(env_min, M)
            ax.plot(x, env_max, color='green', lw=2, label='Max Envelope')
            ax.plot(x, env_min, color='red', lw=2, label='Min Envelope')
            ax.legend(fontsize='small')
            ax.set_title('Member ' + self.name + '\nEnvelope')

        ax.set_ylabel(f'Moment ({Direction})')
        ax.set_xlabel('Location')
        PhysMember.__plt.show()

    def moment_array(self, Direction: Literal['My', 'Mz'], n_points: int, combo_name='Combo 1', x_array=None) -> NDArray[float64]:
        """
        Returns the array of the moment in the physical member for the given direction

        Parameters
        ----------
        Direction : string
            The direction to plot the moment for. Must be one of the following:
                'My' = Moment acting about the local y-axis (usually the weak-axis).
                'Mz' = Moment acting about the local z-axis (usually the strong-axis).
        n_points: int
            The number of points in the array to generate over the full length of the member.
        combo_name : string
            The name of the load combination to get the results for (not the load combination itself).
        x_array : array = None
            A custom array of x values that may be provided by the user, otherwise an array is generated.
            Values must be provided in local member coordinates (between 0 and L) and be in ascending order
        """

        # `m_array2` will be used to store the moment values for the overall member
        m_array2 = empty((2, 1))

        # Create an array of locations along the physical member to obtain results at
        L = self.L()
        if x_array is None:
            x_array = linspace(0, L, n_points)
        else:
            if any(x_array < 0) or any(x_array > L):
                raise ValueError(f"All x values must be in the range 0 to {L}")

        # Step through each submember in the physical member
        x_o = 0
        for i, submember in enumerate(self.sub_members.values()):

            # Segment the submember into segments with mathematically continuous loads if not already done
            if submember._solved_combo is None or combo_name != submember._solved_combo.name:
                submember._segment_member(combo_name)
                submember._solved_combo = self.model.load_combos[combo_name]

            # Check if this is the last submember
            if i == len(self.sub_members.values()) - 1:

                # Find any points from `x_array` that lie along this submember
                filter = (x_array >= x_o) & (x_array <= x_o + submember.L())

            # Not the last submember
            else:

                # Find any points from `x_array` that lie along this submember
                filter = (x_array >= x_o) & (x_array < x_o + submember.L())

            x_subm_array = x_array[filter] - x_o

            # Check if second-order effects should be included in sampled moments
            if self.model.solution == 'P-Delta':
                PDelta = True
            elif self.model.solution == 'Pushover':
                PDelta = getattr(self.model, '_pushover_P_Delta', False)
            else:
                PDelta = False

            # Check which axis is of interest
            if Direction == 'My':
                m_array = self._extract_vector_results(submember.SegmentsY, x_subm_array, 'moment', PDelta)
            elif Direction == 'Mz':
                m_array = self._extract_vector_results(submember.SegmentsZ, x_subm_array, 'moment', PDelta)
            else:
                raise ValueError(f"Direction must be 'My' or 'Mz'. {Direction} was given.")

            # Adjust from the submember's coordinate system to the physical member's coordinate system
            m_array[0] = [x_o + x for x in m_array[0]]

            # Add the submember moment values to the overall member shear values in `m_array2`
            if i != 0:
                m_array2 = hstack((m_array2, m_array))
            else:
                m_array2 = m_array

            # Get the starting position of the next submember
            x_o += submember.L()

        # Return the results
        return m_array2

    def torque(self, x: float, combo_name: str = 'Combo 1') -> float:
        """
        Returns the torsional moment at a point along the member's length
        
        Parameters
        ----------
        x : number
            The location at which to find the torque
        combo_name : string
            The name of the load combination to get the results for (not the load combination itself).
        """
        
        member, x_mod = self.find_member(x)
        return member.torque(x_mod, combo_name)

    def max_torque(self, combo_tags: str | list[str] = 'Combo 1') -> float | tuple[float, str]:
        """
        Returns the maximum torsional moment in the member.

        Parameters
        ----------
        combo_tags : str or list of str
            A single load combination name, or a list of combo tags.

        Returns
        -------
        float or tuple of (float, str)
            If a single combo name is provided, returns the maximum torque value.
            If a list of tags is provided, returns a tuple of the maximum torque
            value and the name of the governing load combination.
        """

        if isinstance(combo_tags, str):
            combo_names = [combo_tags]
        else:
            combo_names = [name for name, combo in self.model.load_combos.items()
                           if combo.combo_tags is not None and any(tag in combo.combo_tags for tag in combo_tags)]

        Tmax = None
        governing_combo = None
        for name in combo_names:
            for member in self.sub_members.values():
                T = member.max_torque(name)
                if Tmax is None or T > Tmax:
                    Tmax = T
                    governing_combo = name

        if Tmax is None:
            Tmax = 0
        if isinstance(combo_tags, list):
            return (Tmax, governing_combo)
        return Tmax

    def min_torque(self, combo_tags: str | list[str] = 'Combo 1') -> float | tuple[float, str]:
        """
        Returns the minimum torsional moment in the member.

        Parameters
        ----------
        combo_tags : str or list of str
            A single load combination name, or a list of combo tags.

        Returns
        -------
        float or tuple of (float, str)
            If a single combo name is provided, returns the minimum torque value.
            If a list of tags is provided, returns a tuple of the minimum torque
            value and the name of the governing load combination.
        """

        if isinstance(combo_tags, str):
            combo_names = [combo_tags]
        else:
            combo_names = [name for name, combo in self.model.load_combos.items()
                           if combo.combo_tags is not None and any(tag in combo.combo_tags for tag in combo_tags)]

        Tmin = None
        governing_combo = None
        for name in combo_names:
            for member in self.sub_members.values():
                T = member.min_torque(name)
                if Tmin is None or T < Tmin:
                    Tmin = T
                    governing_combo = name

        if Tmin is None:
            Tmin = 0
        if isinstance(combo_tags, list):
            return (Tmin, governing_combo)
        return Tmin

    def plot_torque(self, combo_name: str | list[str] = 'Combo 1', n_points: int = 20,
                    figsize: tuple[float, float] = (7, 3)) -> None:
        """
        Plots the torque diagram for the member.

        Parameters
        ----------
        combo_name : string or list of strings
            A single load combination name, or a list of combo tags. When a
            list of tags is provided, each matching combo is plotted and a
            max/min envelope is shown.
        n_points: int
            The number of points used to generate the plot
        figsize : tuple of (float, float)
            Figure size in inches as (width, height).
        """

        # Import 'pyplot' if not already done
        if PhysMember.__plt is None:
            from matplotlib import pyplot as plt
            PhysMember.__plt = plt

        if isinstance(combo_name, str):
            combo_names = [combo_name]
        else:
            combo_names = [name for name, combo in self.model.load_combos.items()
                           if combo.combo_tags is not None and any(tag in combo.combo_tags for tag in combo_name)]

        fig, ax = PhysMember.__plt.subplots(figsize=figsize)
        ax.axhline(0, color='black', lw=1)
        ax.grid()

        if len(combo_names) == 1:
            x, T = self.torque_array(n_points, combo_names[0])
            ax.plot(x, T)
            ax.set_title('Member ' + self.name + '\n' + combo_names[0])
        else:
            env_max = None
            env_min = None
            for name in combo_names:
                x, T = self.torque_array(n_points, name)
                env_max = T if env_max is None else maximum(env_max, T)
                env_min = T if env_min is None else minimum(env_min, T)
            ax.plot(x, env_max, color='green', lw=2, label='Max Envelope')
            ax.plot(x, env_min, color='red', lw=2, label='Min Envelope')
            ax.legend(fontsize='small')
            ax.set_title('Member ' + self.name + '\nEnvelope')

        ax.set_ylabel('Torque (Mx; Warping Torsion Not Included)')
        ax.set_xlabel('Location')
        PhysMember.__plt.show()

    def torque_array(self, n_points: int, combo_name='Combo 1', x_array=None) -> NDArray[float64]:
        """
        Returns the array of the torque in the physical member.

        Parameters
        ----------
        n_points: int
            The number of points in the array to generate over the full length of the member.
        combo_name : string
            The name of the load combination to get the results for (not the load combination itself).
        x_array : array = None
            A custom array of x values that may be provided by the user, otherwise an array is generated. Values must be provided in local member coordinates (between 0 and L) and be in ascending order
        """

        # `t_array2` will be used to store the torque values for the overall member
        t_array2 = empty((2, 1))

        # Create an array of locations along the physical member to obtain results at
        L = self.L()
        if x_array is None:
            x_array = linspace(0, L, n_points)
        else:
            if any(x_array < 0) or any(x_array > L):
                raise ValueError(f"All x values must be in the range 0 to {L}")

        # Step through each submember in the physical member
        x_o = 0
        for i, submember in enumerate(self.sub_members.values()):

            # Segment the submember into segments with mathematically continuous loads if not already done
            if submember._solved_combo is None or combo_name != submember._solved_combo.name:
                submember._segment_member(combo_name)
                submember._solved_combo = self.model.load_combos[combo_name]

            # Check if this is the last submember
            if i == len(self.sub_members.values()) - 1:

                # Find any points from `x_array` that lie along this submember
                filter = (x_array >= x_o) & (x_array <= x_o + submember.L())

            # Not the last submember
            else:

                # Find any points from `x_array` that lie along this submember
                # x_subm_array = [x - x_o for x in x_array if x >= x_o and x < x_o + submember.L()]
                filter = (x_array >= x_o) & (x_array < x_o + submember.L())

            x_subm_array = x_array[filter] - x_o

            # Check which axis is of interest
            t_array = self._extract_vector_results(submember.SegmentsX, x_subm_array, 'torque')

            # Adjust from the submember's coordinate system to the physical member's coordinate system
            t_array[0] = [x_o + x for x in t_array[0]]

            # Add the submember torque values to the overall member shear values in `t_array2`
            if i != 0:
                t_array2 = hstack((t_array2, t_array))
            else:
                t_array2 = t_array

            # Get the starting position of the next submember
            x_o += submember.L()

        # Return the results
        return t_array2

    def axial(self, x: float, combo_name: str = 'Combo 1') -> float:
        """
        Returns the axial force at a point along the member's length.
        
        Parameters
        ----------
        x : number
            The location at which to find the axial force.
        combo_name : string
            The name of the load combination to get the results for (not the load combination itself).
        """

        member, x_mod = self.find_member(x)
        return member.axial(x_mod, combo_name)

    def max_axial(self, combo_tags: str | list[str] = 'Combo 1') -> float | tuple[float, str]:
        """
        Returns the maximum axial force in the member.

        Parameters
        ----------
        combo_tags : str or list of str
            A single load combination name, or a list of combo tags.

        Returns
        -------
        float or tuple of (float, str)
            If a single combo name is provided, returns the maximum axial value.
            If a list of tags is provided, returns a tuple of the maximum axial
            value and the name of the governing load combination.
        """

        if isinstance(combo_tags, str):
            combo_names = [combo_tags]
        else:
            combo_names = [name for name, combo in self.model.load_combos.items()
                           if combo.combo_tags is not None and any(tag in combo.combo_tags for tag in combo_tags)]

        Pmax = None
        governing_combo = None
        for name in combo_names:
            for member in self.sub_members.values():
                P = member.max_axial(name)
                if Pmax is None or P > Pmax:
                    Pmax = P
                    governing_combo = name

        if Pmax is None:
            Pmax = 0
        if isinstance(combo_tags, list):
            return (Pmax, governing_combo)
        return Pmax

    def min_axial(self, combo_tags: str | list[str] = 'Combo 1') -> float | tuple[float, str]:
        """
        Returns the minimum axial force in the member.

        Parameters
        ----------
        combo_tags : str or list of str
            A single load combination name, or a list of combo tags.

        Returns
        -------
        float or tuple of (float, str)
            If a single combo name is provided, returns the minimum axial value.
            If a list of tags is provided, returns a tuple of the minimum axial
            value and the name of the governing load combination.
        """

        if isinstance(combo_tags, str):
            combo_names = [combo_tags]
        else:
            combo_names = [name for name, combo in self.model.load_combos.items()
                           if combo.combo_tags is not None and any(tag in combo.combo_tags for tag in combo_tags)]

        Pmin = None
        governing_combo = None
        for name in combo_names:
            for member in self.sub_members.values():
                P = member.min_axial(name)
                if Pmin is None or P < Pmin:
                    Pmin = P
                    governing_combo = name

        if Pmin is None:
            Pmin = 0
        if isinstance(combo_tags, list):
            return (Pmin, governing_combo)
        return Pmin

    def plot_axial(self, combo_name: str | list[str] = 'Combo 1', n_points: int = 20,
                   figsize: tuple[float, float] = (7, 3)) -> None:
        """
        Plots the axial force diagram for the member.

        Parameters
        ----------
        combo_name : string or list of strings
            A single load combination name, or a list of combo tags. When a
            list of tags is provided, each matching combo is plotted and a
            max/min envelope is shown.
        n_points: int
            The number of points used to generate the plot
        figsize : tuple of (float, float)
            Figure size in inches as (width, height).
        """

        # Import 'pyplot' if not already done
        if PhysMember.__plt is None:
            from matplotlib import pyplot as plt
            PhysMember.__plt = plt

        if isinstance(combo_name, str):
            combo_names = [combo_name]
        else:
            combo_names = [name for name, combo in self.model.load_combos.items()
                           if combo.combo_tags is not None and any(tag in combo.combo_tags for tag in combo_name)]

        fig, ax = PhysMember.__plt.subplots(figsize=figsize)
        ax.axhline(0, color='black', lw=1)
        ax.grid()

        if len(combo_names) == 1:
            x, P = self.axial_array(n_points, combo_names[0])
            ax.plot(x, P)
            ax.set_title('Member ' + self.name + '\n' + combo_names[0])
        else:
            env_max = None
            env_min = None
            for name in combo_names:
                x, P = self.axial_array(n_points, name)
                env_max = P if env_max is None else maximum(env_max, P)
                env_min = P if env_min is None else minimum(env_min, P)
            ax.plot(x, env_max, color='green', lw=2, label='Max Envelope')
            ax.plot(x, env_min, color='red', lw=2, label='Min Envelope')
            ax.legend(fontsize='small')
            ax.set_title('Member ' + self.name + '\nEnvelope')

        ax.set_ylabel('Axial (Fx)')
        ax.set_xlabel('Location')
        PhysMember.__plt.show()

    def axial_array(self, n_points: int, combo_name='Combo 1', x_array=None) -> NDArray[float64]:
        """
        Returns the array of the axial force in the physical member.

        Parameters
        ----------
        n_points: int
            The number of points in the array to generate over the full length of the member.
        combo_name : string
            The name of the load combination to get the results for (not the load combination itself).
        x_array : array = None
            A custom array of x values that may be provided by the user, otherwise an array is generated. Values must be provided in local member coordinates (between 0 and L) and be in ascending order
        """

        # `a_array2` will be used to store the axial force values for the overall member
        a_array2 = empty((2, 1))

        # Create an array of locations along the physical member to obtain results at
        L = self.L()
        if x_array is None:
            x_array = linspace(0, L, n_points)
        else:
            if any(x_array < 0) or any(x_array > L):
                raise ValueError(f"All x values must be in the range 0 to {L}")

        # Step through each submember in the physical member
        x_o = 0
        for i, submember in enumerate(self.sub_members.values()):

            # Segment the submember into segments with mathematically continuous loads if not already done
            if submember._solved_combo is None or combo_name != submember._solved_combo.name:
                submember._segment_member(combo_name)
                submember._solved_combo = self.model.load_combos[combo_name]

            # Check if this is the last submember
            if i == len(self.sub_members.values()) - 1:

                # Find any points from `x_array` that lie along this submember
                filter = (x_array >= x_o) & (x_array <= x_o + submember.L())

            # Not the last submember
            else:

                # Find any points from `x_array` that lie along this submember
                filter = (x_array >= x_o) & (x_array < x_o + submember.L())

            x_subm_array = x_array[filter] - x_o

            # Check which axis is of interest
            a_array = self._extract_vector_results(submember.SegmentsZ, x_subm_array, 'axial')

            # Adjust from the submember's coordinate system to the physical member's coordinate system
            a_array[0] = [x_o + x for x in a_array[0]]

            # Add the submember axial values to the overall member shear values in `a_array2`
            if i != 0:
                a_array2 = hstack((a_array2, a_array))
            else:
                a_array2 = a_array

            # Get the starting position of the next submember
            x_o += submember.L()
        
        # Return the results
        return a_array2

    def deflection(self, Direction: Literal['dx', 'dy', 'dz'], x: float, combo_name: str = 'Combo 1') -> float:
        """
        Returns the deflection at a point along the member's length.
        
        Parameters
        ----------
        Direction : string
            The direction in which to find the deflection. Must be one of the following:
                'dx' = Deflection in the local x-axis.
                'dy' = Deflection in the local y-axis.
                'dz' = Deflection in the local z-axis.
        x : number
            The location at which to find the deflection.
        combo_name : string
            The name of the load combination to get the results for (not the load combination itself).
        """

        member, x_mod = self.find_member(x)
        return member.deflection(Direction, x_mod, combo_name)

    def max_deflection(self, Direction: Literal['dx', 'dy', 'dz'], combo_tags: str | list[str] = 'Combo 1') -> float | tuple[float, str]:
        """
        Returns the maximum deflection in the member.

        Parameters
        ----------
        Direction : {'dx', 'dy', 'dz'}
            The direction in which to find the maximum deflection.
        combo_tags : str or list of str
            A single load combination name, or a list of combo tags.

        Returns
        -------
        float or tuple of (float, str)
            If a single combo name is provided, returns the maximum deflection.
            If a list of tags is provided, returns a tuple of the maximum
            deflection and the name of the governing load combination.
        """

        if isinstance(combo_tags, str):
            combo_names = [combo_tags]
        else:
            combo_names = [name for name, combo in self.model.load_combos.items()
                           if combo.combo_tags is not None and any(tag in combo.combo_tags for tag in combo_tags)]

        dmax = None
        governing_combo = None
        for name in combo_names:
            for member in self.sub_members.values():
                d = member.max_deflection(Direction, name)
                if dmax is None or d > dmax:
                    dmax = d
                    governing_combo = name

        if dmax is None:
            dmax = 0
        if isinstance(combo_tags, list):
            return (dmax, governing_combo)
        return dmax

    def min_deflection(self, Direction: Literal['dx', 'dy', 'dz'], combo_tags: str | list[str] = 'Combo 1') -> float | tuple[float, str]:
        """
        Returns the minimum deflection in the member.

        Parameters
        ----------
        Direction : {'dx', 'dy', 'dz'}
            The direction in which to find the minimum deflection.
        combo_tags : str or list of str
            A single load combination name, or a list of combo tags.

        Returns
        -------
        float or tuple of (float, str)
            If a single combo name is provided, returns the minimum deflection.
            If a list of tags is provided, returns a tuple of the minimum
            deflection and the name of the governing load combination.
        """

        if isinstance(combo_tags, str):
            combo_names = [combo_tags]
        else:
            combo_names = [name for name, combo in self.model.load_combos.items()
                           if combo.combo_tags is not None and any(tag in combo.combo_tags for tag in combo_tags)]

        dmin = None
        governing_combo = None
        for name in combo_names:
            for member in self.sub_members.values():
                d = member.min_deflection(Direction, name)
                if dmin is None or d < dmin:
                    dmin = d
                    governing_combo = name

        if dmin is None:
            dmin = 0
        if isinstance(combo_tags, list):
            return (dmin, governing_combo)
        return dmin

    def rel_deflection(self, Direction: Literal['dx', 'dy', 'dz'], x: float, combo_name: str = 'Combo 1') -> float:
        """
        Returns the relative deflection at a point along the member's length
        
        Parameters
        ----------

        Direction : string
            The direction in which to find the relative deflection. Must be one of the following:
                'dy' = Deflection in the local y-axis
                'dz' = Deflection in the local x-axis
        x : number
            The location at which to find the relative deflection
        combo_name : string
            The name of the load combination to get the results for (not the combination itself).
        """
        
        member, x_mod = self.find_member(x)
        return member.rel_deflection(Direction, x_mod, combo_name)

    def plot_deflection(self, Direction: Literal['dx', 'dy', 'dz'], combo_name: str | list[str] = 'Combo 1', n_points: int = 20,
                        figsize: tuple[float, float] = (7, 3)) -> None:
        """
        Plots the deflection diagram for the member.

        Parameters
        ----------
        Direction : string
            The direction in which to plot the deflection. Must be one of the following:
                'dy' = Deflection in the local y-axis.
                'dz' = Deflection in the local z-axis.
        combo_name : string or list of strings
            A single load combination name, or a list of combo tags. When a
            list of tags is provided, each matching combo is plotted and a
            max/min envelope is shown.
        n_points: int
            The number of points used to generate the plot
        figsize : tuple of (float, float)
            Figure size in inches as (width, height).
        """

        # Import 'pyplot' if not already done
        if PhysMember.__plt is None:
            from matplotlib import pyplot as plt
            PhysMember.__plt = plt

        if isinstance(combo_name, str):
            combo_names = [combo_name]
        else:
            combo_names = [name for name, combo in self.model.load_combos.items()
                           if combo.combo_tags is not None and any(tag in combo.combo_tags for tag in combo_name)]

        fig, ax = PhysMember.__plt.subplots(figsize=figsize)
        ax.axhline(0, color='black', lw=1)
        ax.grid()

        if len(combo_names) == 1:
            x, d = self.deflection_array(Direction, n_points, combo_names[0])
            ax.plot(x, d)
            ax.set_title('Member ' + self.name + '\n' + combo_names[0])
        else:
            env_max = None
            env_min = None
            for name in combo_names:
                x, d = self.deflection_array(Direction, n_points, name)
                env_max = d if env_max is None else maximum(env_max, d)
                env_min = d if env_min is None else minimum(env_min, d)
            ax.plot(x, env_max, color='green', lw=2, label='Max Envelope')
            ax.plot(x, env_min, color='red', lw=2, label='Min Envelope')
            ax.legend(fontsize='small')
            ax.set_title('Member ' + self.name + '\nEnvelope')

        ax.set_ylabel(f'Deflection ({Direction})')
        ax.set_xlabel('Location')
        PhysMember.__plt.show()

    def deflection_array(self, Direction: Literal['dx', 'dy', 'dz'], n_points: int, combo_name='Combo 1', x_array=None) -> NDArray[float64]:
        """
        Returns the array of the deflection in the physical member for the given direction

        Parameters
        ----------
        Direction : string
            The direction to plot the deflection for. Must be one of the following:
                'dx' = Deflection in the local x-direction (axial deflection)
                'dy' = Deflection in the local y-direction (usually the strong-axis).
                'dz' = Deflection in the local z-direction (usually the weak-axis).
        n_points: int
            The number of points in the array to generate over the full length of the member.
        combo_name : string
            The name of the load combination to get the results for (not the load combination itself).
        x_array : array = None
            A custom array of x values that may be provided by the user, otherwise an array is generated. Values must be provided in local member coordinates (between 0 and L) and be in ascending order
        """

        # `d_array2` will be used to store the deflection values for the overall member
        d_array2 = empty((2, 1))

        # Create an array of locations along the physical member to obtain results at
        L = self.L()
        if x_array is None:
            # Create an array of evenly spaced points
            x_array = linspace(0, L, n_points)
        else:
            # Ensure the requested points are within the member
            if any(x_array < 0) or any(x_array > L):
                raise ValueError(f"All x values must be in the range 0 to {L}")

        # Step through each submember in the physical member
        x_o = 0
        for i, submember in enumerate(self.sub_members.values()):

            # Segment the submember into segments with mathematically continuous loads if not already done
            if submember._solved_combo is None or combo_name != submember._solved_combo.name:
                submember._segment_member(combo_name)
                submember._solved_combo = self.model.load_combos[combo_name]

            # Check if this is the last submember
            if i == len(self.sub_members.values()) - 1:

                # Find any points from `x_array` that lie along this submember
                filter = (x_array >= x_o) & (x_array <= x_o + submember.L())

            # Not the last submember
            else:

                # Find any points from `x_array` that lie along this submember
                filter = (x_array >= x_o) & (x_array < x_o + submember.L())

            x_subm_array = x_array[filter] - x_o

            # Check if second-order effects should be included in sampled deflections
            if self.model.solution == 'P-Delta':
                PDelta = True
            elif self.model.solution == 'Pushover':
                PDelta = getattr(self.model, '_pushover_P_Delta', False)
            else:
                PDelta = False

            # An inactive submember (e.g. a slack tension-only member) carries no
            # internal forces, so it stays straight between its end nodes rather
            # than bending. Use the linear interpolation of its end-node
            # displacements, which it rides along with, instead of a segment-based
            # bending shape (see issue #317).
            if not submember.active[combo_name]:
                d_loc = submember.d(combo_name)
                if Direction == 'dx':
                    di, dj = d_loc[0, 0], d_loc[6, 0]
                elif Direction == 'dy':
                    di, dj = d_loc[1, 0], d_loc[7, 0]
                elif Direction == 'dz':
                    di, dj = d_loc[2, 0], d_loc[8, 0]
                else:
                    raise ValueError(f"Direction must be 'dx', 'dy' or 'dz'. {Direction} was given.")
                L_subm = submember.L()
                d_array = array([x_subm_array, di + (dj - di) * x_subm_array / L_subm])

            # Check which axis is of interest
            elif Direction == 'dx':
                d_array = self._extract_vector_results(submember.SegmentsZ, x_subm_array, 'axial_deflection')
            elif Direction == 'dy':
                d_array = self._extract_vector_results(submember.SegmentsZ, x_subm_array, 'deflection', PDelta)
            elif Direction == 'dz':
                d_array = self._extract_vector_results(submember.SegmentsY, x_subm_array, 'deflection', PDelta)
            else:
                raise ValueError(f"Direction must be 'dy' or 'dz'. {Direction} was given.")

            # Adjust from the submember's coordinate system to the physical member's coordinate system
            d_array[0] = [x_o + x for x in d_array[0]]

            # Add the submember deflection values to the overall member shear values in `d_array2`
            if i != 0:
                d_array2 = hstack((d_array2, d_array))
            else:
                d_array2 = d_array

            # Get the starting position of the next submember
            x_o += submember.L()

        # Return the results
        return d_array2

    def find_member(self, x: float) -> tuple[Member3D, float]:
        """
        Returns the sub-member that the physical member's local point 'x' lies on, and 'x' modified for that sub-member's local coordinate system.
        """

        # Initialize a summation of sub-member lengths
        L = 0

        # Step through each sub-member (in order from start to end)
        for i, member in enumerate(self.sub_members.values()):

            # Sum the sub-member's length
            L += member.L()

            # Check if 'x' lies on this sub-member
            if x < L or (isclose(x, L) and i == len(self.sub_members.values()) - 1):

                # Return the sub-member, and a modified value for 'x' relative to the sub-member's
                # i-node
                return member, x - (L - member.L())

                # Exit the 'for' loop
                break
        else:
            raise ValueError(f"Location x={x} does not lie on this member")

    def get_all_forces_array(self, combo_names: list[str], n_points: int = 20, x_array=None) -> dict[str, NDArray[float64]]:
        """
        Extracts all forces, moments, and deflections for multiple combos
        and returns them as stacked arrays for vectorized processing.

        Parameters
        ----------
        combo_names : List[str]
            List of load combination names
        n_points : int
            Number of points per array (default 20). Ignored if x_array is provided.
        x_array : array = None
            A custom array of x values that may be provided by the user, otherwise an array
            is generated. Values must be provided in local member coordinates (between 0 and L)
            and be in ascending order.

        Returns
        -------
        Dict[str, NDArray[float64]]
            Dictionary with keys 'x', 'Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz', 'dx', 'dy', 'dz'
            - 'x': x-coordinates along the member, shape (n_points,)
            - 'Fx': axial force, shape (n_combos, n_points)
            - 'Fy': shear force in local y-axis, shape (n_combos, n_points)
            - 'Fz': shear force in local z-axis, shape (n_combos, n_points)
            - 'Mx': torsional moment (torque), shape (n_combos, n_points)
            - 'My': bending moment about local y-axis, shape (n_combos, n_points)
            - 'Mz': bending moment about local z-axis, shape (n_combos, n_points)
            - 'dx': axial deflection, shape (n_combos, n_points)
            - 'dy': deflection in local y-axis, shape (n_combos, n_points)
            - 'dz': deflection in local z-axis, shape (n_combos, n_points)
        """
        import numpy as np

        P_delta = self.model.solution == 'P-Delta' or self.model.solution == 'Pushover'
        sub_members_list = list(self.sub_members.values()) 
        n_sub = len(sub_members_list)

        # Standard path: allocate arrays
        L = self.L()
        if x_array is None:
            x_array = np.linspace(0.0, L, n_points, dtype=float)
        else:
            x_array = np.asarray(x_array, dtype=float)
            if any(x_array < 0) or any(x_array > L):
                raise ValueError(f"All x values must be in the range 0 to {L}")
        n_pts = len(x_array)
        n_combos = len(combo_names)

        # Pre-allocate output arrays for all forces, moments, and deflections
        # Use NaN initialization to ensure we never return uninitialized garbage if any point isn't filled.
        Fx = np.full((n_combos, n_pts), np.nan, dtype=float)
        Fy = np.full((n_combos, n_pts), np.nan, dtype=float)
        Fz = np.full((n_combos, n_pts), np.nan, dtype=float)
        Mx = np.full((n_combos, n_pts), np.nan, dtype=float)
        My = np.full((n_combos, n_pts), np.nan, dtype=float)
        Mz = np.full((n_combos, n_pts), np.nan, dtype=float)
        dx = np.full((n_combos, n_pts), np.nan, dtype=float)
        dy = np.full((n_combos, n_pts), np.nan, dtype=float)
        dz = np.full((n_combos, n_pts), np.nan, dtype=float)

        # Pre-compute submember boundaries and contiguous slice indices (geometry-only, combo-independent).
        # Important: do NOT rely on boolean masks derived from accumulated lengths (can leave "holes" from
        # floating-point drift). Instead, assign every x to exactly one submember via searchsorted.
        boundaries = np.empty(n_sub + 1, dtype=float)
        boundaries[0] = 0.0
        for i, subm in enumerate(sub_members_list):
            boundaries[i + 1] = boundaries[i] + float(subm.L())
        # Anchor the end exactly to the parent length, then enforce non-decreasing boundaries.
        boundaries[-1] = float(L)
        boundaries = np.maximum.accumulate(boundaries)
        boundaries[0] = 0.0
        boundaries[-1] = float(L)

        sub_idx = np.searchsorted(boundaries, x_array, side="right") - 1
        sub_idx = np.clip(sub_idx, 0, n_sub - 1)

        sub_slices = []  # List of (submember, x_local, output_slice) tuples
        for i, subm in enumerate(sub_members_list):
            mask = sub_idx == i
            if not mask.any():
                continue

            indices = np.nonzero(mask)[0]
            i_start, i_end = int(indices[0]), int(indices[-1] + 1)
            x_local = x_array[i_start:i_end] - boundaries[i]
            # Clip to protect against tiny numerical drift at boundaries (e.g., x_local ~ -1e-15 or L+1e-15)
            x_local = np.clip(x_local, 0.0, float(subm.L()))

            sub_slices.append((subm, x_local, slice(i_start, i_end)))

        for combo_idx, combo_name in enumerate(combo_names):
            if not self.active.get(combo_name, True):
                Fx[combo_idx, :] = 0.0
                Fy[combo_idx, :] = 0.0
                Fz[combo_idx, :] = 0.0
                Mx[combo_idx, :] = 0.0
                My[combo_idx, :] = 0.0
                Mz[combo_idx, :] = 0.0
                dx[combo_idx, :] = 0.0
                dy[combo_idx, :] = 0.0
                dz[combo_idx, :] = 0.0
                continue

            for submember, x_local, out_slice in sub_slices:
                # Check if this sub-member is active for this combo
                # (sub-members are Member3D instances with their own active flags for T/C behavior)
                if not submember.active.get(combo_name, True):
                    # Inactive sub-member contributes zero forces
                    Fx[combo_idx, out_slice] = 0.0
                    Fy[combo_idx, out_slice] = 0.0
                    Fz[combo_idx, out_slice] = 0.0
                    Mx[combo_idx, out_slice] = 0.0
                    My[combo_idx, out_slice] = 0.0
                    Mz[combo_idx, out_slice] = 0.0
                    dx[combo_idx, out_slice] = 0.0
                    dy[combo_idx, out_slice] = 0.0
                    dz[combo_idx, out_slice] = 0.0
                    continue

                # Segment submember if needed
                if submember._solved_combo is None or combo_name != submember._solved_combo.name:
                    submember._segment_member(combo_name)
                    submember._solved_combo = self.model.load_combos[combo_name]

                # Apex: one pass over the segments fills all nine results. `_segment_member` builds
                # the X, Y and Z segment lists in one loop, so they share boundaries and one lookup
                # serves all three. Segment k holds x1 <= x < x2; the last one also holds x == x2,
                # matching `_extract_vector_results`, which this replaces 9x per combo.
                segs_z, segs_y, segs_x = submember.SegmentsZ, submember.SegmentsY, submember.SegmentsX
                seg_of = np.searchsorted([seg.x1 for seg in segs_z], x_local, side='right') - 1
                seg_of = np.clip(seg_of, 0, len(segs_z) - 1)
                for k in np.unique(seg_of):
                    on_seg = seg_of == k
                    sz, sy, sx = segs_z[k], segs_y[k], segs_x[k]
                    xs = x_local[on_seg] - sz.x1
                    Fx[combo_idx, out_slice][on_seg] = sz.axial(xs)
                    Fy[combo_idx, out_slice][on_seg] = sz.shear(xs)
                    Fz[combo_idx, out_slice][on_seg] = sy.shear(xs)
                    Mx[combo_idx, out_slice][on_seg] = sx.torsion(xs)
                    My[combo_idx, out_slice][on_seg] = sy.moment(xs, P_delta)
                    Mz[combo_idx, out_slice][on_seg] = sz.moment(xs, P_delta)
                    dx[combo_idx, out_slice][on_seg] = sz.axial_deflection(xs)
                    dy[combo_idx, out_slice][on_seg] = sz.deflection(xs)
                    dz[combo_idx, out_slice][on_seg] = sy.deflection(xs)

        # Safety check: if anything remains unfilled, fail loudly instead of returning garbage values.
        missing_pts = np.isnan(Fx).any(axis=0)
        if missing_pts.any():
            missing_x = x_array[missing_pts]
            member_name = getattr(self, "name", "<unknown>")
            raise ValueError(
                f"Unfilled results detected in get_all_forces_array for member={member_name}. "
                f"First missing x={float(missing_x[0])} (total missing={int(missing_x.size)})."
            )

        return {
            'x': x_array,
            'Fx': Fx,
            'Fy': Fy,
            'Fz': Fz,
            'Mx': Mx,
            'My': My,
            'Mz': Mz,
            'dx': dx,
            'dy': dy,
            'dz': dz
        }
