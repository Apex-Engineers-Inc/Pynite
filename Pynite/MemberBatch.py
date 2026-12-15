"""
Array versions of the linear member calculations, used by `FEModel3D` when `batched=True`.

`Member3D` works on one sub-member, one load combination and one beam segment at a time. A linear
analysis applies the same formulas to all of them, so `MemberBatch` holds every sub-member's
properties and loads in arrays and evaluates each formula once for the whole model. The formulas
are those in `Member3D`, `FixedEndReactions`, `BeamSegZ` and `BeamSegY`.

Only linear results are covered: no P-Delta or pushover terms, and no inactive (tension-only or
compression-only) members. `FEModel3D` falls back to the standard code for anything else.

Array axes are named by these letters throughout:

    M = sub-members, S = beam segments, N = sample points, K = load cases, C = load combinations
"""
from __future__ import annotations  # Allows more recent type hints features
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from typing import Any
    from numpy import float64
    from numpy.typing import NDArray
    from Pynite.FEModel3D import FEModel3D
    from Pynite.Member3D import Member3D

# Column of the local/global x, y or z axis, from the second letter of a load direction
_AXIS = {'x': 0, 'y': 1, 'z': 2}

# Load positions closer together than this are the same position (`Member3D` rounds to 10 decimals)
_DECIMALS = 10


class MemberBatch:
    """The stiffness, loads and internal forces of a list of sub-members, as arrays."""

    def __init__(self, model: FEModel3D, sub_members: list[Member3D]) -> None:
        """
        :param model: The model the sub-members belong to. Its nodes must already be numbered.
        :param sub_members: The sub-members (not physical members) to include.
        """

        self.model = model
        self.sub_members = sub_members
        n_sub = len(sub_members)

        # Geometry: lengths (M,) and global-to-local rotation matrices (M, 3, 3)
        self.L = np.array([member.L() for member in sub_members])
        self.R = np.array([member.T()[:3, :3] for member in sub_members])

        # Section stiffnesses, each (M,)
        props = np.array([(member.material.E, member.material.G, member.section.A,
                           member.section.Iy, member.section.Iz, member.section.J)
                          for member in sub_members], dtype=float)
        E, G, A, Iy, Iz, J = props.T
        self.EA, self.EIy, self.EIz, self.GJ = E*A, E*Iy, E*Iz, G*J

        # Global degree of freedom numbers of each sub-member's 12 end displacements (M, 12)
        node_IDs = np.array([(member.i_node.ID, member.j_node.ID) for member in sub_members])
        self.dofs = (node_IDs[:, :, None]*6 + np.arange(6)).reshape(n_sub, 12)

        self._read_loads()
        self.fer_unc = self._fixed_end_reactions()
        self._condense_releases()

    # %% Loads

    def _read_loads(self) -> None:
        """Lists every member load, resolved into the local axes of its sub-member."""

        # Number the load cases in the order they're found
        self.cases: dict[str, int] = {}

        # Flatten the loads into one row each
        pt_rows, dist_rows = [], []
        for i, member in enumerate(self.sub_members):
            for direction, P, x, case in member.PtLoads:
                k = self.cases.setdefault(case, len(self.cases))
                axis = _AXIS[direction[1].lower()]
                pt_rows.append((i, k, x, P, axis, direction[1].isupper(), direction[0] == 'M'))
            for direction, w1, w2, x1, x2, case, *_ in member.DistLoads:
                # A load that only touches the end of the sub-member has no length, and no effect
                if x2 > x1:
                    k = self.cases.setdefault(case, len(self.cases))
                    axis = _AXIS[direction[1].lower()]
                    dist_rows.append((i, k, x1, x2, w1, w2, axis, direction[1].isupper()))
        pt = np.array(pt_rows, dtype=float).reshape(-1, 7).T
        dist = np.array(dist_rows, dtype=float).reshape(-1, 8).T

        # Point loads: sub-member, case, position, then local force and moment vectors (n, 3)
        self.pt_sub, self.pt_case, self.pt_x = pt[0].astype(int), pt[1].astype(int), pt[2]
        load = pt[3][:, None]*self._unit_loads(self.pt_sub, pt[4].astype(int), pt[5] > 0)
        is_moment = pt[6][:, None] > 0
        self.pt_F, self.pt_M = np.where(is_moment, 0.0, load), np.where(is_moment, load, 0.0)

        # Distributed loads: sub-member, case, extents, then local intensities at each end (n, 3)
        self.dist_sub, self.dist_case = dist[0].astype(int), dist[1].astype(int)
        self.dist_x1, self.dist_x2 = dist[2], dist[3]
        unit = self._unit_loads(self.dist_sub, dist[6].astype(int), dist[7] > 0)
        self.dist_w1, self.dist_w2 = dist[4][:, None]*unit, dist[5][:, None]*unit

    def _unit_loads(self, sub: NDArray, axis: NDArray, is_global: NDArray) -> NDArray[float64]:
        """Local components (n, 3) of a unit load along a local or global axis."""
        return np.where(is_global[:, None], self.R[sub, :, axis], np.eye(3)[axis])

    def _n_cases(self) -> int:
        """Number of load cases, at least 1 so that unloaded models still have valid arrays."""
        return max(len(self.cases), 1)

    def combo_factors(self, combo_names: list[str]) -> NDArray[float64]:
        """Load factors (K, C): `per_case @ combo_factors` turns case results into combo results."""
        factors = np.zeros((self._n_cases(), len(combo_names)))
        for c, combo_name in enumerate(combo_names):
            for case, factor in self.model.load_combos[combo_name].factors.items():
                if case in self.cases:
                    factors[self.cases[case], c] = factor
        return factors

    def _fixed_end_reactions(self) -> NDArray[float64]:
        """Local fixed end reactions (M, 12, K), ignoring end releases. See `FixedEndReactions`."""

        fer = np.zeros((len(self.sub_members), 12, self._n_cases()))

        # Point loads and moments, at a distance `x` from the i-end and `b` from the j-end
        L, x = self.L[self.pt_sub], self.pt_x
        b = L - x
        Fx, Fy, Fz = self.pt_F.T
        Mx, My, Mz = self.pt_M.T
        e = np.zeros((len(x), 12))
        e[:, 0], e[:, 6] = -Fx*b/L, -Fx*x/L
        e[:, 3], e[:, 9] = -Mx*b/L, -Mx*x/L
        Vi, Vj = b**2*(L + 2*x)/L**3, x**2*(L + 2*b)/L**3  # End shears from a unit force
        Mi, Mj = x*b**2/L**2, x**2*b/L**2                  # End moments from a unit force
        Vm = 6*x*b/L**3                                    # End shear from a unit moment
        Mmi, Mmj = b*(2*x - b)/L**2, x*(2*b - x)/L**2      # End moments from a unit moment
        e[:, 1], e[:, 7] = -Fy*Vi + Mz*Vm, -Fy*Vj - Mz*Vm
        e[:, 5], e[:, 11] = -Fy*Mi + Mz*Mmi, Fy*Mj + Mz*Mmj
        e[:, 2], e[:, 8] = -Fz*Vi - My*Vm, -Fz*Vj + My*Vm
        e[:, 4], e[:, 10] = Fz*Mi + My*Mmi, -Fz*Mj + My*Mmj
        np.add.at(fer, (self.pt_sub, slice(None), self.pt_case), e)

        # Distributed axial loads
        L, x1, x2 = self.L[self.dist_sub], self.dist_x1, self.dist_x2
        e = np.zeros((len(x1), 12))
        p1, p2 = self.dist_w1[:, 0], self.dist_w2[:, 0]
        e[:, 0] = (x1 - x2)*(3*L*p1 + 3*L*p2 - 2*p1*x1 - p1*x2 - p2*x1 - 2*p2*x2)/(6*L)
        e[:, 6] = (x1 - x2)*(2*p1*x1 + p1*x2 + p2*x1 + 2*p2*x2)/(6*L)

        # Distributed transverse loads. Moments about local y have the opposite sign to those about z.
        for axis, (vi, vj, mi, mj), sign in ((1, (1, 7, 5, 11), 1), (2, (2, 8, 4, 10), -1)):
            w1, w2 = self.dist_w1[:, axis], self.dist_w2[:, axis]
            lin = 20*w1*x1 + 10*w1*x2 + 10*w2*x1 + 20*w2*x2
            quad = -(15*w1*x1**2 + 10*w1*x1*x2 + 5*w1*x2**2 + 5*w2*x1**2 + 10*w2*x1*x2 + 15*w2*x2**2)
            cub = (4*w1*x1**3 + 3*w1*x1**2*x2 + 2*w1*x1*x2**2 + w1*x2**3
                   + w2*x1**3 + 2*w2*x1**2*x2 + 3*w2*x1*x2**2 + 4*w2*x2**3)
            e[:, vi] = (x1 - x2)*(10*L**3*(w1 + w2) + L*quad + 2*cub)/(20*L**3)
            e[:, vj] = -(x1 - x2)*(L*quad + 2*cub)/(20*L**3)
            e[:, mi] = sign*(x1 - x2)*(L**2*lin + 2*L*quad + 3*cub)/(60*L**2)
            e[:, mj] = sign*(x1 - x2)*(L*quad + 3*cub)/(60*L**2)
        np.add.at(fer, (self.dist_sub, slice(None), self.dist_case), e)

        return fer

    # %% Stiffness

    def _condense_releases(self) -> None:
        """Builds the local stiffness `k` (M, 12, 12) and fixed end reactions `fer` (M, 12, K) with end releases condensed out."""

        # Uncondensed stiffness, as in `Member3D._ke_unc`
        L = self.L
        k = np.zeros((len(L), 12, 12))

        def put(i: int, j: int, value: NDArray[float64]) -> None:
            k[:, i, j] = k[:, j, i] = value

        # Axial and torsional terms
        for i, stiffness in ((0, self.EA/L), (3, self.GJ/L)):
            put(i, i, stiffness)
            put(i + 6, i + 6, stiffness)
            put(i, i + 6, -stiffness)

        # Bending about local z (shear in y), then about local y (shear in z)
        for EI, (vi, mi, vj, mj), sign in ((self.EIz, (1, 5, 7, 11), 1), (self.EIy, (2, 4, 8, 10), -1)):
            k_v, k_vm, k_m = 12*EI/L**3, sign*6*EI/L**2, 2*EI/L
            put(vi, vi, k_v)
            put(vj, vj, k_v)
            put(vi, vj, -k_v)
            put(vi, mi, k_vm)
            put(vi, mj, k_vm)
            put(vj, mi, -k_vm)
            put(vj, mj, -k_vm)
            put(mi, mi, 2*k_m)
            put(mj, mj, 2*k_m)
            put(mi, mj, k_m)

        # Condense all sub-members that share a release pattern together
        fer = self.fer_unc.copy()
        patterns: dict[tuple[bool, ...], list[int]] = {}
        for i, member in enumerate(self.sub_members):
            if any(member.Releases):
                patterns.setdefault(tuple(bool(r) for r in member.Releases), []).append(i)
        for pattern, members in patterns.items():
            r = np.flatnonzero(pattern)                              # Released DOFs
            k_grp, fer_grp = k[members], fer[members]
            X = np.linalg.solve(k_grp[:, r[:, None], r], k_grp[:, r, :])  # inv(k22) @ k21
            fer_grp = fer_grp - X.transpose(0, 2, 1) @ fer_grp[:, r, :]
            k_grp = k_grp - k_grp[:, :, r] @ X
            fer_grp[:, r, :] = 0
            k_grp[:, r, :] = 0
            k_grp[:, :, r] = 0
            k[members], fer[members] = k_grp, fer_grp

        self.k, self.fer = k, fer

    def _to_global(self, v: NDArray[float64]) -> NDArray[float64]:
        """Rotates the 12 rows of each (M, 12, n) array from local to global axes."""
        n_sub, _, n = v.shape
        return (self.R.transpose(0, 2, 1)[:, None] @ v.reshape(n_sub, 4, 3, n)).reshape(n_sub, 12, n)

    def _to_local(self, v: NDArray[float64]) -> NDArray[float64]:
        """Rotates the 12 rows of each (M, 12, n) array from global to local axes."""
        n_sub, _, n = v.shape
        return (self.R[:, None] @ v.reshape(n_sub, 4, 3, n)).reshape(n_sub, 12, n)

    def K_coo(self) -> tuple[NDArray, NDArray, NDArray[float64]]:
        """Row, column and value of every nonzero member term in the global stiffness matrix."""

        # K = T' k T. `k` is symmetric, so rotating the rows, transposing, then rotating the rows
        # again gives the same result.
        K = self._to_global(self._to_global(self.k).transpose(0, 2, 1))
        rows = np.repeat(self.dofs, 12, axis=1).ravel()
        cols = np.tile(self.dofs, (1, 12)).ravel()
        data = K.ravel()
        nonzero = data != 0
        return rows[nonzero], cols[nonzero], data[nonzero]

    def FER(self, combo_names: list[str]) -> NDArray[float64]:
        """Global fixed end reactions (degrees of freedom, C)."""
        FER = np.zeros((len(self.model.nodes)*6, len(combo_names)))
        np.add.at(FER, self.dofs, self._to_global(self.fer @ self.combo_factors(combo_names)))
        return FER

    # %% Internal forces

    def _build_segments(self) -> None:
        """Divides the sub-members into segments, and sums each load case's effect on each segment.

        The equivalent of `Member3D._segment_member`, except that it only needs to run once: the
        segments are the same for every load combination.
        """

        n_sub = len(self.sub_members)

        # Segments break at the ends of the sub-member and at the start and end of every load
        sub = np.concatenate([np.arange(n_sub), np.arange(n_sub), self.pt_sub, self.dist_sub, self.dist_sub])
        x = np.concatenate([np.zeros(n_sub), self.L, self.pt_x, self.dist_x1, self.dist_x2])
        L = self.L[sub]
        x = np.where(x > L - 10.0**-_DECIMALS, L, np.maximum(np.round(x, _DECIMALS), 0.0))
        order = np.lexsort((x, sub))
        sub, x = sub[order], x[order]
        is_new = np.ones(len(x), dtype=bool)
        is_new[1:] = (sub[1:] != sub[:-1]) | (x[1:] != x[:-1])
        sub, x = sub[is_new], x[is_new]

        # A segment runs from each break to the next one on the same sub-member
        start = np.flatnonzero(sub[1:] == sub[:-1])
        self.seg_sub, self.seg_x1, self.seg_x2 = sub[start], x[start], x[start + 1]
        n_seg = len(start)
        count = np.bincount(self.seg_sub, minlength=n_sub)
        self.first_seg = np.cumsum(count) - count         # First segment of each sub-member
        self.last_seg = self.first_seg + count - 1        # Last segment of each sub-member

        # Loads between the start of the sub-member and the start of the segment, as a resultant
        # force and moment at the start of the segment, and the distributed load on the segment
        shape = (n_seg, 3, self._n_cases())
        self.seg_F, self.seg_M = np.zeros(shape), np.zeros(shape)
        self.seg_w1, self.seg_w2 = np.zeros(shape), np.zeros(shape)

        def pair(load_sub: NDArray, load_x: NDArray) -> tuple[NDArray, NDArray]:
            """Every (load, segment) pair on one sub-member where the segment starts at or after the load."""
            n = count[load_sub]
            load = np.repeat(np.arange(len(load_sub)), n)
            seg = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + self.first_seg[load_sub][load]
            after = np.round(load_x[load], _DECIMALS) <= np.round(self.seg_x1[seg], _DECIMALS)
            return load[after], seg[after]

        # Point loads
        load, seg = pair(self.pt_sub, self.pt_x)
        F, arm, case = self.pt_F[load], self.seg_x1[seg] - self.pt_x[load], self.pt_case[load]
        M = self.pt_M[load]  # A copy, since `load` is an index array
        M[:, 1] += F[:, 2]*arm
        M[:, 2] -= F[:, 1]*arm
        np.add.at(self.seg_F, (seg, slice(None), case), F)
        np.add.at(self.seg_M, (seg, slice(None), case), M)

        # Distributed loads
        load, seg = pair(self.dist_sub, self.dist_x1)
        case, w1, w2 = self.dist_case[load], self.dist_w1[load], self.dist_w2[load]
        x1, x2 = self.dist_x1[load][:, None], self.dist_x2[load][:, None]
        x, x_end = self.seg_x1[seg][:, None], self.seg_x2[seg][:, None]

        # A load that carries on past the start of the segment covers the whole segment. Place that
        # part on the segment, and cut the load off at the start of the segment.
        covers = np.round(x2, _DECIMALS) > np.round(x, _DECIMALS)
        slope = (w2 - w1)/(x2 - x1)
        w_start = w1 + slope*(x - x1)
        np.add.at(self.seg_w1, (seg, slice(None), case), np.where(covers, w_start, 0.0))
        np.add.at(self.seg_w2, (seg, slice(None), case), np.where(covers, w1 + slope*(x_end - x1), 0.0))
        w2, x2 = np.where(covers, w_start, w2), np.where(covers, x, x2)

        # Resultant at the start of the segment of the part that comes before it
        np.add.at(self.seg_F, (seg, slice(None), case), (w1 + w2)/2*(x2 - x1))
        moment = (x1 - x2)*(2*w1*x1 - 3*w1*x + w1*x2 + w2*x1 - 3*w2*x + 2*w2*x2)/6
        M = np.zeros_like(moment)
        M[:, 1], M[:, 2] = moment[:, 2], -moment[:, 1]
        np.add.at(self.seg_M, (seg, slice(None), case), M)

    def results(self, combo_names: list[str], sub: NDArray, x: NDArray[float64]) -> dict[str, NDArray[float64]]:
        """
        Internal forces, moments and deflections at any set of points.

        :param combo_names: The load combinations to evaluate.
        :param sub: The index in `sub_members` of the sub-member each point is on (N,).
        :param x: Each point's distance from that sub-member's i-node (N,).
        :return: 'Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz', 'dx', 'dy' and 'dz', each (C, N).
        """

        self._build_segments()
        factors = self.combo_factors(combo_names)
        s = self.seg_sub

        # End displacements, and end forces f = k d + fer, in local axes (M, 12, C)
        D = np.hstack([self.model._D[combo_name] for combo_name in combo_names])
        d = self._to_local(D[self.dofs])
        f = self.k @ d + self.fer @ factors

        # Forces at the start of each segment, each (S, C)
        F, M = self.seg_F @ factors, self.seg_M @ factors
        x1 = self.seg_x1[:, None]
        P1, Vy1, Vz1 = (f[s, i] + F[:, i] for i in range(3))
        T1 = f[s, 3] + M[:, 0]
        My1 = f[s, 4] + f[s, 2]*x1 + M[:, 1]
        Mz1 = f[s, 5] - f[s, 1]*x1 + M[:, 2]

        # Distributed loads on each segment: intensity at the start, and rate of change, each (S, C)
        length = (self.seg_x2 - self.seg_x1)[:, None]
        w1 = self.seg_w1 @ factors
        g = (self.seg_w2 @ factors - w1)/length[:, None]
        (px, wy, wz), (gx, gy, gz) = w1.transpose(1, 0, 2), g.transpose(1, 0, 2)
        EA, EIy, EIz = self.EA[s][:, None], self.EIy[s][:, None], self.EIz[s][:, None]

        # Slopes dy/dx and dz/dx at the start of each sub-member, by slope-deflection since the end
        # rotations aren't in `d` at a released end
        L, fer = self.L[:, None], self.fer_unc @ factors
        slope_y = ((f[:, 5] - fer[:, 5] - (f[:, 11] - fer[:, 11])/2)*L/self.EIz[:, None]
                   + 3*(d[:, 7] - d[:, 1])/L)/3
        slope_z = (-(f[:, 4] - fer[:, 4] - (f[:, 10] - fer[:, 10])/2)*L/self.EIy[:, None]
                   + 3*(d[:, 8] - d[:, 2])/L)/3

        # Deflections and slopes at the start of each segment, each (S, C)
        dx1, dy1, dz1, sy1, sz1 = (np.empty_like(P1) for _ in range(5))
        i = self.first_seg
        dx1[i], dy1[i], dz1[i], sy1[i], sz1[i] = d[:, 0], d[:, 1], d[:, 2], slope_y, slope_z

        def deflections(i: NDArray, t: NDArray[float64]) -> tuple[NDArray[float64], ...]:
            """dx, dy and dz at a distance `t` into segments `i`."""
            t2, t3, t4, t5 = t**2, t**3, t**4, t**5
            return (dx1[i] - (P1[i]*t + px[i]*t2/2 + gx[i]*t3/6)/EA[i],
                    dy1[i] + sy1[i]*t + (-Mz1[i]*t2/2 + Vy1[i]*t3/6 + wy[i]*t4/24 + gy[i]*t5/120)/EIz[i],
                    dz1[i] + sz1[i]*t + (My1[i]*t2/2 + Vz1[i]*t3/6 + wz[i]*t4/24 + gz[i]*t5/120)/EIy[i])

        # Carry them from each segment to the next: every sub-member's 2nd segment, then every 3rd...
        rank = np.arange(len(s)) - self.first_seg[s]
        for r in range(1, rank.max(initial=0) + 1):
            i = np.flatnonzero(rank == r)
            h = i - 1
            t = length[h]
            dx1[i], dy1[i], dz1[i] = deflections(h, t)
            sy1[i] = sy1[h] + (-Mz1[h]*t + Vy1[h]*t**2/2 + wy[h]*t**3/6 + gy[h]*t**4/24)/EIz[h]
            sz1[i] = sz1[h] + (My1[h]*t + Vz1[h]*t**2/2 + wz[h]*t**3/6 + gz[h]*t**4/24)/EIy[h]

        # Find the segment each point is on. Laying the sub-members end to end allows one search, but
        # costs digits, so a point just short of a boundary can land past it. Step those back: shear
        # jumps where there's a point load. A point on a boundary belongs to the segment it starts,
        # except at the end of a sub-member.
        spacing = 2*self.L.max() + 1
        i = np.searchsorted(s*spacing + self.seg_x1, sub*spacing + x, side='right') - 1
        first, last = self.first_seg[sub], self.last_seg[sub]
        i = np.clip(i, first, last)
        i = np.where((i > first) & (self.seg_x1[i] > x), i - 1, i)

        # Evaluate the results, each (N, C)
        t = (x - self.seg_x1[i])[:, None]
        t2, t3 = t**2, t**3
        dx, dy, dz = deflections(i, t)
        results = {
            'Fx': P1[i] + px[i]*t + gx[i]*t2/2,
            'Fy': Vy1[i] + wy[i]*t + gy[i]*t2/2,
            'Fz': Vz1[i] + wz[i]*t + gz[i]*t2/2,
            'Mx': T1[i],
            'My': -My1[i] - Vz1[i]*t - wz[i]*t2/2 - gz[i]*t3/6,
            'Mz': Mz1[i] - Vy1[i]*t - wy[i]*t2/2 - gy[i]*t3/6,
            'dx': dx, 'dy': dy, 'dz': dz,
        }
        return {name: values.T for name, values in results.items()}


# %%
def member_forces(model: FEModel3D, combo_names: list[str], x_arrays: dict[str, NDArray[float64]]) -> dict[str, dict[str, Any]]:
    """
    The results of `PhysMember.get_all_forces_array` for many members at once.

    :param model: A model solved by `FEModel3D.analyze_linear`.
    :param combo_names: The load combinations to evaluate.
    :param x_arrays: For each physical member, the positions along it to evaluate.
    :return: For each physical member, 'x' and the nine results, each (C, number of positions).
    """

    # Lay out every member's points one after the other
    sub_members: list[Member3D] = []
    subs, xs = [], []
    for name, x in x_arrays.items():

        # Find the sub-member each point is on, and the distance along it
        members = list(model.members[name].sub_members.values())
        L = np.array([member.L() for member in members])
        start = np.cumsum(L) - L
        i = np.searchsorted(start, x, side='right') - 1
        subs.append(len(sub_members) + i)
        xs.append(np.clip(x - start[i], 0.0, L[i]))
        sub_members.extend(members)

    if not sub_members:
        return {}

    results = MemberBatch(model, sub_members).results(combo_names, np.concatenate(subs), np.concatenate(xs))

    # Deal the results back out. Each member gets its own copy, so that keeping one member's results
    # doesn't keep the whole model's results in memory.
    output, end = {}, 0
    for name, x in x_arrays.items():
        begin, end = end, end + len(x)
        output[name] = {'x': x, **{key: values[:, begin:end].copy() for key, values in results.items()}}
    return output
