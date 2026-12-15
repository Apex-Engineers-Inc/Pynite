"""Tests that analyze_linear(batched=True) and get_all_member_forces(batched=True) match the standard code."""

import numpy as np
import pytest

from Pynite import FEModel3D

FORCES, MOMENTS, DEFLECTIONS = ('Fx', 'Fy', 'Fz'), ('Mx', 'My', 'Mz'), ('dx', 'dy', 'dz')
GROUPS = (FORCES, MOMENTS, DEFLECTIONS)
NODE_GROUPS = (('RxnFX', 'RxnFY', 'RxnFZ'), ('RxnMX', 'RxnMY', 'RxnMZ'),
               ('DX', 'DY', 'DZ'), ('RX', 'RY', 'RZ'))
TOL = 1e-7
SEEDS = range(30)


def random_frame(seed: int) -> FEModel3D:
    """A random 3D frame: skewed grid, releases, supports, springs, member loads, split members."""
    r = np.random.default_rng(seed)
    m = FEModel3D()
    m.add_material('A', 29000, 11200, .3, .0003)
    m.add_material('B', 1600, 600, .3, .0001)
    m.add_section('s1', 10, 100, 250, 5)
    m.add_section('s2', 5.25, 1.0, 12.0, 3.1)

    # Nodes on a grid, some of them nudged out of line
    nx, ny, nz = r.integers(2, 5), r.integers(2, 4), r.integers(1, 4)
    nodes = {}
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                dx = r.uniform(-9, 9) if j and r.random() < .4 else 0
                dy = r.uniform(-9, 9) if j and r.random() < .4 else 0
                nodes[i, j, k] = m.add_node(f'N{i}_{j}_{k}', i*120. + dx, j*100. + dy, k*140.)

    # Members along each axis and some diagonals, in either direction, some with releases
    n = 0
    for (i, j, k), a in nodes.items():
        for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0)):
            b = nodes.get((i + d[0], j + d[1], k + d[2]))
            if b and (d != (1, 1, 0) or r.random() < .4):
                p, q = (a, b) if r.random() < .7 else (b, a)
                name = m.add_member(f'M{n}', p, q, r.choice(['A', 'B']), r.choice(['s1', 's2']),
                                    rotation=float(r.choice([0, 0, 90, 180, 37.])))
                n += 1
                if r.random() < .35:
                    m.def_releases(name, Ryi=True, Rzi=True, Ryj=bool(r.integers(2)), Rzj=True)
                elif r.random() < .2:
                    m.def_releases(name, Rxi=True)

    # Supports on the bottom, springs and nodal loads elsewhere, and a support settlement
    for (i, j, k), a in nodes.items():
        if j == 0:
            m.def_support(a, True, True, True, bool(r.integers(2)), True, bool(r.integers(2)))
        elif r.random() < .2:
            m.def_support_spring(a, str(r.choice(['DX', 'DY', 'DZ', 'RY'])), float(r.uniform(1, 90)))
        if r.random() < .3:
            m.add_node_load(a, str(r.choice(['FX', 'FY', 'FZ', 'MX', 'MY', 'MZ'])),
                            float(r.uniform(-9, 9)), str(r.choice(['D', 'L', 'W'])))
    if r.random() < .5:
        m.def_node_disp(nodes[0, 0, 0], 'DY', -.25)

    # Member loads, and interior nodes that split some members into sub-members
    for name, member in list(m.members.items()):
        L = float(member.L())
        for _ in range(r.integers(0, 4)):
            a, b = sorted(r.uniform(0, L, 2))
            if r.random() < .5:
                a, b = 0, L
            m.add_member_dist_load(name, str(r.choice(['Fx', 'Fy', 'Fz', 'FX', 'FY', 'FZ'])),
                                   *map(float, r.uniform(-.1, .1, 2)), float(a), float(b),
                                   str(r.choice(['D', 'L', 'W'])))
        for _ in range(r.integers(0, 4)):
            m.add_member_pt_load(name, str(r.choice(['Fx', 'Fy', 'Fz', 'FX', 'FY', 'FZ', 'Mx', 'My', 'Mz', 'MX', 'MY', 'MZ'])),
                                 float(r.uniform(-9, 9)), float(r.choice([0, L/2, L, r.uniform(0, L)])),
                                 str(r.choice(['D', 'L', 'W'])))
        if r.random() < .4:
            t = r.uniform(.2, .8)
            i, j = member.i_node, member.j_node
            m.add_node(f'I{name}', *(float(p + t*(q - p)) for p, q in ((i.X, j.X), (i.Y, j.Y), (i.Z, j.Z))))

    combos = {'D': {'D': 1}, '1.2D+1.6L': {'D': 1.2, 'L': 1.6}, '.9D+W': {'D': .9, 'W': 1}, 'W': {'W': 1.}, 'none': {'X': 1}}
    for name, factors in combos.items():
        m.add_load_combo(name, factors, combo_tags=['gravity'] if 'W' not in factors else ['wind'])
    return m


def positions(model: FEModel3D, seed: int = 0, names=None) -> dict[str, np.ndarray]:
    """Ascending sample positions along each member: even spacing, either side of each point load, random.

    Samples never fall on a point load. Those have their own tests below.
    """
    r = np.random.default_rng(seed)
    x_arrays = {}
    for name in (names if names is not None else model.members):
        member = model.members[name]
        L = float(member.L())
        loads = [p[2] for p in member.PtLoads]
        near = [min(L, max(0, x + o)) for x in loads for o in (-1e-3, 1e-3)]
        x = np.unique(np.r_[np.linspace(0, L, 17), near, r.uniform(0, L, 4)])
        x_arrays[name] = x[[v == 0. or all(abs(v - p) > 1e-6 for p in loads) for v in x]]
    return x_arrays


def assert_members_match(ref, new, tol=TOL):
    """Forces, moments and deflections agree, each group relative to its largest value."""
    assert ref.keys() == new.keys()
    for group in GROUPS:
        scale = max(np.abs(ref[n][k]).max() for n in ref for k in group) or 1
        for k in group:
            for n in ref:
                assert ref[n][k].shape == new[n][k].shape
                assert np.abs(ref[n][k] - new[n][k]).max()/scale < tol, (n, k)


def assert_nodes_match(m1, m2, combos, tol=TOL):
    """Displacements and reactions agree, each group relative to its largest value."""
    for group in NODE_GROUPS:
        a, b = (np.array([[getattr(n, q)[c] for c in combos] for n in m.nodes.values() for q in group]) for m in (m1, m2))
        assert np.abs(a - b).max()/max(np.abs(a).max(), 1e-6) < tol, group


def solve_pair(seed, **kwargs):
    """The same random frame solved the standard way and batched, or the exception types raised."""
    results = []
    for batched in (False, True):
        m = random_frame(seed)
        try:
            m.analyze_linear(batched=batched, **kwargs)
            results.append(m)
        except Exception as e:
            results.append(type(e))
    return results


def test_random_frames():
    compared = 0
    for seed in SEEDS:
        std, bat = solve_pair(seed, sparse=bool(seed % 2))
        if isinstance(std, type) or isinstance(bat, type):
            assert std is bat, seed  # an unstable model must raise the same way
            continue
        combos = list(std.load_combos)
        x = positions(std, seed)
        ref = std.get_all_member_forces(combos, x_arrays=x)
        assert_members_match(ref, bat.get_all_member_forces(combos, batched=True, x_arrays=x))
        assert_nodes_match(std, bat, combos)
        compared += 1
    assert compared >= 20


def test_mixed_standard_and_batched():
    std, bat = random_frame(1), random_frame(1)
    std.analyze_linear()
    bat.analyze_linear(batched=True)
    combos = list(std.load_combos)
    x = positions(std)
    ref = std.get_all_member_forces(combos, x_arrays=x)
    assert_members_match(ref, bat.get_all_member_forces(combos, x_arrays=x))  # standard extraction, batched solve
    assert_members_match(ref, std.get_all_member_forces(combos, batched=True, x_arrays=x))  # batched extraction, standard solve


def test_member_names_x_arrays_and_array_output():
    m = random_frame(1)
    m.analyze_linear()
    combos = list(m.load_combos)
    # Evenly spaced positions include x = L, so leave out members with a point load there (see the last test)
    names = [n for n, mem in m.members.items() if all(p[2] < mem.L() - 1e-6 for p in mem.PtLoads)][::2]
    x = positions(m, names=names[:2])  # the rest get n_points evenly spaced

    for batched in (False, True):
        out = m.get_all_member_forces(combos, names, n_points=7, batched=batched, x_arrays=x)
        assert set(out) == set(names)
        for name in names:
            member = m.members[name]
            ref = member.get_all_forces_array(combos, x_array=x[name]) if name in x else member.get_all_forces_array(combos, n_points=7)
            assert_members_match({name: ref}, {name: out[name]})

    a = m.get_all_member_forces_array(combos, names, n_points=9)
    b = m.get_all_member_forces_array(combos, names, n_points=9, batched=True)
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], np.ndarray) and a[key].dtype.kind == 'f':
            assert np.allclose(a[key], b[key], rtol=1e-6, atol=1e-7*np.abs(a[key]).max()), key
        else:
            assert list(a[key]) == list(b[key]), key


def test_combo_tags():
    std, bat = random_frame(1), random_frame(1)
    std.analyze_linear(combo_tags=['gravity'])
    bat.analyze_linear(combo_tags=['gravity'], batched=True)
    solved = [c for c in std.load_combos if std.load_combos[c].combo_tags and 'gravity' in std.load_combos[c].combo_tags]
    assert solved and len(solved) < len(std.load_combos)
    assert set(bat._D) == set(std._D) == set(solved)
    assert_nodes_match(std, bat, solved)
    x = positions(std)
    assert_members_match(std.get_all_member_forces(solved, x_arrays=x), bat.get_all_member_forces(solved, batched=True, x_arrays=x))


def pin(m, a, c):
    m.def_support(a, True, True, True, True, False, False)
    m.def_support(c, True, True, True, False, False, False)


def small_frame() -> FEModel3D:
    m = FEModel3D()
    m.add_material('S', 29000, 11200, .3, .0003)
    m.add_section('W', 10, 100, 250, 5)
    m.add_node('A', 0, 0, 0)
    m.add_node('B', 100, 0, 0)
    m.add_node('C', 200, 0, 0)
    pin(m, 'A', 'C')
    m.add_member('M1', 'A', 'B', 'S', 'W')
    m.add_member('M2', 'B', 'C', 'S', 'W')
    m.add_node_load('B', 'FY', -5, 'D')
    m.add_member_dist_load('M1', 'Fy', -.1, -.1, case='D')
    m.add_load_combo('D', {'D': 1})
    return m


def add_spring(m):
    m.add_node('S', 100, 50, 0)
    m.def_support('S', True, True, True, True, True, True)
    m.add_spring('SP', 'B', 'S', 50)


def add_quad(m):
    for name, xyz in (('Q1', (0, 20, 0)), ('Q2', (30, 20, 0)), ('Q3', (30, 40, 0)), ('Q4', (0, 40, 0))):
        m.add_node(name, *xyz)
    m.add_quad('Q', 'Q1', 'Q2', 'Q3', 'Q4', 1, 'S')
    for q in ('Q1', 'Q4'):
        m.def_support(q, True, True, True, True, True, True)
    m.add_node_load('Q2', 'FZ', 3, 'D')
    m.add_node_load('A', 'FZ', 1, 'D')


@pytest.mark.parametrize('add_element', [add_spring, add_quad])
def test_unsupported_elements_solve_the_standard_way(add_element):
    std, bat = small_frame(), small_frame()
    for m in (std, bat):
        add_element(m)
    std.analyze_linear()
    bat.analyze_linear(batched=True)
    assert_nodes_match(std, bat, ['D'])


def test_pdelta_extraction_is_standard():
    std, bat = small_frame(), small_frame()
    for m in (std, bat):
        m.add_node_load('C', 'FX', -20, 'D')
        m.analyze_PDelta()
    x = positions(std)
    ref = std.get_all_member_forces(['D'], x_arrays=x)
    new = bat.get_all_member_forces(['D'], x_arrays=x, batched=True)
    for name in ref:
        for key in GROUPS[0] + GROUPS[1] + GROUPS[2]:
            assert np.array_equal(ref[name][key], new[name][key])


def test_x_outside_member_raises():
    m = small_frame()
    m.analyze_linear(batched=True)
    L = m.members['M1'].L()
    for x in (-1.0, L + 1.0):
        with pytest.raises(ValueError):
            m.get_all_member_forces(['D'], ['M1'], batched=True, x_arrays={'M1': np.array([0.0, x])})


@pytest.mark.parametrize('decimals', [3, 15])
def test_samples_exactly_on_point_loads(decimals):
    # Shear jumps at a point load, so both codes must pick the same side of it. Many members are
    # needed: the batched code searches them all laid end to end, which costs digits.
    r = np.random.default_rng(3)
    m = FEModel3D()
    m.add_material('S', 29000, 11200, .3, .0003)
    m.add_section('W', 10, 100, 250, 5)
    x_arrays = {}
    for i in range(150):
        L = float(r.uniform(90, 200))
        m.add_node(f'A{i}', 0, 0, i*50)
        m.add_node(f'B{i}', L, 0, i*50)
        pin(m, f'A{i}', f'B{i}')
        m.add_member(f'M{i}', f'A{i}', f'B{i}', 'S', 'W')
        x_arrays[f'M{i}'] = np.round(np.sort(r.uniform(5, L - 5, 4)), decimals)
        for x in x_arrays[f'M{i}']:
            m.add_member_pt_load(f'M{i}', 'Fy', -5, float(x), 'D')
    m.add_load_combo('D', {'D': 1})
    m.analyze_linear(batched=True)
    assert_members_match(m.get_all_member_forces(['D'], x_arrays=x_arrays),
                         m.get_all_member_forces(['D'], batched=True, x_arrays=x_arrays))


@pytest.mark.parametrize('L', [10.0, 10.12345678904, (10**2 + 3**2)**.5])
def test_shear_at_j_end_with_point_load_there(L):
    # The standard code may or may not include a point load exactly at x = L, depending on how
    # L rounds. Batched never does: the shear is the value just inside the end.
    m = FEModel3D()
    m.add_material('S', 29000, 11200, .3, .0003)
    m.add_section('W', 10, 100, 250, 5)
    m.add_node('A', 0, 0, 0)
    m.add_node('B', L, 0, 0)
    pin(m, 'A', 'B')
    m.add_member('M', 'A', 'B', 'S', 'W')
    m.add_member_pt_load('M', 'Fy', -5, L, 'D')
    m.add_load_combo('D', {'D': 1})
    m.analyze_linear(batched=True)
    out = m.get_all_member_forces(['D'], batched=True, x_arrays={'M': np.array([L - 1e-6, L])})
    Fy = out['M']['Fy'][0]
    assert Fy[1] == Fy[0] == pytest.approx(0, abs=1e-6)
