"""The map from the generator grid to a user's inlet faces (inflowmatch.inlet)."""
import numpy as np
import pytest

from inflowmatch.grid import channel_grid
from inflowmatch.inlet import InletMap, read_face_centres, write_vectors

G = channel_grid(0.00875, 3 * 0.00875, 1.569e-5, 10.0)


def _recipe_faces(z_start):
    """Face centres of a mesh built with the generator's own recipe."""
    zv = np.append(G.z, G.lz) + z_start
    yc = 0.5 * (G.y[1:] + G.y[:-1]); zc = 0.5 * (zv[1:] + zv[:-1])
    Y, Z = np.meshgrid(yc, zc, indexing="ij")
    return np.stack([np.zeros(Y.size), Y.ravel(), Z.ravel()], 1), (len(yc), len(zc))


def test_own_recipe_is_four_point_average():
    rng = np.random.default_rng(0)
    u = rng.normal(size=(G.ny, G.nz, 3))
    c, shape = _recipe_faces(-G.lz / 2)
    m = InletMap(G, c)
    assert m.z0 == pytest.approx(-G.lz / 2)
    uw = np.concatenate([u, u[:, :1]], 1)
    four = 0.25 * (uw[:-1, :-1] + uw[1:, :-1] + uw[:-1, 1:] + uw[1:, 1:])
    np.testing.assert_allclose(m(u).reshape(shape + (3,)), four, atol=1e-12)


def test_linear_in_y_is_exact_on_any_mesh():
    # an unrelated mesh: uniform in y and z, other resolution, shifted origin
    yc = np.linspace(0, 2 * 0.00875, 61)[:-1] + 0.00875 / 60 + 0.1
    zc = np.linspace(0, G.lz, 47, endpoint=False) + 5.0
    Y, Z = np.meshgrid(yc, zc, indexing="ij")
    c = np.stack([np.zeros(Y.size), Y.ravel(), Z.ravel()], 1)
    u = np.repeat((3.0 * G.y)[:, None, None], G.nz, 1) * np.ones(3)
    m = InletMap(G, c)
    assert m.y0 == pytest.approx(0.1)
    np.testing.assert_allclose(m(u)[:, 0], 3.0 * (c[:, 1] - 0.1), atol=1e-12)


def test_no_slip_and_periodicity():
    rng = np.random.default_rng(1)
    u = rng.normal(size=(G.ny, G.nz, 3)); u[0] = u[-1] = 0.0
    c = np.array([[0.0, 0.0, 0.3 * G.dz], [0.0, 2 * 0.00875, 0.7 * G.dz],
                  [0.0, G.y[5], 0.0], [0.0, G.y[5], G.lz]])
    m = InletMap(G, c, y0=0.0, z0=0.0)
    v = m(u)
    np.testing.assert_array_equal(v[:2], 0.0)              # at the walls: exactly zero
    np.testing.assert_allclose(v[2], v[3], atol=1e-14)     # z = 0 and z = Lz coincide


def test_rejects_wrong_geometry():
    c, _ = _recipe_faces(0.0)
    with pytest.raises(ValueError):
        InletMap(G, c, y0=0.001)                            # faces outside the channel
    wide = c.copy(); wide[:, 2] *= 1.5
    with pytest.raises(ValueError):
        InletMap(G, wide)                                   # wider than Lz


def test_read_face_centres_ascii_and_binary(tmp_path):
    c, _ = _recipe_faces(0.0)
    body = "\n".join(f"({a:.17g} {b:.17g} {d:.17g})" for a, b, d in c)
    txt = ("FoamFile\n{\n    format      ascii;\n    class       volVectorField;\n}\n"
           "internalField   uniform (0 0 0);\nboundaryField\n{\n"
           "    walls\n    {\n        type zeroGradient;\n    }\n"
           f"    inlet\n    {{\n        type calculated;\n        value nonuniform List<vector> {len(c)}\n(\n{body}\n)\n;\n    }}\n}}\n")
    (tmp_path / "C").write_text(txt)
    np.testing.assert_array_equal(read_face_centres(tmp_path / "C", "inlet"), c)
    write_vectors(tmp_path / "points", c, "points")       # binary vectorField round trip
    raw = (tmp_path / "points").read_bytes()
    assert raw.count(b"(") >= 1 and len(raw) > 24 * len(c)
    with pytest.raises(ValueError):
        read_face_centres(tmp_path / "C", "outlet")
