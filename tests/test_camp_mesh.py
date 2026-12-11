import numpy as np
import pytest

from spirit_guide.render import camp_mesh


def test_tents_are_closed_shapes_standing_on_the_ground_facing_outward(patch, camp):
    """Catches: tent faces wound inside-out (invisible), floating tents, or the doorway on the wrong end."""
    corners, is_front = camp_mesh.tent_faces(camp, patch)
    assert len(corners) == 4 * len(camp.tent_x_m) and is_front.sum() == len(camp.tent_x_m)
    normals = camp_mesh.face_normals(corners)
    assert np.linalg.norm(normals, axis=1) == pytest.approx(1.0)
    for tent in range(len(camp.tent_x_m)):
        faces = corners[4 * tent:4 * tent + 4]
        middle = faces.reshape(-1, 3).mean(axis=0)
        outward = faces.mean(axis=1) - middle
        assert (np.einsum("ij,ij->i", normals[4 * tent:4 * tent + 4], outward) > 0).all()
        assert faces[..., 2].min() == pytest.approx(camp.tent_ground_m[tent])
        assert faces[..., 2].max() == pytest.approx(camp.tent_ground_m[tent] + 2.2)
        door = faces[2].mean(axis=0)[:2] + (patch.x0_m, patch.y0_m)
        back = faces[3].mean(axis=0)[:2] + (patch.x0_m, patch.y0_m)
        fire = np.array([camp.fire_x_m, camp.fire_y_m])
        assert np.hypot(*(door - fire)) < np.hypot(*(back - fire))  # the doorway is the end nearer the fire


def test_campfire_is_stones_logs_and_flames_at_the_fire_spot(patch, camp):
    """Catches: a fire in the wrong place, under the ground, or missing its flames."""
    low, high, kind = camp_mesh.fire_boxes(camp, patch)
    assert (kind == 0).sum() == 8 and (kind == 1).sum() == 2 and sorted(kind[kind >= 2].tolist()) == [2, 3, 4]
    centre = (low + high) / 2 + (patch.x0_m, patch.y0_m, 0.0)
    assert np.hypot(centre[:, 0] - camp.fire_x_m, centre[:, 1] - camp.fire_y_m).max() < 1.0
    assert low[:, 2].min() == pytest.approx(camp.fire_ground_m)
    flames = kind >= 2
    assert high[flames][:, 2].max() == pytest.approx(camp.fire_ground_m + 1.6)
    assert (high > low).all()
