"""Receiver contrasts use no training data or user recordings in these tests."""
import numpy as np
import pytest
import torch

from desktop.contrast import Contrast, GRID, PARTS, features, learn, pairs, predict


def sample():
    notes = np.repeat([0, 1, 2, 3], 5)
    pitch = np.repeat([61, 61, 69, 69], 5)
    age = np.tile([.028, .043, .13, .18, .24], 4)
    level = np.repeat([1., 7., 20., 20.], 5) + np.tile([-9., -4., -1., 0., 1.], 4)
    db = np.zeros((20, PARTS))
    db[:, 2] = level
    return notes, pitch, age, level, db, np.ones_like(db)


def test_fixed_pitch_pairs_and_gain_invariance():
    z = sample()
    a = pairs(*z)
    b = pairs(*z[:3], z[3]+45., *z[4:])
    for u, v in zip(a, b):
        np.testing.assert_allclose(u, v)
    keys, group, x, y, w = a
    assert list(keys) == [61, 69]
    assert np.count_nonzero(x[:, 0]) == 1
    assert group[0] == 0 and y[0, 2] == 6
    assert np.all(x[0, 1:] == 0) and len(x) == 17
    np.testing.assert_allclose(w[1:].sum(0), 4.)


def test_capture_guards(tmp_path):
    assert learn(None, 0, None, None, tmp_path/'absent') is None
    shape = np.full((len(GRID), PARTS), -11.)
    assert features(GRID, shape).shape == (*shape.shape, 15)
    f = tmp_path/'bad.npz'
    np.savez(f, w0=np.full((32,15), np.nan))
    with pytest.raises(ValueError):
        predict(GRID, shape, f)
    broken = torch.zeros((*shape.shape,5))
    broken[0,0,0] = float('inf')
    with pytest.raises(ValueError):
        Contrast(dict(version=1, slopes=broken))


def test_only_nearby_pitch_is_interpolated():
    table = torch.zeros(len(GRID), PARTS, 5)
    table[2, 1, 0] = 1.
    table[3, 1, 0] = 3.
    model = Contrast(dict(version=1, slopes=table))
    origin = torch.zeros(1, 2, 1)
    def render(mix):
        return model(torch.full((1, 2),2), mix, 1., origin, origin, origin, None, None)
    torch.testing.assert_close(render(.5), (render(0.)+render(1.))*.5)
    assert render(0.)[0,0,1] < render(.5)[0,0,1] < render(1.)[0,0,1]


def test_rising_and_falling_same_drive_no_future_dependency():
    table = torch.zeros(len(GRID), PARTS, 5)
    table[:, 1, 4] = 3.
    table[:, 4, 1] = 2.
    model = Contrast(dict(version=1, slopes=table))
    axis = torch.arange(PARTS).float()
    axis = axis - axis.mean()
    axis = axis / axis.norm()
    def render(pressure, gesture=None):
        n = len(pressure)
        z = torch.zeros(1, n, 1)
        return model(torch.ones((1,n),dtype=torch.long), .25, 0.,
                     torch.tensor(pressure).view(1,n,1), z, z, gesture, axis)
    up = [-.5]*40 + [0.]*20
    down = [.5]*40 + [0.]*20
    assert render(up)[0,40,1] > 0 > render(down)[0,40,1]
    torch.testing.assert_close(render(up), render(up+down)[:,:len(up)])
    change = render(up, torch.ones(1,60,1))-render(up)
    assert change.abs().max() > 0
    assert change.sum(-1).abs().max() < 1.e-5
    assert (change*axis).sum(-1).abs().max() < 1.e-5



def test_sustain_restores_flow_without_shifting_a_neutral_note():
    table = torch.zeros(len(GRID), PARTS, 5)
    table[:, 2, 1] = 1.
    model = Contrast(dict(version=1, slopes=table))
    z = torch.zeros(1, 8, 1)
    def response(level, age):
        return model(torch.ones((1, 8), dtype=torch.long), .1, 0.,
                     z + level, z, z + age, None, None)
    torch.testing.assert_close(response(0., 0.), response(0., 1.))
    assert response(.3, 1.)[0,0,2] > response(.3, 0.)[0,0,2]
    assert response(-.3, 1.)[0,0,2] < response(-.3, 0.)[0,0,2]
