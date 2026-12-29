import numpy as np
import pytest
import torch

from desktop import generalize as g


def profile(value=0):
    return {"version": 1, "tenths_db": np.full((len(g.GRID), g.LIMIT), value).tolist()}


def test_balance_normalized_harmonic_power_only():
    p = profile()
    for row in p["tenths_db"]:
        row[0] = 100
    hook = g.Balance(p, 48)
    f = torch.tensor([[[110.0], [442.0], [1100.0]]])
    h = torch.ones(1, 3, 48)
    h[..., 2] = 0
    noise = torch.rand(1, 3, 65)
    a = torch.full_like(f, 0.8)
    amp, new, n = hook(None, (f,), (a, h, noise))

    def power(x):
        return (
            torch.nn.functional.normalize(x, p=1, dim=-1) * (hook.k * f < g.SR / 2)
        ).norm(dim=-1, keepdim=True)

    torch.testing.assert_close(amp * power(new), a * power(h))
    assert n is noise and (new[..., 2] == 0).all() and (new[..., 0] > new[..., 1]).all()
    torch.testing.assert_close(h[..., 32:], new[..., 32:])


@pytest.mark.parametrize(
    "bad", [profile(121), profile(-141), {"version": 1, "tenths_db": [[1]]}]
)
def test_reject_bad_table(bad):
    with pytest.raises(ValueError):
        g.Balance(bad, 48)


def test_estimate_fades_and_ignores_unobserved_partials():
    delta = g.estimate(
        np.array([60, 62]),
        np.ones((2, 2)),
        np.array([[1, 0], [1, 0]]),
        np.array([60, 89]),
    )
    assert delta[0, 0] > 0.5 and delta[1, 0] < 0.0001 and not delta[:, 1].any()


def test_insufficient_register_coverage():
    assert g.balance(None, "", (np.full(8, 440.0), None, None), {}) is None


def test_auto_requires_stable_notes(monkeypatch, tmp_path):
    f = tmp_path / "style.npz"
    np.savez(f, meta="[]", reference_hz=np.zeros(1), reference_hop=0.01)
    monkeypatch.setattr(g, "partials", lambda *args: [])
    with pytest.raises(ValueError, match="four stable"):
        g.measurements(np.zeros(10), 44100, f)


def test_pick_matching_spectrum(tmp_path, monkeypatch):
    model = g.DDSP(dropout=0.0)
    f = tmp_path / "weights.pt"
    torch.save(model.state_dict(), f)
    target = np.eye(2)
    obs = np.array([220.0, 440.0]), target, np.ones_like(target)
    monkeypatch.setattr(
        g, "predict", lambda dec, b, o, d: target if b == "b" else target[::-1]
    )
    state = torch.get_rng_state()
    assert list(g.rank({"a": f, "b": f}, obs)) == ["b", "a"]
    assert torch.equal(state, torch.get_rng_state())


def test_anchor_requires_both_validation_views():
    scores = dict(
        violin=dict(cost=8.0, played=6.0, selection=7.0),
        alt=dict(cost=7.0, played=6.1, selection=6.0),
    )
    assert g.choose(scores) == "violin"
    scores["alt"]["played"] = 5.9
    assert g.choose(scores) == "alt"
    del scores["violin"]
    assert g.choose(scores) == "alt"
