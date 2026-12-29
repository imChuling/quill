"""Articulation evidence, counterexamples and receiver invariants."""
from types import SimpleNamespace as S
import numpy as np
import pytest
import torch
from desktop.action_contours import plateau, boundaries, contour, articulate
from desktop.continuous_actions import proposals, response, Accent
from neural.perform import FPS
from tests.test_continuous_actions import make, nav


@pytest.mark.parametrize("rate", [4., 5.5, 6., 7., 8.])
def test_smooth_turns_are_not_steps(rate):
    ref = make(lambda t: .92*np.sin(2*np.pi*rate*t))
    assert not boundaries(ref, nav(), [], [], proposals(ref.hz, ref.pitch_hop))


def test_discrete_and_unvoiced():
    ref = make(lambda t: 1.2*(np.cos(2*np.pi*4*t) > 0))
    events = boundaries(ref, nav(), [], [], proposals(ref.hz, ref.pitch_hop))
    assert len(events) >= 3 and all(e.span is None for e in events)
    candidates = proposals(ref.hz, ref.pitch_hop)
    assert not boundaries(ref, nav(), events, [], candidates)
    assert not boundaries(ref, nav(), [], [(0.,1.)], candidates[:3])
    assert boundaries(ref, nav(), [], [(0.,1.)], candidates)
    assert plateau(make(lambda t: 2.*(t>.5), True), .5) is None


def test_relative_bounded_and_causal():
    ref = make(lambda t: (t>.5)*1.5)
    t, v = contour(ref,.5,.19)
    assert t[-1] < .18
    ref.levels += 10
    assert np.allclose(v, contour(ref,.5,.19)[1])
    assert contour(ref,.5,.08) is None
    def play(future):
        g = S(linked=dict(continuous_at=.5), prior_db=-21.,
              boundary=S(goal=np.full(int(FPS), -21.)), action_accent=S(confidence=1.))
        prev = np.full(int(FPS), -21.)
        prev[round(.4*FPS):] = future
        articulate(S(profiles={.5:(t,v)}, now=.4, steps_only=[]), g, 1., (0.,prev))
        return g.boundary.goal
    x = play(-50)
    assert np.array_equal(x, play(0))
    assert 0 < max(x+21) <= 3.1 and x[0] == x[-1] == -21


def test_spectral_prefix_matches_full():
    def run(short):
        g = S(action_accent=Accent(.6,1.,5.,.05,False),
              phase_response=torch.zeros(1200, 20), linked={}, articulated=short)
        response(g, np.ones((4,20)))
        return g.phase_response
    assert torch.equal(run(True), run(False))
