# -*- coding: utf-8 -*-

import pickle

import numpy as np
import pytest

from emcee import EnsembleSampler, moves
from emcee.state import State


def check_rstate(a, b):
    assert all(np.allclose(a_, b_) for a_, b_ in zip(a[1:], b[1:]))


def test_back_compat(seed=1234):
    np.random.seed(seed)
    coords = np.random.randn(16, 3)
    log_prob = np.random.randn(len(coords))
    blobs = np.random.randn(len(coords))
    rstate = np.random.get_state()

    state = State(coords, log_prob, blobs, rstate)
    c, l, r, b = state
    assert np.allclose(coords, c)
    assert np.allclose(log_prob, l)
    assert np.allclose(blobs, b)
    check_rstate(rstate, r)

    state = State(coords, log_prob, None, rstate)
    c, l, r = state
    assert np.allclose(coords, c)
    assert np.allclose(log_prob, l)
    check_rstate(rstate, r)


def test_overwrite(seed=1234):
    np.random.seed(seed)

    def ll(x):
        return -0.5 * np.sum(x**2)

    nwalkers = 64
    p0 = np.random.normal(size=(nwalkers, 1))
    init = np.copy(p0)

    sampler = EnsembleSampler(nwalkers, 1, ll)
    sampler.run_mcmc(p0, 10)
    assert np.allclose(init, p0)


def test_indexing(seed=1234):
    np.random.seed(seed)
    coords = np.random.randn(16, 3)
    log_prob = np.random.randn(len(coords))
    blobs = np.random.randn(len(coords))
    rstate = np.random.get_state()

    state = State(coords, log_prob, blobs, rstate)
    np.testing.assert_allclose(state[0], state.coords)
    np.testing.assert_allclose(state[1], state.log_prob)
    check_rstate(state[2], state.random_state)
    np.testing.assert_allclose(state[3], state.blobs)
    np.testing.assert_allclose(state[-1], state.blobs)
    with pytest.raises(IndexError):
        state[4]

    state = State(coords, log_prob, random_state=rstate)
    np.testing.assert_allclose(state[0], state.coords)
    np.testing.assert_allclose(state[1], state.log_prob)
    check_rstate(state[2], state.random_state)
    check_rstate(state[-1], state.random_state)
    with pytest.raises(IndexError):
        state[3]


def test_accepted_attribute(seed=1234):
    np.random.seed(seed)
    coords = np.random.randn(16, 3)
    log_prob = np.random.randn(len(coords))
    blobs = np.random.randn(len(coords))
    rstate = np.random.get_state()
    accepted = np.random.rand(len(coords)) > 0.5

    # Default accepted is None
    default_state = State(coords, log_prob, blobs, rstate)
    assert default_state.accepted is None

    # Explicit accepted does not break unpacking/indexing/repr/pickling
    state = State(coords, log_prob, blobs, rstate, accepted=accepted)
    np.testing.assert_array_equal(state.accepted, accepted)
    assert len(state) == 4
    c, lp, r, b = state
    assert np.allclose(coords, c)
    assert np.allclose(log_prob, lp)
    check_rstate(rstate, r)
    assert np.allclose(blobs, b)
    assert "accepted=" in repr(state)

    unpickled = pickle.loads(pickle.dumps(state, -1))
    np.testing.assert_array_equal(unpickled.accepted, accepted)

    # Copying a State deep-copies accepted
    copied = State(state, copy=True)
    np.testing.assert_array_equal(copied.accepted, accepted)
    copied.accepted[:] = ~copied.accepted
    np.testing.assert_array_equal(state.accepted, accepted)

    # Duck-typed state objects without an accepted attribute still work
    class LegacyState:
        def __init__(self, s):
            self.coords = s.coords
            self.log_prob = s.log_prob
            self.blobs = s.blobs
            self.random_state = s.random_state

    legacy_copy = State(LegacyState(state), copy=True)
    assert legacy_copy.accepted is None


@pytest.mark.parametrize("thin_by", [1, 3])
@pytest.mark.parametrize(
    "move", [moves.StretchMove(), moves.GaussianMove(0.5)]
)
def test_sample_state_accepted_store_false(thin_by, move, seed=1234):
    def ll(x):
        return -0.5 * np.sum(x**2)

    nwalkers, ndim, nsteps = 16, 2, 10
    rng = np.random.RandomState(seed)
    p0 = rng.normal(size=(nwalkers, ndim))

    np.random.seed(seed)
    sampler_stored = EnsembleSampler(nwalkers, ndim, ll, moves=move)
    sampler_stored.run_mcmc(p0, nsteps, thin_by=thin_by, store=True)

    np.random.seed(seed)
    sampler_unstored = EnsembleSampler(nwalkers, ndim, ll, moves=move)
    accepted_counts = np.zeros(nwalkers, dtype=float)
    last_state = None
    for state in sampler_unstored.sample(
        p0, iterations=nsteps, thin_by=thin_by, store=False
    ):
        assert state.accepted is not None
        assert state.accepted.shape == (nwalkers,)
        assert state.accepted.dtype == bool
        accepted_counts += state.accepted
        last_state = state

    assert last_state is not None
    np.testing.assert_allclose(
        accepted_counts / nsteps, sampler_stored.acceptance_fraction
    )

    # run_mcmc with store=False also returns a State with accepted populated
    final_state = sampler_unstored.run_mcmc(p0, 5, store=False)
    assert final_state.accepted is not None
    assert final_state.accepted.shape == (nwalkers,)
    assert final_state.accepted.dtype == bool
