# -*- coding: utf-8 -*-

import numpy as np

from emcee.moves import GaussianMove


def test_full_covariance_proposal_is_independent_per_walker():
    # With a full (non-diagonal-only-shaped) covariance matrix, each
    # walker must receive its own independent proposal step. Before the
    # fix, rng.multivariate_normal was called without `size`, so a
    # single vector was drawn and broadcast identically to every
    # walker.
    ndim = 2
    nwalkers = 8
    cov = np.array([[1.0, 0.3], [0.3, 1.0]])
    move = GaussianMove(cov, mode="vector")

    rng = np.random.RandomState(0)
    x0 = np.random.RandomState(1).randn(nwalkers, ndim)

    xnew, factors = move.get_proposal(x0, rng)

    assert xnew.shape == x0.shape
    deltas = xnew - x0
    # Not every walker's step should be identical.
    assert not np.allclose(deltas, deltas[0])


def test_vector_proposal_shares_one_scale_per_step():
    class FixedQuantiles(np.random.RandomState):
        quantiles = iter([0.25, 0.75])

        def uniform(self, low, high):
            return low + next(self.quantiles) * (high - low)

    move = GaussianMove(4.0, mode="vector", factor=4.0)
    x0 = np.zeros((4, 2))
    rng = FixedQuantiles(42)
    reference = np.random.RandomState(42)

    for scale in (0.5, 2.0):
        xnew, _ = move.get_proposal(x0, rng)
        expected = 2.0 * scale * reference.randn(*x0.shape)
        np.testing.assert_allclose(xnew, expected)
