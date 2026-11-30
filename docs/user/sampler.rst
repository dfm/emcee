.. _sampler:

The Ensemble Sampler
====================

Standard usage of ``emcee`` involves instantiating an
:class:`EnsembleSampler`.

``sampler.get_chain()`` returns the stored samples with axes
``(step, walker, parameter)``. Here the sampler has stored 10 steps for
4 walkers with 2 parameters each.

.. code-block:: pycon

    >>> sampler.get_chain().shape
    (10, 4, 2)
    >>> sampler.get_chain(discard=2, thin=3).shape
    (2, 4, 2)
    >>> sampler.get_chain(discard=2, thin=3, flat=True).shape
    (8, 2)

After skipping the first two steps, ``thin=3`` keeps the last step in each
complete group of three. These are steps 4 and 7 using zero-based indices in
the stored chain. Each retained step contributes all four walkers, so
``flat=True`` gives eight rows with one column per parameter.

.. autoclass:: emcee.EnsembleSampler
   :inherited-members:

Note that several of the :class:`EnsembleSampler` methods return or consume
:class:`State` objects:

.. autoclass:: emcee.State
   :inherited-members:
