FL Strategies
=============


Differential privacy (experimental)
-----------------------------------

DP training is only wired for :class:`flamby.strategies.FedAvg` and the adaptive
variants (:class:`flamby.strategies.FedAdam`, :class:`flamby.strategies.FedYogi`,
:class:`flamby.strategies.FedAdagrad`). Pass ``dp_target_epsilon``,
``dp_target_delta`` and ``dp_max_grad_norm`` together; noise is calibrated with
Opacus' RDP accountant for a fixed horizon of ``nrounds * num_updates``
Poisson-sampled steps, using a conservative sampling rate that covers both the
sampler actually consumed and the rate the accountant derives from it, so the
round loop cannot silently run past the budget. ``FedProx``, ``Scaffold``
and ``Cyclic`` reject DP options with ``NotImplementedError``;
``FedAvgFineTuning`` does not expose them.

This path is experimental and scoped, not a production privacy guarantee. It
needs per-example mean losses that are separable across examples (for example
binary cross-entropy); losses such as Cox or batch-level Dice are not supported,
and client-level DP is out of scope. ``log=True`` is rejected under DP because
per-batch losses are private. Seeded runs are reproducible, not secure: Opacus
runs with ``secure_mode`` off, so noise comes from a pseudo-random generator.
Each ``_Model`` only guards its own step budget, so separate runs compose and
accumulate privacy loss.


Federated Averaging
-------------------

.. autoclass:: flamby.strategies.FedAvg
   :members:
   :undoc-members:

FedAdam
-------

.. autoclass:: flamby.strategies.FedAdam
   :members:
   :undoc-members:
   :inherited-members:

FedYogi
-------

.. autoclass:: flamby.strategies.FedYogi
   :members:
   :inherited-members:
   :undoc-members:


FedAdagrad
----------

.. autoclass:: flamby.strategies.FedAdagrad
   :members:
   :undoc-members:
   :inherited-members:


Cyclic & RandomWalk
-------------------

.. autoclass:: flamby.strategies.Cyclic
   :members:
   :undoc-members:
   :inherited-members:


FedProx
-------

.. autoclass:: flamby.strategies.FedProx
   :members:
   :undoc-members:
   :inherited-members:


Scaffold
--------

.. autoclass:: flamby.strategies.Scaffold
   :members:
   :undoc-members:
   :inherited-members:

