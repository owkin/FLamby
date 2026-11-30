FL Strategies
=============


What is shared between clients
------------------------------

FedAvg, FedAdam, FedYogi, FedAdagrad, FedProx and Scaffold only aggregate and
communicate ``model.parameters()`` (see
``flamby.strategies.utils._Model._get_current_params``, which explicitly
excludes buffers). Consequently, during federation, BatchNorm affine
parameters are shared, but its running mean, running variance and number of
tracked batches remain local to each client. This is a SiloBN-style setup: it
is not full FedBN (which also keeps affine parameters local), and it is not a
claim about what the original papers intended historically. FedAvgFineTuning
uses the same parameter-only aggregation, but its parameters diverge after the
personalization step, so there the clients do not end up with shared
parameters.

Because of this, the model returned for a client is not necessarily the right
model for another client. The benchmark therefore evaluates each client's
local test set with that client's own model, while the pooled test set is
evaluated with the model of client 0 (``models[0]``). The pooled score is
consequently not a personalized pooled score: it depends on the choice of
client 0 and on that client's local state, so it may be better or worse than a
per-client pooled score. This caveat is reported as a ``RuntimeWarning`` when
a strategy has BatchNorm modules or is FedAvgFineTuning. Cyclic is evaluated
with a single model because its sequential full-state handover is a different
contract.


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

