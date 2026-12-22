Criterion classes
=================

Each criterion is also a class, which evaluates its damage parameter on any planes. The methods
``damage``, ``objective``, ``critical_plane`` and ``critical_planes`` are those of the base class `exact_cp.Criterion`, at
the end of the page.

.. currentmodule:: exact_cp

.. autosummary::

   FatemiSocie
   SmithWatsonTopper
   Findley
   Matake
   McDiarmid
   CarpinteriSpagnoli
   LiuVSE
   ModifiedKBM
   ModifiedSWT
   GeneralizedStrainEnergy
   Criterion

.. autoclass:: FatemiSocie
   :show-inheritance:

.. autoclass:: SmithWatsonTopper
   :show-inheritance:

.. autoclass:: Findley
   :show-inheritance:

.. autoclass:: Matake
   :show-inheritance:

.. autoclass:: McDiarmid
   :show-inheritance:

.. autoclass:: CarpinteriSpagnoli
   :show-inheritance:

.. autoclass:: LiuVSE
   :show-inheritance:

.. autoclass:: ModifiedKBM
   :show-inheritance:

.. autoclass:: ModifiedSWT
   :show-inheritance:

.. autoclass:: GeneralizedStrainEnergy
   :show-inheritance:

.. autoclass:: Criterion()
   :members: critical_plane, critical_planes, damage, objective
