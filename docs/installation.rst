Installation
============

`assyst` requires at least python 3.11 and has been tested on CPython.

Install via PyPI

.. code-block:: bash

   pip install assyst

or conda-forge

.. code-block:: bash

   conda install -c conda-forge assyst


Optional Dependencies
---------------------

ASSYST requires some ASE calculators to perform structure relaxations, but is agnostic to which specifically.
The example notebooks use either builtin ASE calculators or the
`Graph Atomic Cluster Expansion <https://gracemaker.readthedocs.io/en/latest/>`_.
These are only required to simulate acquiring reference data.
If you will use DFT or other simulation engines as training data, you won't need them.

When using pip, you can install the necessary packages with the ``grace`` optional dependency

.. code-block:: bash

   pip install assyst[grace]

When installing via conda follow the instructions on the GRACE home page or try the ``grace-tensorpotential`` package
from conda-forge.

The example notebooks also fit simple Atomic Cluster Expansion models, though not technically part of the ASSYST
workflow.
Subsetting via leverage scores requires ACE or your own :class:`~assyst.subset.leverage.Featurizer`:
:class:`~assyst.subset.leverage.AceFeaturizer` scores structures on the same linear ACE basis such a fit would use,
while :class:`~assyst.subset.leverage.RadialFeaturizer` and the rest of :mod:`assyst.subset.leverage` need nothing
beyond the base install.

When using pip, you can install ACE with the ``ace`` optional dependency

.. code-block:: bash

   pip install assyst[ace]

``python-ace`` ships wheels up to CPython 3.13; on newer pythons install the conda-forge package instead or follow
the `instructions <https://pacemaker.readthedocs.io/en/latest/pacemaker/install/>`_.

.. code-block:: bash

   conda install -c conda-forge python-ace 'setuptools<81' 'numpy<2.4'
