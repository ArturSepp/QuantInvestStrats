{{ objname | escape | underline }}

.. currentmodule:: {{ module }}

.. autofunction:: {{ objname }}

{% set title, target = signal_methodology[fullname] %}
.. only:: html

   See `{{ title }} <../../{{ target }}>`__ for the methodology.

.. only:: not html

   See `{{ title }} <https://quantinveststrats.readthedocs.io/en/stable/{{ target }}>`__ for the methodology.
