"""stages — the BODY of a gated stage, with every mount and every commit as a parameter.

A module here holds what a ``modal/fns.py`` ``@app.function`` used to inline: the order of
operations, the residency discipline, the path composition and the loud-failure guards. What it
does NOT hold is the gate — the decorator, the image, the Volume mounts, the secrets, the timeout
and the cost line all stay in ``modal/``, and the ``@app.function`` becomes a thin wrapper that
builds the roots, hands over the commit callbacks and calls in here.

The point of the split is that the SAME body runs off Modal. ``local/`` reaches these functions
with three plain directories and no-op commits and gets the identical order of operations — not a
second implementation that drifts from the metered one. So every parameter this package introduces
MUST default to what the Modal call already did; a default that changes Modal behaviour turns an
extraction into a rewrite, and ``tests/test_qwen_edit_stage_extraction.py`` compares the moved
bodies against the base revision's AST for exactly that reason.

THE PACKAGE RULE, and it is deliberately NOT ``runners/``'s rule:

* ``torch``, the filesystem, and heavy FUNCTION-LOCAL imports are ALLOWED. ``runners/__init__.py``
  forbids all three because a runner translates a manifest into another trainer's dialect and must
  be assertable byte-for-byte on CPU. These are stage bodies; they load weights and write caches.
* ``modal`` is NOT. No module here may ``import modal`` / ``from modal``, and none may ``.spawn(``
  or ``.remote(``. That is what lets ``local/`` import a stage body without the Modal SDK — the
  same assertion ``tests/test_local_runner.py`` makes over ``local/*.py``, applied to this package
  by ``tests/test_stages_package_purity.py``.
* Heavy imports stay function-local (Anti-Pattern 6). Importing a module from this package must
  cost nothing, because the $0 gates in ``modal/entrypoint.py`` and ``local/`` import it before
  they know whether the run will be approved.
"""
