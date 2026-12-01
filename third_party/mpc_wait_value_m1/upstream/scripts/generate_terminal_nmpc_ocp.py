#!/usr/bin/env python3
"""Compatibility launcher for the canonical Terminal NMPC landing OCP generator.

The landing formulation lives only in generate_terminal_landing_ocp.py.  This
entry point is retained so older local commands do not create a second symbolic
implementation.
"""

from generate_terminal_landing_ocp import main


if __name__ == "__main__":
    raise SystemExit(main())
