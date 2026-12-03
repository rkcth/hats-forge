"""Allow invoking via `python -m hats_forge`."""

from hats_forge.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
