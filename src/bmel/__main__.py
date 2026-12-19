"""Allow running ``bmel`` via ``python -m bmel``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
