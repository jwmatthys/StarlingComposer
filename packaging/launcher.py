import sys

from starling_composer.__main__ import main

if __name__ == "__main__":
    if sys.argv[1:] == ["--packaging-smoke-test"]:
        from starling_composer._packaging_smoke_test import run

        run()
    else:
        raise SystemExit(main())
