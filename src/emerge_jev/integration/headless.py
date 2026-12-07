"""python -m emerge_jev.integration.headless --decision-config ... [EMERGE args]"""
import argparse
import runpy
import sys

from .emerge import install_hooks


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--decision-config", required=True)
    args, rest = parser.parse_known_args()
    install_hooks(args.decision_config)
    sys.argv = ["Emerge.cli.headless", *rest]
    runpy.run_module("Emerge.cli.headless", run_name="__main__")


if __name__ == "__main__":
    main()
