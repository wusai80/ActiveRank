"""Path-only compatibility adapter for the frozen experiment runner.

The existing sha helper accepts Path objects; verification passes strings from
JSON. Normalize that argument without changing any model input or algorithm.
"""
import argparse
from pathlib import Path
import mmqa_methods_diagnostic8 as run

_path_sha = run.sha
run.sha = lambda path: _path_sha(Path(path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['collect', 'parameters', 'evaluate', 'verify'])
    getattr(run, parser.parse_args().command)()
