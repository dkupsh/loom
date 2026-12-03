"""Replay a correction corpus once and persist its starts for the loaded build.

Training processes restore only starts that a receipt written here admits.
"""

import argparse
from pathlib import Path

from ._corpus_starts import VERIFY_COMMAND
from .corpus import ROLLOUT_STEPS, CorrectionCorpus


def main(argv=None):
    parser = argparse.ArgumentParser(prog=VERIFY_COMMAND, description=__doc__)
    parser.add_argument("corpus", type=Path, help="published correction corpus directory")
    parser.add_argument("--workers", type=int, required=True,
                        help="concurrent root replays, further bounded by available memory")
    parser.add_argument("--start-directory", type=Path, default=None,
                        help="write starts here instead of inside a read-only corpus")
    parser.add_argument("--rollout-steps", type=int, default=ROLLOUT_STEPS,
                        help="fixed-action transitions compared per root")
    arguments = parser.parse_args(argv)
    corpus = CorrectionCorpus.open(arguments.corpus)
    directory = corpus.verify_starts(
        arguments.corpus, workers=arguments.workers,
        start_directory=arguments.start_directory, rollout_steps=arguments.rollout_steps,
    )
    print(directory)


if __name__ == "__main__":
    main()
