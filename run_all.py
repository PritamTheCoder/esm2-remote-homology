"""Runs the full pipeline: fetch, compute similarities, evaluate, and plot, in order."""

import compute_similarities
import evaluate
import fetch_data
import make_figures


def main() -> None:
    """Runs each pipeline stage in sequence; every stage skips work it has already cached."""
    fetch_data.main()
    compute_similarities.main()
    evaluate.main()
    make_figures.main()


if __name__ == "__main__":
    main()
