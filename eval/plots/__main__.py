"""Plot saved candidate-pair results or matched live evaluation rows."""
import argparse
import json
from pathlib import Path

from eval.io import read_records
from .charts import plot_live, plot_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("pairs", "live"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    function = plot_pairs if args.kind == "pairs" else plot_live
    print(json.dumps(function(read_records(args.input), args.output), indent=2))


if __name__ == "__main__":
    main()
