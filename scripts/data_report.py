"""Write results/unsw_data.json: uv run python scripts/data_report.py"""

import json

from nids.data.report import unsw_report
from nids.evaluation.experiment import RESULTS


def main():
    text = json.dumps(unsw_report(), indent=2)
    (RESULTS / "unsw_data.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
