"""python -m factorlab download|research|test|robustness|survivorship|report"""
import sys

from . import data, pipeline


def download():
    m = data.load_membership(refresh=True)
    syms = data.all_tickers_since(m, "2005-01-01") + [data.BENCHMARK, "RSP"]
    data.download_prices(syms)
    data.fetch_prices("^IRX").to_frame("IRX").to_parquet(data.DATA / "irx.parquet")


def report():
    from . import report as r
    r.build_all()


STEPS = {
    "download": download,
    "research": pipeline.run_research,
    "test": pipeline.run_test,
    "robustness": pipeline.run_robustness,
    "survivorship": pipeline.run_survivorship,
    "report": report,
}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in STEPS:
        print(__doc__)
        sys.exit(1)
    STEPS[sys.argv[1]]()
