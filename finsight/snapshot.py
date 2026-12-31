"""Export a reproducible, compressed subset of the filing archive for offline replay."""
import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from finsight import metrics

COLUMNS = ["ticker", "concept", "unit", "start", "end", "val", "form", "filed",
           "accn", "metric", "priority", "days"]


def read(path):
    """Accept only the normalized SEC forecast schema, without pickle or database writes."""
    facts = pd.read_csv(path, keep_default_na=False, na_values={"days": [""], "start": [""]},
                        dtype={"val": float, "days": float, "priority": int, "ticker": str,
                               "start": object, "accn": str}, float_precision="round_trip")
    if list(facts.columns) != COLUMNS or facts.empty:
        raise ValueError("Invalid forecast input schema")
    facts["start"] = facts.start.where(facts.start.notna(), None)
    facts["filed"] = pd.to_datetime(facts.filed, format="%Y-%m-%d")
    duration = (pd.to_datetime(facts.end) - pd.to_datetime(facts.start)).dt.days
    allowed = {(name, c, i) for name in ("revenue", "inventory") for i, c in enumerate(metrics.CONCEPTS[name])}
    observed = set(zip(facts.metric, facts.concept, facts.priority))
    if (not observed <= allowed or not facts.unit.eq("USD").all() or
            not facts.form.isin(["10-K", "10-Q"]).all() or not np.isfinite(facts.val).all() or
            not (facts.filed >= pd.to_datetime(facts.end)).all() or
            not np.allclose(duration, facts.days, equal_nan=True, atol=0, rtol=0)):
        raise ValueError("Invalid concepts, dates or values in forecast input")
    return facts


def export(db, through, path):
    from finsight.study import archive
    if not path.name.endswith(".csv.gz"):
        raise ValueError("Use a .csv.gz filename")
    facts = archive(through, db)
    raw = facts[COLUMNS].to_csv(index=False, lineterminator="\n").encode()
    with path.open("xb") as output:
        with gzip.GzipFile(fileobj=output, filename="", mode="wb", mtime=0) as stream:
            stream.write(raw)
    pd.testing.assert_frame_equal(facts, read(path), check_exact=True, check_dtype=False)
    return {"facts": len(facts), "tickers": facts.ticker.nunique(),
            "facts_sha256": hashlib.sha256(raw).hexdigest(),
            "gzip_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--through", required=True)
    args = parser.parse_args()
    print(export(args.db, args.through, args.path))
