"""Execute native official evaluator on small generated geometry fixtures."""

import argparse
import json
from pathlib import Path

from sanet.official import evaluate_culane


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--executable", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    root = Path(args.output).resolve()
    straight = "400 300 400 580\n"
    curve = "350 300 370 370 400 440 440 510 490 580\n"
    cases = dict(
        identity=(straight, straight, (1, 0, 0)),
        shifted=(straight, "900 300 900 580\n", (0, 1, 1)),
        missing=(straight, "", (0, 0, 1)),
        duplicate=(straight, straight + straight, (1, 1, 0)),
        curved_identity=(curve, curve, (1, 0, 0)),
    )
    results = {}
    for name, (annotation, prediction, expected) in cases.items():
        base = root / name
        for folder, content in [("annotation", annotation), ("prediction", prediction)]:
            directory = base / folder
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "fixture.lines.txt").write_text(content, encoding="utf-8")
        listing = base / "list.txt"
        listing.write_text("/fixture.jpg\n", encoding="utf-8")
        result = evaluate_culane(
            args.executable, base / "annotation", base / "prediction", listing, base / "out"
        )
        assert tuple(result[k] for k in ["tp", "fp", "fn"]) == expected, (name, result)
        results[name] = result
    (root / "verified.json").write_text(
        json.dumps(dict(generated_fixtures=True, cases=results), indent=2), encoding="utf-8"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
