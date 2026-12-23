"""Print the recorded results as Markdown tables.

python benchmarks/table.py [benchmarks/results/latest.json]
"""

import json
import sys
from pathlib import Path


def number(x, form):
    """Format a value that may be missing."""
    return "–" if x is None else format(x, form)


def main():
    """Command line entry point."""
    path = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "results" / "latest.json"
    parts = json.loads(Path(path).read_text())["parts"]
    for group in ("examples", "reference"):
        print(f"\n**{group}**\n")
        print(
            "| part | triangles | faces | single | time / s | STEP/STL | ΔV/V | ΔA/A ",
            end="",
        )
        print("| vertex dist. / mm | tolerance / mm | valid | within limits |")
        print("|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|---|")
        for name, r in parts.items():
            if r["set"] != group:
                continue
            if "faces" not in r:
                print(f"| {name} | " + " | ".join(["–"] * 9) + " | no result | no |")
                continue
            valid = {True: "yes", False: "no", None: "not verified"}[r.get("valid")]
            cells = [
                name,
                r["triangles"],
                r["faces"],
                r["single_triangles"],
                number(r["seconds"], ".2f"),
                number(r["step_bytes"] / r["stl_bytes"], ".3f"),
                number(r.get("volume_error"), ".1e"),
                number(r.get("area_error"), ".1e"),
                number(r.get("vertex_distance"), ".2g"),
                number(r["tolerance"], ".2g"),
                valid,
                "–" if valid == "not verified" else "no" if r["problems"] else "yes",
            ]
            print("| " + " | ".join(map(str, cells)) + " |")


if __name__ == "__main__":
    main()
