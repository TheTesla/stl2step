"""Convert and verify the benchmark parts and record the results.

    python benchmarks/run.py                          # examples/stl
    python benchmarks/run.py --reference DIR          # plus the reference set
    python benchmarks/run.py --reference DIR -k nut   # only matching names

Writes ``benchmarks/results/<name>.json``.  Every part runs in a process of its
own, so a crash or a time-out in OpenCASCADE only affects that part.
"""

import argparse
import glob
import json
import multiprocessing
import os
import platform
import time
from pathlib import Path

HERE = Path(__file__).parent


def measure(path, tolerance, verify, out):
    """Convert one file; the measured values go into the dict ``out``."""
    from stl2step import Options, convert_file

    dst = HERE / "results" / "step" / (Path(path).stem[:80] + ".step")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    _, r = convert_file(path, dst, Options(tolerance=tolerance))
    rep = r.report
    out.update(
        seconds=round(time.perf_counter() - t, 3),
        triangles=rep.triangles,
        closed=rep.closed,
        faces=rep.faces,
        surfaces=rep.surfaces,
        single_triangles=rep.single_triangles,
        tolerance=rep.tolerance,
        stl_bytes=84 + 50 * rep.triangles,
        step_bytes=os.path.getsize(dst),
    )
    if not verify:
        return
    from stl2step.verify import compare

    v = compare(dst, r.mesh, rep.tolerance)
    out.update(
        valid=v.valid,
        volume_error=v.volume / v.mesh_volume - 1 if rep.closed else None,
        area_error=v.area / v.mesh_area - 1,
        vertex_distance=v.vertex_distance,
        centroid_distance=v.centroid_distance,
        back_distance=v.back_distance,
        problems=v.problems,
    )


def run(path, tolerance, verify, limit):
    """Measure in a separate process."""
    with multiprocessing.Manager() as m:
        out = m.dict()
        p = multiprocessing.get_context("spawn").Process(
            target=measure, args=(str(path), tolerance, verify, out)
        )
        p.start()
        p.join(limit)
        if p.is_alive():
            p.kill()
            p.join()
            out["problems"] = [f"no result within {limit} s"]
        elif p.exitcode:
            out["problems"] = [f"process ended with code {p.exitcode}"]
        return dict(out)


def parts(args):
    """Yield (set, name, path)."""
    for f in sorted((HERE.parent / "examples" / "stl").glob("*.stl")):
        yield "examples", f.stem, f
    if args.reference:
        listed = json.loads((HERE / "reference_set.json").read_text())["parts"]
        for name, part in listed.items():
            found = glob.glob(str(Path(args.reference) / part["glob"]))
            # a converted STEP file may lie beside the mesh
            found = [f for f in found if f.lower().endswith(".stl")]
            if found:
                yield "reference", name, min(found, key=os.path.getsize)
            else:
                print(f"{name}: no file matches {part['glob']}")


def main():
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--reference", default=os.environ.get("STL2STEP_REFERENCE"), metavar="DIR")
    p.add_argument("-k", default="", metavar="TEXT", help="only parts whose name contains TEXT")
    p.add_argument("-t", "--tolerance", type=float)
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--name", default="latest", help="name of the result file")
    args = p.parse_args()
    res = {"machine": f"{platform.machine()}, {os.cpu_count()} threads", "parts": {}}
    head = f"{'part':20s}{'triangles':>10s}{'faces':>7s}{'single':>7s}{'s':>8s}"
    print(head + f"{'dV/V':>10s}{'dA/A':>10s}{'dist':>9s}  result")
    for group, name, path in parts(args):
        if args.k not in name:
            continue
        r = run(path, args.tolerance, not args.no_verify, args.timeout)
        res["parts"][name] = {"set": group, **r}
        if "faces" not in r:
            print(f"{name:20s} {r['problems']}", flush=True)
            continue
        text = f"{name:20s}{r['triangles']:10d}{r['faces']:7d}{r['single_triangles']:7d}"
        text += f"{r['seconds']:8.2f}"
        if "valid" in r:
            vol = r["volume_error"]
            text += f"{vol:10.1e}" if vol is not None else f"{'open':>10s}"
            text += f"{r['area_error']:10.1e}{r['vertex_distance']:9.2g}"
            text += "  " + ("; ".join(r["problems"]) or "ok")
        elif r.get("problems"):
            text += "  " + "; ".join(r["problems"])
        print(text, flush=True)
        out = HERE / "results" / f"{args.name}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
