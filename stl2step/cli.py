"""Command line interface."""

import argparse
import os
import sys

from stl2step import __version__, pipeline


def parser():
    """Build the argument parser."""
    p = argparse.ArgumentParser(
        prog="stl2step",
        description="Reverse engineer STL meshes into compact STEP files made of "
        "planes, cylinders, cones, spheres, tori, ellipsoids and swept surfaces.",
    )
    p.add_argument("input", nargs="+", help="STL file(s), binary or ASCII")
    p.add_argument("-o", "--output", help="output file (single input) or directory")
    p.add_argument(
        "-t",
        "--tolerance",
        type=float,
        metavar="MM",
        help="largest accepted deviation; larger values give fewer, cleaner surfaces "
        "(default: only the rounding noise of the file)",
    )
    p.add_argument(
        "-a",
        "--max-angle",
        type=float,
        default=31.0,
        metavar="DEG",
        help="largest angle between facets of one smooth surface (default: 31)",
    )
    p.add_argument(
        "--only",
        metavar="KINDS",
        help="comma separated surface kinds to use: " + ", ".join(pipeline.KINDS),
    )
    p.add_argument(
        "--no-construction",
        action="store_true",
        help="do not write axes and centre points",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="read the STEP file back with OpenCASCADE and compare it with the mesh",
    )
    p.add_argument("--max-volume-error", type=float, metavar="PERCENT", help="limit for --verify")
    p.add_argument("--max-area-error", type=float, metavar="PERCENT", help="limit for --verify")
    p.add_argument("--max-distance", type=float, metavar="MM", help="limit for --verify")
    p.add_argument("-q", "--quiet", action="store_true", help="print errors only")
    p.add_argument("--version", action="version", version=__version__)
    return p


def print_report(rep, patterns=()):
    """Human readable summary."""
    print(f"  triangles:          {rep.triangles:9d}  ({'closed' if rep.closed else 'open'} mesh)")
    for name, n in sorted(rep.surfaces.items(), key=lambda x: pipeline.KINDS.index(x[0])):
        print(f"  {name + ':':19s} {n:9d}")
    if rep.single_triangles:
        print(f"  thereof unrecognised single triangles: {rep.single_triangles}")
    for p in patterns:
        print(f"  pattern: {p.label}")
    curves = ", ".join(f"{n} {k}{'s' if n != 1 else ''}" for k, n in rep.curves.items())
    print(f"  contours:           {curves or 'none'}")
    print(f"  largest deviation:  {rep.max_deviation:9.2g}  (tolerance {rep.tolerance:.2g})")
    print(f"  time:               {sum(rep.seconds.values()):8.2f}s")


def main(argv=None):
    """Entry point; returns the exit code."""
    par = parser()
    args = par.parse_args(argv)
    kinds = pipeline.KINDS
    if args.only:
        kinds = tuple(k.strip() for k in args.only.split(","))
    try:
        opt = pipeline.Options(args.tolerance, args.max_angle, kinds, not args.no_construction)
    except ValueError as e:
        par.error(str(e))
    to_dir = args.output and (os.path.isdir(args.output) or len(args.input) > 1)
    if to_dir:
        os.makedirs(args.output, exist_ok=True)
    status = 0
    for src in args.input:
        dst = args.output
        if to_dir:
            stem = os.path.splitext(os.path.basename(src))[0]
            dst = os.path.join(args.output, stem + ".step")
        try:
            dst, result = pipeline.convert_file(src, dst, opt)
        except (OSError, ValueError) as e:
            print(f"stl2step: {e}", file=sys.stderr)
            status = 1
            continue
        if not args.quiet:
            print(f"{src} -> {dst}")
            print_report(result.report, result.patterns)
        if args.verify and not _verify(dst, result, args):
            status = 2
    return status


def _verify(dst, result, args):
    from stl2step import verify

    rep = result.report
    lim = verify.Limits(distance=args.max_distance)
    if args.max_volume_error is not None:
        lim.volume = abs(rep.volume) * args.max_volume_error / 100
    if args.max_area_error is not None:
        lim.area = rep.area * args.max_area_error / 100
    try:
        v = verify.compare(dst, result.mesh, rep.tolerance, lim)
    except RuntimeError as e:
        print(f"stl2step: {e}", file=sys.stderr)
        return False
    if not args.quiet:
        print(f"  volume STEP / STL:  {v.volume:.6g} / {v.mesh_volume:.6g}")
        print(f"  area STEP / STL:    {v.area:.6g} / {v.mesh_area:.6g}")
        print(f"  STL vertex - STEP:  {v.vertex_distance:.3g}")
        print(f"  STEP point - STL:   {v.back_distance:.3g}")
    for text in v.problems:
        print(f"stl2step: {dst}: {text}", file=sys.stderr)
    if not args.quiet:
        print(f"  verification:       {'ok' if v.ok else 'FAILED'}")
    return v.ok


if __name__ == "__main__":
    sys.exit(main())
