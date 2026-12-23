"""Picture of a mesh beside its STEP faces, coloured by the kind of surface.

python docs/images/render.py part.stl picture.png      (needs stl2step[verify] and vtk)
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import vtk
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

from stl2step import convert_file, verify

GROUPS = [
    ("plane", "#257de0", {"plane"}),
    ("cylinder, cone, sphere …", "#f47230", {"cylinder", "cone", "sphere", "torus"}),
    ("extrusion, revolution, helical", "#00b894", {"extrusion", "revolution", "helical"}),
    ("freeform", "#f2a600", {"freeform"}),
]


def rgb(text):
    return [int(text[i : i + 2], 16) / 255 for i in (1, 3, 5)]


def surface(tri, color, edges=False):
    data = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(tri.reshape(-1, 3)), deep=True))
    n = len(tri)
    ids = np.column_stack([np.full(n, 3), np.arange(3 * n).reshape(-1, 3)]).ravel()
    cells = vtk.vtkCellArray()
    cells.SetCells(n, numpy_to_vtkIdTypeArray(ids.astype(np.int64), deep=True))
    data.SetPoints(pts)
    data.SetPolys(cells)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(data)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(rgb(color))
    prop.SetInterpolationToFlat()
    prop.SetAmbient(0.35)
    prop.SetDiffuse(0.7)
    if edges:
        prop.EdgeVisibilityOn()
        prop.SetEdgeColor(0.15, 0.15, 0.15)
        prop.SetLineWidth(1)
    return actor


def contour(shape):
    pts, lines = vtk.vtkPoints(), vtk.vtkCellArray()
    for e in verify._explore(shape, TopAbs_EDGE):
        c = BRepAdaptor_Curve(TopoDS.Edge_s(e))
        lines.InsertNextCell(13)
        for t in np.linspace(c.FirstParameter(), c.LastParameter(), 13):
            q = c.Value(t)
            lines.InsertCellPoint(pts.InsertNextPoint(q.X(), q.Y(), q.Z()))
    data = vtk.vtkPolyData()
    data.SetPoints(pts)
    data.SetLines(lines)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(data)
    mapper.SetResolveCoincidentTopologyToPolygonOffset()
    mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0, -4)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(0.1, 0.1, 0.1)
    actor.GetProperty().SetLineWidth(1.5)
    return actor


def label(text, x, y, size=24, color="#1a1a1a"):
    actor = vtk.vtkTextActor()
    actor.SetInput(text)
    actor.SetPosition(x, y)
    prop = actor.GetTextProperty()
    prop.SetFontSize(size)
    prop.SetColor(rgb(color))
    return actor


def patch(x, y, color, size=18):
    """Filled square of the legend."""
    pts, cells = vtk.vtkPoints(), vtk.vtkCellArray()
    cells.InsertNextCell(4)
    for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
        cells.InsertCellPoint(pts.InsertNextPoint(x + a * size, y + b * size, 0))
    data = vtk.vtkPolyData()
    data.SetPoints(pts)
    data.SetPolys(cells)
    mapper = vtk.vtkPolyDataMapper2D()
    mapper.SetInputData(data)
    actor = vtk.vtkActor2D()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(rgb(color))
    return actor


def main(stl, png):
    with tempfile.TemporaryDirectory() as tmp:
        step, result = convert_file(stl, Path(tmp) / "part.step")
        shape = verify.read_step(step)
    BRepMesh_IncrementalMesh(shape, 0.01, False, 0.2, True)
    kinds = {}
    for f in map(verify._to_face, verify._explore(shape, TopAbs_FACE)):
        t = BRep_Tool.Triangulation_s(f, TopLoc_Location())
        if t is None:
            continue
        n = np.array([(p.X(), p.Y(), p.Z()) for p in map(t.Node, range(1, t.NbNodes() + 1))])
        i = np.array([t.Triangle(k).Get() for k in range(1, t.NbTriangles() + 1)]) - 1
        # the kind follows from the nearest triangle of the mesh
        kinds.setdefault(kind_of(n[i].mean(axis=1), result), []).append(n[i])
    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetSize(1600, 860)
    window.SetMultiSamples(8)
    rep = result.report
    left, right = vtk.vtkRenderer(), vtk.vtkRenderer()
    left.AddActor(surface(result.mesh.triangles, "#d9d9d9", edges=True))
    for _, color, names in GROUPS:
        for name in names & set(kinds):
            right.AddActor(surface(np.concatenate(kinds[name]), color))
    for f in verify._explore(shape, TopAbs_FACE):
        right.AddActor(contour(f))
    left.AddViewProp(label(f"STL: {rep.triangles} triangles", 30, 810))
    right.AddViewProp(label(f"STEP: {rep.faces} faces", 30, 810))
    for k, (text, color, _) in enumerate(GROUPS):
        x, y = 30 + 330 * (k % 2), 44 - 30 * (k // 2)
        right.AddViewProp(patch(x, y, color))
        right.AddViewProp(label(text, x + 30, y, 19))
    for r, box in ((left, (0, 0, 0.5, 1)), (right, (0.5, 0, 1, 1))):
        r.SetViewport(*box)
        r.SetBackground(1, 1, 1)
        window.AddRenderer(r)
        cam = r.GetActiveCamera()
        cam.SetPosition(1, -1.25, 0.9)
        cam.SetFocalPoint(0, 0, 0)
        cam.SetViewUp(0, 0, 1)
        cam.ParallelProjectionOn()
        r.ResetCamera()
        cam.Zoom(1.12)
        cam.SetWindowCenter(0, -0.06)
        r.ResetCameraClippingRange()
    window.Render()
    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.ReadFrontBufferOff()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(png)
    writer.SetInputConnection(grab.GetOutputPort())
    writer.Write()


def kind_of(points, result):
    """Most frequent kind of the mesh triangles next to some points."""
    centres = result.mesh.triangles.mean(axis=1)
    pick = points[:: max(1, len(points) // 9)]
    near = [int(((centres - p) ** 2).sum(axis=1).argmin()) for p in pick]
    names = [result.surfaces[result.region[i]].kind for i in near]
    return max(set(names), key=names.count)


if __name__ == "__main__":
    main(*sys.argv[1:3])
