"""Every visual the aide knows, keyed by the kind a request asks for."""
import numpy as np

from mathaide.examples import SPACE_VECTORS, matrix_examples
from mathaide.visuals.base import Plot
from mathaide.visuals.counting import COUNTING, Counting
from mathaide.visuals.curves import Curve, Pieces, Polar, Several
from mathaide.visuals.chance import Bayes, Distribution, Test
from mathaide.visuals.data import CHARTS, Data, Scatter
from mathaide.visuals.fields import Field, Slopes, SpaceField
from mathaide.visuals.learning import LEARNING, Learning
from mathaide.visuals.fourier import Fourier
from mathaide.visuals.limit import Limit
from mathaide.visuals.matrices import Matrices
from mathaide.visuals.planes import ComplexMap, Fractal, NumberLine, Venn
from mathaide.visuals.relations import Contour, Implicit
from mathaide.visuals.riemann import Riemann
from mathaide.visuals.sampling import SAMPLING, Sampling
from mathaide.shapes import SOLID
from mathaide.visuals.groups import FlatTogether, SolidTogether
from mathaide.visuals.shapes import FlatShapes, SolidShapes
from mathaide.visuals.spaces import Spaces, SpaceVectors
from mathaide.visuals.surfaces import ParametricSurface, SpaceCurve, Surface
from mathaide.visuals.tangent import Tangent
from mathaide.visuals.taylor import Taylor
from mathaide.visuals.vectors import Vectors

VISUALS = {v.kind: v for v in (Plot, Taylor, Tangent, Riemann, Fourier, Limit, Vectors, Matrices, FlatShapes,
                              Data, Scatter, Distribution, Sampling, Test, Bayes,
                              Several, Pieces, Curve, Polar, Implicit, Contour, Surface, SpaceCurve, Field, Slopes, ComplexMap, NumberLine, Venn, Fractal, Counting, Learning)}


def visual_for(kind: str, params: dict):
    """The class that draws this request: matrices and vectors look different at different sizes."""
    if kind == "vector":
        flat = params.get("size", 2) == 2 and all(len(v) == 2 for v in params.get("vectors", []))
        return Vectors if flat else SpaceVectors
    if kind == "surface":
        return ParametricSurface if "sheet" in params else Surface
    if kind == "field":
        return SpaceField if len(params.get("field", ())) == 3 else Field
    if kind == "data":
        return CHARTS[params.get("chart", "bars")]
    if kind == "counting":
        return COUNTING[params.get("about", "choose")]
    if kind == "learning":
        return LEARNING[params.get("about", "mlp")]
    if kind == "sampling":
        return SAMPLING[params.get("about", "means")]
    if kind == "shape" and "group" in params:
        return SolidTogether if params["group"][0]["shape"] in SOLID else FlatTogether
    if kind == "shape":
        return SolidShapes if params.get("shape") in SOLID else FlatShapes
    if kind != "matrix":
        return VISUALS[kind]
    shapes = [np.shape(m) for m in params.get("matrices", [])] or [params.get("size", (2, 2))]
    return Matrices if all(shape == (2, 2) for shape in shapes) else Spaces


def examples_for(kind: str, params: dict) -> list[dict]:
    if kind == "matrix" and "size" in params:
        return [dict(matrices=[m]) for m in matrix_examples(params["size"])]
    if kind == "vector" and params.get("size") == 3:
        # The clearest cross product has both vectors on the floor and the result straight up.
        first = [[(2.0, 0.0, 0.0), (1.0, 1.5, 0.0)]] if params.get("operation") == "cross" else []
        return [dict(vectors=v) for v in first + SPACE_VECTORS]
    if kind in ("data", "sampling", "counting", "learning"):
        key = "chart" if kind == "data" else "about"
        return [e for e in VISUALS[kind].examples if params.get(key) in (None, e[key])]
    if kind == "shape":
        wanted = [e for e in VISUALS[kind].examples if params.get("shape") in (None, e["shape"]) and params.get("n") in (None, e.get("n"))]
        if "solid" in params:
            wanted = [e for e in wanted if (e["shape"] in SOLID) == params["solid"]]
        return wanted or [{}]
    return VISUALS[kind].examples
