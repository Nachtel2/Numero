"""Changing what's on screen in everyday words."""
import numpy as np
import pytest

from mathaide.edits import apply_edits
from mathaide.request import RequestError
from mathaide.visuals import visual_for

I3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def matrix(m=I3, v=(1, 2, 3)):
    settings = dict(matrices=[m], vectors=[v])
    return visual_for("matrix", settings)(settings)


def vectors(*vs):
    settings = dict(vectors=list(vs))
    return visual_for("vector", settings)(settings)


def value(visual, name):
    return visual.parts()[name].get()


@pytest.mark.parametrize("said, want", [
    ("set the z of v to 5", (1, 2, 5)), ("set the z component of v to negative two", (1, 2, -2)), ("make v's x 4", (4, 2, 3)),
    ("change the third entry of v to 7", (1, 2, 7)), ("change v to 3 2 1", (3, 2, 1)), ("make v (4,5,6)", (4, 5, 6)),
    ("v = 1, 1 and 1", (1, 1, 1)), ("set all three values of v to 2", (2, 2, 2)), ("increase every component of v by one", (2, 3, 4)),
    ("lower v by 1", (1, 2, 2)), ("move v up by 2", (1, 2, 5)), ("move v to the left by one", (0, 2, 3)), ("flip v", (-1, -2, -3)),
    ("make x of v negative", (-1, 2, 3)), ("cut v in half", (.5, 1, 1.5)), ("make v twice as long", (2, 4, 6)),
    ("make v three times bigger", (3, 6, 9)), ("make v longer", (1.5, 3, 4.5)), ("shrink v by a factor of 2", (.5, 1, 1.5)),
    ("set x to 1 and y to 2 and z to 4", (1, 2, 4)), ("set x and y of v to 0", (0, 0, 3)), ("set x of v to 5 and y to 6", (5, 6, 3)),
    ("double the y and halve the z of v", (1, 4, 1.5)), ("swap the x and z of v", (3, 2, 1)), ("make v equal to i-hat", (1, 0, 0)),
    ("point v straight up", (0, 0, 14**.5)), ("rotate v 90 degrees about the z axis", (-2, 1, 3)), ("rotate v by 90 degrees clockwise", (2, -1, 3)),
    ("zero out the z of v", (1, 2, 0)), ("increase z by 1", (1, 2, 4)), ("increase v by 50 percent", (1.5, 3, 4.5)),
    ("add 2 to x and 3 to y", (3, 5, 3)), ("take v and double it", (2, 4, 6)), ("v sub z equals four", (1, 2, 4)), ("set vz to 4", (1, 2, 4)),
    ("change z to one half", (1, 2, .5)), ("make the last number in v 8", (1, 2, 8)), ("add i-hat to v", (2, 2, 3)),
    ("reduce the y coordinate of v by one and a half", (1, .5, 3)), ("scale v by 2", (2, 4, 6)), ("multiply v by -1", (-1, -2, -3)),
    ("multiply the x of v by 3", (3, 2, 3)), ("double the vector", (2, 4, 6)), ("make the y three point five", (1, 3.5, 3)),
    ("raise z to 10", (1, 2, 10)), ("subtract 1 from the y of v", (1, 1, 3)), ("divide v by 2", (.5, 1, 1.5)), ("double x, y and z", (2, 4, 6)),
    ("set x y and z to 3 2 1", (3, 2, 1)), ("could you make the z value of v a bit bigger", (1, 2, 4)), ("set v to 0", (0, 0, 0)),
    ("the x of v should be 9", (9, 2, 3)), ("change the first number to 6", (6, 2, 3)), ("add (1,1,1) to v", (2, 3, 4)),
    ("double every dimension of v", (2, 4, 6)), ("double all 3 dimensions of v", (2, 4, 6)), ("bring z down by 1", (1, 2, 2)), ("turn v around", (-1, -2, -3)), ("change the y value from 2 to 5", (1, 5, 3)),
])
def test_changing_v(said, want):
    visual = matrix()
    assert apply_edits(said, visual), "not understood"
    assert np.allclose(value(visual, "v"), want)
    assert np.allclose(visual.total(), I3)


@pytest.mark.parametrize("said, columns", [
    ("double j-hat by two", {"j": (0, 2, 0)}), ("double j hat", {"j": (0, 2, 0)}), ("double jay hat", {"j": (0, 2, 0)}),
    ("Double J-Hat.", {"j": (0, 2, 0)}), ("double ĵ", {"j": (0, 2, 0)}), ("double j", {"j": (0, 2, 0)}), ("please double eye hat", {"i": (2, 0, 0)}),
    ("triple the k-hat vector", {"k": (0, 0, 3)}), ("add one to the y of j-hat", {"j": (0, 2, 0)}), ("raise the z of i-hat by 2", {"i": (1, 0, 2)}),
    ("reverse the direction of i-hat", {"i": (-1, 0, 0)}), ("halve k-hat", {"k": (0, 0, .5)}), ("double i-hat and j-hat", {"i": (2, 0, 0), "j": (0, 2, 0)}),
    ("swap i-hat and j-hat", {"i": (0, 1, 0), "j": (1, 0, 0)}), ("set the second column to 1 2 1", {"j": (1, 2, 1)}),
    ("set the bottom row to 1 0 2", {"i": (1, 0, 1), "k": (0, 0, 2)}), ("change the top right entry to 4", {"k": (4, 0, 1)}),
    ("set row 2 column 3 to 5", {"k": (0, 5, 1)}), ("double the matrix", {"i": (2, 0, 0), "j": (0, 2, 0), "k": (0, 0, 2)}),
    ("double the blue arrow", {"i": (2, 0, 0)}), ("could you please make j-hat's height three", {"j": (0, 1, 3)}),
    ("i want the z value of j-hat to be 3", {"j": (0, 1, 3)}), ("make j-hat point along the x axis", {"j": (1, 0, 0)}),
    ("stretch j-hat by 3", {"j": (0, 3, 0)}), ("make i-hat (1, 0, 2)", {"i": (1, 0, 2)}), ("set the z of i-hat to 1 and the x of k-hat to 2", {"i": (1, 0, 1), "k": (2, 0, 1)}),
    ("double all three columns", {"i": (2, 0, 0), "j": (0, 2, 0), "k": (0, 0, 2)}), ("rotate i-hat 90 degrees about the z axis", {"i": (0, 1, 0)}),
])
def test_changing_the_matrix(said, columns):
    visual = matrix()
    assert apply_edits(said, visual), "not understood"
    for name, start in zip("ijk", np.eye(3)):
        assert np.allclose(value(visual, name), columns.get(name, start)), name
    assert np.allclose(value(visual, "v"), (1, 2, 3))


@pytest.mark.parametrize("said, want", [
    ("make Av (2,4,6)", (2, 4, 6)), ("double Av", (6, 4, 6)), ("set the z of A v to 9", (3, 2, 9)), ("change the third dimension of Av to 1", (3, 2, 1)),
    ("increase the x of the result by 2", (5, 2, 3)), ("make the output 1 2 3", (1, 2, 3)), ("make the green arrow twice as long", (6, 4, 6)),
    ("set the x of av to 1, the y to 5 and the z to 0", (1, 5, 0)), ("flip a times v", (-3, -2, -3)), ("double all three dimensions of Av", (6, 4, 6)),
    ("change Av's y to 7", (3, 7, 3)), ("add 1 to every value of Av", (4, 3, 4)), ("make the x, y, and z of av 4, 5, and 6", (4, 5, 6)),
    ("double the x of av, triple the y, and halve the z", (6, 6, 1.5)), ("can we double the second dimension of av", (3, 4, 3)),
])
def test_changing_av_moves_v_to_match(said, want):
    visual = matrix(((1, 1, 0), (0, 1, 0), (0, 0, 1)))
    before = visual.total()
    assert apply_edits(said, visual), "not understood"
    assert np.allclose(value(visual, "Av"), want) and np.allclose(visual.total(), before)


@pytest.mark.parametrize("said, u, v", [
    ("double u", (2, 4, 6), (3, 2, 1)), ("make the first vector (1,1,1)", (1, 1, 1), (3, 2, 1)), ("set the z of the second vector to 0", (1, 2, 3), (3, 2, 0)),
    ("double the yellow one", (1, 2, 3), (6, 4, 2)), ("flip v", (1, 2, 3), (-3, -2, -1)), ("swap u and v", (3, 2, 1), (1, 2, 3)),
    ("set the x of u to 5 and the z of v to 6", (5, 2, 3), (3, 2, 6)), ("make v the same as u", (1, 2, 3), (1, 2, 3)), ("double both u and v", (2, 4, 6), (6, 4, 2)), ("double both vectors", (2, 4, 6), (6, 4, 2)),
    ("make them both twice as long", (2, 4, 6), (6, 4, 2)), ("change the x of both to 0", (0, 2, 3), (0, 2, 1)), ("add u to v", (1, 2, 3), (4, 4, 4)),
])
def test_changing_a_pair_of_vectors(said, u, v):
    visual = vectors((1, 2, 3), (3, 2, 1))
    assert apply_edits(said, visual), "not understood"
    assert np.allclose(value(visual, "u"), u) and np.allclose(value(visual, "v"), v)


@pytest.mark.parametrize("said, want", [
    ("double it", (6, 4)), ("set y to 5", (3, 5)), ("make it shorter", (2, 4 / 3)), ("make the vector (1,1)", (1, 1)), ("move it up 1", (3, 3)),
    ("rotate it 90 degrees", (-2, 3)), ("set the length to 26", None)])
def test_changing_a_flat_vector(said, want):
    visual = vectors((3, 2))
    assert apply_edits(said, visual)
    if want is None:
        assert np.linalg.norm(value(visual, "u")) == pytest.approx(26)
    else:
        assert np.allclose(value(visual, "u"), want)


def test_lengths():
    for said, length in (("set the length of v to 10", 10), ("normalize v", 1), ("make v a unit vector", 1), ("make v 4 units long", 4)):
        visual = matrix()
        assert apply_edits(said, visual)
        assert np.linalg.norm(value(visual, "v")) == pytest.approx(length), said


def test_it_undo_and_reset():
    visual = matrix()
    apply_edits("double j-hat", visual)
    apply_edits("set the z to 1", visual)  # still j-hat
    apply_edits("double it", visual)
    assert np.allclose(value(visual, "j"), (0, 4, 2))
    apply_edits("undo", visual)
    assert np.allclose(value(visual, "j"), (0, 2, 1))
    apply_edits("reset j-hat", visual)
    assert np.allclose(value(visual, "j"), (0, 1, 0))


def test_scale_sliders():
    visual = vectors((1, 2), (3, 1))
    assert apply_edits("set a to 2", visual) and visual.scales[0].target == 2
    with pytest.raises(RequestError, match="goes from"):
        apply_edits("set b to 9", visual)


@pytest.mark.parametrize("said, why", [
    ("set v to 5", "Which number of v"), ("set v to (1,2)", "3 numbers to change"), ("double u", "no vector u"), ("set v", "Change it to what"),
    ("divide v by 0", "zero"), ("double v and set u to 3", "no vector u"), ("set v to 1000000 1 1", "too big")])
def test_unclear_changes_explain_and_leave_things_alone(said, why):
    visual = matrix()
    with pytest.raises(RequestError, match=why):
        apply_edits(said, visual)
    assert np.allclose(value(visual, "v"), (1, 2, 3)) and np.allclose(visual.total(), I3)


def test_missing_and_unreachable():
    flat = matrix(((1, 2), (2, 4)), (1, 1))
    with pytest.raises(RequestError, match="k-hat"):
        apply_edits("double k-hat", flat)
    with pytest.raises(RequestError, match="squashes"):
        apply_edits("set av to (1,5)", flat)
    apply_edits("set av to (1,2)", flat)
    assert np.allclose(value(flat, "Av"), (1, 2))
    with pytest.raises(RequestError, match="no z"):
        apply_edits("set the z of v to 1", flat)


@pytest.mark.parametrize("said", [
    "show me a 3x3 matrix", "a singular matrix", "matrix [[1,2],[3,4]]", "rotate 90 degrees about the x axis", "reflect across the xy plane", "scale by 2",
    "taylor of sin x", "derivative at x = 2", "show me a limit", "another one", "vectors (1,2,3) and (4,5,6)", "dot product of u and v", "cross product",
    "show the eigenvectors", "hide the eigenvectors", "inverse", "make the matrix singular", "vector (1,2,3)", "plot x^2 + 2", "add two vectors",
    "a 3x3 matrix times a vector", "limit of 1/x as x goes to 0", "identity matrix", "multiply two 3x3 matrices", "a 3d vector", "matrix 1 2 3 4"])
def test_ordinary_requests_are_not_taken_for_changes(said):
    assert apply_edits(said, matrix()) is None
    assert apply_edits(said, vectors((1, 2, 3), (3, 2, 1))) is None
