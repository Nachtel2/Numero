"""Shared look, so every visual belongs to the same family."""
BACKGROUND = "#11151C"
INK = "#E8E6E3"
MUTED = "#8A93A3"
GRID = "#252C38"
AXIS = "#5B6678"
PANEL = "#181E28"

MAIN = "#58C4DD"      # the function being studied
ACCENT = "#FFD166"    # the thing built from it (polynomial, tangent, rectangles)
THIRD = "#B99BE0"     # a third direction, in space
HANDLE = "#FC6255"    # anything that can be dragged
GOOD = "#83C167"      # regions where something holds

PALETTE = (MAIN, ACCENT, THIRD, GOOD, HANDLE, "#F4A9C0", "#5CD0B3", "#C98A4B", "#9CDCEB", "#A8A29A")  # parts of a whole

MARK = "#FF5CA8"      # what a request highlights or adds
COLOURS = {"red": "#FF4D4D", "orange": "#FF9F45", "yellow": ACCENT, "green": GOOD, "blue": MAIN, "purple": THIRD, "pink": MARK, "white": INK}

# Screen regions in manim units (the frame is 14.22 x 8): left, right, bottom, top
PLOT = (-6.9, 3.35, -3.2, 2.0)
SIDE = (3.75, 6.85, -3.2, 2.0)
TABS = (-6.9, 6.85, 2.03, 2.33)   # right above the plot
TITLE_Y = 3.34
FORMULA_Y = 2.7
BAR = (-7.2, 7.2, 3.68, 4.0)     # the menu bar
PROMPT = (-6.9, 6.85, -3.8, -3.3)
