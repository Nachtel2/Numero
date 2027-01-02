# Numero

Ask for a piece of maths, get an animated visual you can play with straight away.
Everything is drawn live by [manim](https://github.com/3b1b/manim) (3b1b's `manimgl`).
Ask out loud, or type in the debug text box.

> **It doesn't work properly on macOS yet.** It installs and passes its tests there, but with a window open, screen pixels get written over the
> program's memory, which can garble the picture or crash it. Use Linux or Windows for now.

## Run

```sh
playground/22-more-sliders                                       # latest milestone, ready to try
.venv/bin/python -m mathaide                                    # listen and show
.venv/bin/python -m mathaide --debug                            # also type requests in the window
.venv/bin/python -m mathaide "taylor series of sin x, degree 7" # start with a visual
.venv/bin/python -m mathaide --snapshot out.png "plot x^2"      # picture only, no window
```

`--debug` adds a text box, and prints what was heard and how each request was understood. `--no-voice` doesn't listen.
The window opens on the monitor chosen in `settings.toml`, which has a setting for each system. Ctrl+Q (or Command+Q) quits.

## Voice

Say **"Numero"** and then what you want: "Numero, show me a Taylor series". Anything said without it is ignored, so you can explain what's on
screen freely. Every request needs it, "Numero, undo" and "Numero, stop listening" too. You can also say just "Numero", wait for "yes?" in the
top right corner, and ask within 8 seconds. About 0.7 s after you stop talking, it acts, and the corner shows what it heard.

**F2** (Command+L on a Mac), or "Numero, stop listening", mutes it and closes the microphone; the same key opens it again. To use another word, change `codeword` in
`settings.toml`; `""` turns it off, and then it acts on anything that sounds like a request. Typed requests don't need it. Sound never leaves this
computer and isn't saved.

Silero VAD finds the speech and faster-whisper (`small.en`) writes it down. The `[voice]` part of `settings.toml` chooses both:

- **Another Whisper model:** change `model`, or run with `--model base.en`. It's downloaded the first time.
- **Anything else:** write a class with `transcribe(audio) -> str` (16 kHz mono float32) and name it `"my_module:MyModel"` in `settings.toml`
  or with `--transcriber`. Detectors work the same way, with `hear(frame) -> chance` and `reset()`. See `mathaide/voice/transcribe.py` and `detect.py`.

To see which is best for your voice, record the phrases once and compare models on them:

```sh
.venv/bin/python tools/voice_lab.py record recordings
.venv/bin/python tools/voice_lab.py compare recordings small.en base.en my_module:MyModel
```

Misheard maths words ("Taurus" for torus) are put right in `mathaide/voice/spoken.py`, whichever model is used.

## What to ask for

**Graphs** in the menu bar (or Ctrl+G, Command+G on a Mac, or `what can you graph?`) drops down a list of all of it: click an
entry, or say its name. Pointing at one shows a longer example. The list is in `mathaide/menu.py`.

| Ask for | Example | Play with |
|---|---|---|
| Taylor series | `taylor series of ln x at 2, degree 6, show the error` | degree, centre, error shading |
| Tangent / derivative | `tangent line of x^2 at 1` | the point, the secant step h |
| Riemann sum | `riemann sum of x^2 from 0 to 3 with 12 left rectangles` | count, limits, left/middle/right |
| Fourier series | `fourier series of a square wave with 7 terms`, `fourier of x^2 from 0 to 2` | terms, spinning circles |
| Limit | `limit of sin(x)/x as x approaches 0`, `limit of (1+1/x)^x as x goes to infinity` | distance, epsilon (delta follows) |
| Vectors (2D) | `vectors (3,1) and (1,2)`, `dot product of (4,1) and (2,3)` | the tips, scales a and b |
| Vectors in 3D | `a 3d vector`, `cross product`, `vectors (1,2,3) and (2,0,1)`, `dot product of (1,2,3) and (2,0,1)` | drag the background to turn, the tips, scales a and b |
| Matrices up to 3x3, in manim's 3D space | `a 3x3 matrix`, `a 2x3 matrix`, `rotate 90 degrees about the x axis`, `eigenvectors of a 3x3 matrix` | drag the background to turn, scroll to zoom, the columns, the vector |
| Matrices (2x2) | `a 2x2 matrix`, `a singular matrix`, `matrix [[2,1],[1,2]]`, `inverse of [[1,2],[3,4]]`, `rotate 45 degrees`, `eigenvectors of [[2,1],[1,2]]`, `multiply matrices [[1,1],[0,1]] and [[0,-1],[1,0]]` | the columns, the vector, how far it's applied |
| Graph | `plot e^(-x^2)` | |
| Several graphs together | `plot sin x and cos x`, then `add x/2`; `area between x^2 and x + 2` | curves, crossings or the area between two |
| Piecewise function | `x^2 if x < 0, x + 1 otherwise`, `piecewise function` | |
| Parametric curve | `x = cos 3t, y = sin 2t`, `cycloid`, `heart curve` | the moving point, pause, velocity |
| Polar graph | `r = 1 + cos theta`, `cardioid`, `rose with 8 petals`, `spiral` | the angle, pause, velocity |
| Equation in x and y | `x^2 + y^2 = 9`, `elliptic curve`, `y > x^2 and y < 4` | the right-hand side |
| Surface | `z = x^2 - y^2`, `ripples`, `mobius strip`, `klein bottle` | a level curve or tangent plane, its height; `a` and `b` of `z = a x^2 + b y^2`, such as a paraboloid; drag to turn |
| Contour map | `contour map of sin x + cos y`, or `show the contour map` of a surface | the point and its gradient |
| Curve in space | `helix`, `trefoil knot`, `(cos t, sin t, t/4)` | the moving point, velocity, drag to turn |
| Vector field | `vector field (-y, x)`, `gradient field of x^2 + y^2`, `stream lines of (y, -sin x)`, `3d vector field` | arrows, flow or both; the path through a point |
| Slope field | `slope field dy/dx = x - y` | the point the solution goes through |
| Complex numbers, with `i` and `e` | `f(z) = z^2`, `complex number 3 + 2i`, `i`, `e^(i pi)`, `euler's formula`, `5th roots of unity` | how far the function is applied, the point |
| Number line | `x < -1 or x >= 3`, `abs(x) < 3`, `number line with points at 1, 2 and 5` | the points |
| Venn diagram | `venn diagram of cats, dogs and birds`, `a union b`, then `shade only a` | click a part to colour it; up to 5 sets |
| Fractals | `mandelbrot set`, `julia set`, `newton's fractal` | the point c or the roots, steps, scroll to zoom |
| Flat shapes | `a triangle`, `3-4-5 triangle`, `circle with radius 5`, `a 3 by 4 rectangle`, `hexagon`, `trapezoid` | the corners, sizes, turning and moving it |
| Solids | `cube`, `sphere of radius 3`, `cylinder`, `cone`, `square pyramid`, `hexagonal prism`, `torus`, `a 3d shape` | sizes, drag the background to turn |
| Bar, line and pie charts | `bar graph`, `bar graph of apples 5, oranges 3 and bananas 7`, `show it as a pie chart` | the tops of the bars, `make the third bar 12`, `add 4 pears`, `sort them` |
| Standard deviation and variance | `standard deviation between x^n points`, `standard deviation of 2 4 4 5 9`, `variance of x^2 points from 1 to 6` | the points, the power, distances / squares / band, n or n - 1 |
| Mean, median, mode | `mean of 3, 5 and 10`, `median` | the dots; `add an outlier` |
| Histogram, box plot | `histogram with 12 bins`, `box plot of 1 2 3 4 20` | bins, a normal curve on top, outliers |
| Scatter plot and line of best fit | `scatter plot`, `strong negative correlation`, `line of best fit through (1,2), (2,3), (3,5)`, `least squares` | the points, correlation, gaps or squares |
| Distributions | `normal distribution with mean 100 and standard deviation 15`, `the 68 95 99.7 rule`, `probability of at least 7 heads in 10 flips`; also binomial, Poisson, geometric, uniform, exponential, t, chi-squared, F, gamma, beta, log-normal | the settings, the shaded part (`shade above 1.5`, `the middle 90%`), running total |
| Sampling | `central limit theorem`, `law of large numbers`, `roll two dice`, `95% confidence interval` | sample size, how many, `again` |
| Hypothesis test | `hypothesis test with z = 2.1`, `type 2 error` | z, significance level, tails, true effect |
| Permutations and combinations | `5 choose 3`, `arrange 3 of 5 books`, `5!`, `4 digit pin`, `combinations with repeats` | how many, order, repeats; `group them` |
| Letters, tables, derangements, subsets | `arrange the letters in banana`, `5 people round a table`, `nobody gets their own hat`, `power set of 4 things` | how many; click one to pick it out |
| Splitting and sharing | `split 5 people into 2 groups`, `partitions of 8 into odd parts`, `share 7 identical sweets among 3 children`, `change for 50 cents` | the sizes, `at least one each` |
| Patterns | `pascal's triangle`, `expand (a+b)^4`, `catalan numbers`, `ways to climb 6 stairs` | rows, `odd numbers`, `row sums`, `hockey stick`; mountains, brackets, polygons or trees |
| Counting problems | `tree diagram of 3 coin flips`, `paths on a 6 by 4 grid`, `divisible by 2, 3 or 5`, `pigeonhole principle`, `handshakes`, `birthday problem`, `poker hands`, `8 queens`, `tower of hanoi` | the sizes; `again`, `another path`, `add 5`, `pause` |
| Neural networks | `neural network`, `multi-layer perceptron with 3 hidden layers of 5 on moons`, `network with layers 4-6-3`, `backpropagation`, `autoencoder`, `logistic regression` | layers, neurons, points to learn, the input dot; click a neuron to see what it sees |
| Perceptron | `perceptron`, `perceptron learning the or gate`, `xor perceptron` | the points: click to add, drag to move; learning rate |
| RNN and LSTM | `rnn`, `rnn that spells banana`, `lstm`, `vanishing gradients` | the letter, memory units, `as a loop` |
| Hopfield network | `hopfield network`, `hopfield network storing x, o and t` | the pixels, noise, `store the letter r`, `remember this`, `recall t` |
| Gradient descent | `gradient descent`, `gradient descent on x^4 - 3x^2`, `gradient descent in a valley with momentum` | where it starts, learning rate, plain / momentum / Adam |
| Convolution | `convolution`, `blur filter convolution on the letter r`, `max pooling` | the pixels, stride, padding, the filter |
| Clustering | `k-means with 4 clusters` | the centres, `again`, `new points` |
| Activation functions | `sigmoid`, `relu`, `activation functions` | the input, the slope |
| Bayes' theorem | `bayes theorem` | how common it is, true and false positive rates |
| Several shapes | `a circle inside a square`, `a cone and a sphere inside a cylinder`, `a circle and a square`, `two circles`, `add a triangle` | sizes; an inner shape stays inside and follows the outer one |

Matrices and vectors can be changed by naming what's on screen: `double j-hat`, `set the z of v to 3`,
`make Av (1, 2, 3)` (moves v to match), `swap u and v`, `rotate v 90 degrees`, `undo`. The wording lives in `mathaide/edits.py`.

The calculus visuals and the view work the same way: `double the number of rectangles`, `move the point a little to
the right`, `add two more terms`, `make epsilon smaller`, `zoom out`, `rotate the view 45 degrees` (3D), `undo`, `reset`.
Each visual lists what can be changed in its `knobs`; the wording lives in `mathaide/knobs.py`.

Shapes too: `double the height`, `make the area 20`, `set angle A to 90`, `make it 3D`, `turn it into a cone`,
`rotate it 45 degrees`. What each shape is (sizes, formulas, names) lives in `mathaide/shapes.py`; add new ones there.

With several shapes (up to five, all flat or all solid), name the one you mean: `double the cone's height`, `make the left one
bigger`, `remove the square`, `put them side by side`. One inside another starts as the largest that fits. `undo` also steps back to
what was on screen before. How shapes fit together lives in `mathaide/groups.py`.

Statistics too: `double the largest`, `remove grapes`, `add 3 to every value`, `what about 3, 5, 8, 2`, `set r to 0.3`, `bigger samples`.
A chart keeps your numbers when you ask for `the standard deviation of this` or `show it as a pie chart`. The wording and the
distributions live in `mathaide/stats.py`.

**Stars and bars** has a row you can put bars in, above the list of every arrangement, where yours is lit up. Click between two stars to add a bar,
drag a bar to move it, or click it to take it out; click an arrangement in the list to load it. Or say `add a bar`, `put a bar between the second and
third stars`, `add a bar after star 4`, `add a bar between every star`, `move the first bar right`, `remove the last bar`, `4 bars`, `make it 3, 1 and 1`.
There's room for 7 bars and 20 stars. The wording lives in `mathaide/dividers.py`.

Combinatorics draws every possibility, up to 250; past that it shows the first 60 and the total. `show the 7th one` picks one out, as clicking does.
The counting and the wording live in `mathaide/counting.py`, the pictures in `visuals/counting.py`.

**Machine learning** really learns while you watch: nothing is a recording. Blue is positive or "yes", yellow is negative or "no", and a thicker line or a
stronger colour is a bigger number. `pause`, `play` and `train it again` work on all of them that move. For a neural network, also `add a neuron to the second
layer`, `make the first layer 6`, `feed in (0.5, -0.2)`, `what does neuron 2 in layer 1 do`, `show the forward pass`, `back to training`. Only a network with
2 inputs and 1 output has points to learn from; others show the signals passing through random weights. There's room for 5 hidden layers of 8, 10 inputs and 10 outputs,
words of 12 letters, 8 stored pictures and 8 centres. The arithmetic and the wording live in `mathaide/learning.py`, the pictures in `visuals/learning.py`.

Nothing has to be specified: `show me a taylor series` or `how do limits work` picks a good example,
and asking again (or `another one`) moves to the next. Each visual lists its own in `examples`.

**Adding and removing** works the same way for sets, functions, equations, regions, curves, vectors, complex numbers, points on a number
line, shapes, bars and tree stages: `add another set`, `add birds`, `add x^2`, `add 2 more vectors`, `make it 4 sets`, `remove the last one`,
`remove cos x`. There's room for 5 sets, 8 functions, 6 equations, 5 traced curves, 4 vectors and 5 shapes. The wording lives in `mathaide/growing.py`.

Follow-ups change what's on screen: `degree 9`, `centre at 1`, `from -3 to 3`, `now show the tangent line`.

## Marking what's on screen

| To | Say |
|---|---|
| Highlight a part | `highlight the circle's circumference`, `highlight the hypotenuse in green`, `highlight the tallest bar`, `highlight the curve between 1 and 2`, `highlight where it's increasing` |
| Add points | `add points at x = 2 and x = 4`, `add a point at (1, 3)`, `mark the maximum`, `mark the roots`, `add a point where y = 4` |
| Add boundaries | `add boundaries at x = 2 and x = 4`, `draw a horizontal line at y = 2` |
| Focus on a stretch | `focus only between the points x = 2 and x = 4 under the function x^2`, then `show the whole graph` |
| Change them | `move the left boundary to 1`, `make the highlight blue`, `remove the point at x = 2`, `remove the highlights`, `undo` |

Highlights follow the shape as it changes. Points and boundaries can be dragged; they work on flat graphs, not in 3D. "Highlight the volume" of
a circle, or anything else that isn't there, gets a list of what is.

The **marker** and **eraser** are at the top of the window: pick one and draw with the mouse. F3 or Ctrl+D is the marker, F4 or Ctrl+E the eraser,
Esc puts them away, and Ctrl+Z undoes. On a Mac, use Command instead of Ctrl; it keeps the F keys for itself unless you hold fn. You can also say `marker`, `use the blue marker`, `eraser`, `clear the drawings` or `put the marker away`. What
you draw on a flat graph moves and zooms with it; beside the graph, or on a 3D view, it stays where it is on the screen. The eraser only rubs out
the marker. Each tab keeps its own drawings, and they're saved with it.

## Tabs and saving

The **+** above the graph opens a tab (up to 16). Each has its own visual, drawings, highlights and undo. Click a tab to go to it, or its x to close it.

The menu bar has File, Edit, View and Graphs. **Save** keeps every tab, with its drawings, in one `.numero` file; **Open** lists earlier ones.
Files go in `Documents/Numero`, or the folder named by `saves` in `settings.toml`. Quitting with unsaved work puts it in a file called
"Last session", which the next quit with unsaved work replaces.

| To | Keys | Say |
|---|---|---|
| Open, close, reopen a tab | Ctrl+T, Ctrl+W, Ctrl+Shift+T | `new tab`, `close this tab`, `reopen the closed tab` |
| Change tab | Ctrl+Tab | `next tab`, `go to the first tab`, `rename this tab to warm up` |
| Save | Ctrl+S, Ctrl+Shift+S | `save`, `save this as lesson one` |
| Open a save, start afresh | Ctrl+O, Ctrl+N | `open lesson one`, `open last session`, `new file` |

On a Mac, use Command, except for Ctrl+Tab.

Drag red dots and sliders, drag the background to pan, scroll to zoom, hover for values.

The small sliders under the main ones are for numbers that follow from the others: a triangle's angles,
sides, area and perimeter, the entries of a matrix, the parts of a vector, the values in a chart. Drag one
and the rest follow. A value that can't be reached stops at the nearest that can.
Up/Down recalls requests, Esc clears the text box, Ctrl+Q quits.

## Playground

`playground/` holds one runnable file per milestone, each frozen with its own copy of the code.
Make the next one with `.venv/bin/python tools/build_playground.py NN-name`. They use this
project's `.venv`, so they only run from `playground/`. On Windows, run the `.cmd` file of the same name.

## Layout

- `request.py`: plain English -> structured request
- `stage.py`: the one long-lived manim scene. `Stage.submit("...")` is the entry point for any input, from any thread
- `visuals/`: one file per visual; see `visuals/base.py` for how to add one
- `marks.py`: highlights, points, boundaries and focus; `targets.py`: which parts of each visual have names; `ink.py`: the marker, eraser and toolbar
- `graphs.py`: reads requests for the graphs that aren't one function of x, and names the famous ones
- `tabs.py`: tabs and files; `panels.py`: the menu bar, tab strip and boxes; `saving.py`: what goes in a file
- `constants.py`: reads `i`, `e`, `pi` and the like; `linked.py`: the small sliders (give a visual more with `variables()`)
- `learning.py`: networks that learn, in plain numpy, and the requests for them
- `counting.py`, `venn.py`, `growing.py`: combinatorics, Venn diagram shapes, adding and removing
- `pieces.py`: shared building blocks (plane, curves, text, sliders); `style.py`: shared colours and layout
- `analysis.py`: Taylor coefficients, convergence, formula writing

## Set up from scratch

Works on Linux and Windows (64-bit Intel or AMD). It can be set up on macOS (Apple silicon or Intel) but isn't reliable there yet; see the top. Needs Python 3.12. LaTeX isn't needed.

Linux:

```sh
sudo apt install libpango1.0-dev libportaudio2
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps silero-vad==6.3   # its dependencies (PyTorch, CUDA) aren't needed
```

macOS: the same, without the `apt` line. The first time it listens, macOS asks whether the terminal may use the
microphone; if you said no, change it in System Settings > Privacy & Security > Microphone.

Windows (in PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install --no-deps silero-vad==6.3
```

If it never hears you on Windows, allow desktop apps to use the microphone in Settings > Privacy & security > Microphone.
Windows on ARM needs the ordinary 64-bit (x86-64) Python, since one of manim's parts isn't made for ARM.

Then run the tests with `.venv/bin/python -m pytest`. Everywhere in this file, on Windows, write `.venv\Scripts\python` for
`.venv/bin/python`. What differs between systems lives in `mathaide/system.py`.

## Tests on every system

After each push, GitHub runs the tests on Linux, Windows and macOS (`.github/workflows/tests.yml`), opens a real window
(`tools/try_window.py`) and tries a playground build. Sound and real screens it cannot check.

## License

[MIT](LICENSE)
