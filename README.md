# Numero

Ask for a piece of maths, get an animated visual you can play with straight away.
Everything is drawn live by [manim](https://github.com/3b1b/manim) (3b1b's `manimgl`).
Ask out loud, or type in the debug text box.

## Run

```sh
playground/11-voice                                             # latest milestone, ready to try
.venv/bin/python -m mathaide                                    # listen and show
.venv/bin/python -m mathaide --debug                            # also type requests in the window
.venv/bin/python -m mathaide "taylor series of sin x, degree 7" # start with a visual
.venv/bin/python -m mathaide --snapshot out.png "plot x^2"      # picture only, no window
```

`--debug` adds a text box, and prints what was heard and how each request was understood. `--no-voice` doesn't listen.
The window opens on the monitor named in `settings.toml`.

## Voice

Speak, then pause: about 0.7 s after you stop, it acts. The top right corner shows what it heard. Sentences that explain rather than ask
("the derivative is the slope of this line") are ignored. **F2**, or saying "stop listening", mutes it and closes the microphone; F2 opens it
again. If it reacts too often while you teach, set `wake_word` in `settings.toml`. Sound never leaves this computer and isn't saved.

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
| Flat shapes | `a triangle`, `3-4-5 triangle`, `circle with radius 5`, `a 3 by 4 rectangle`, `hexagon`, `trapezoid` | the corners, sizes, turning and moving it |
| Solids | `cube`, `sphere of radius 3`, `cylinder`, `cone`, `square pyramid`, `hexagonal prism`, `torus`, `a 3d shape` | sizes, drag the background to turn |
| Several shapes | `a circle inside a square`, `a cone and a sphere inside a cylinder`, `a circle and a square`, `two circles`, `add a triangle` | sizes; an inner shape stays inside and follows the outer one |

Matrices and vectors can be changed by naming what's on screen: `double j-hat`, `set the z of v to 3`,
`make Av (1, 2, 3)` (moves v to match), `swap u and v`, `rotate v 90 degrees`, `undo`. The wording lives in `mathaide/edits.py`.

The calculus visuals and the view work the same way: `double the number of rectangles`, `move the point a little to
the right`, `add two more terms`, `make epsilon smaller`, `zoom out`, `rotate the view 45 degrees` (3D), `undo`, `reset`.
Each visual lists what can be changed in its `knobs`; the wording lives in `mathaide/knobs.py`.

Shapes too: `double the height`, `make the area 20`, `set angle A to 90`, `make it 3D`, `turn it into a cone`,
`rotate it 45 degrees`. What each shape is (sizes, formulas, names) lives in `mathaide/shapes.py`; add new ones there.

With several shapes (up to three, all flat or all solid), name the one you mean: `double the cone's height`, `make the left one
bigger`, `remove the square`, `put them side by side`. One inside another starts as the largest that fits. `undo` also steps back to
what was on screen before. How shapes fit together lives in `mathaide/groups.py`.

Nothing has to be specified: `show me a taylor series` or `how do limits work` picks a good example,
and asking again (or `another one`) moves to the next. Each visual lists its own in `examples`.

Follow-ups change what's on screen: `degree 9`, `centre at 1`, `from -3 to 3`, `now show the tangent line`.

Drag red dots and sliders, drag the background to pan, scroll to zoom, hover for values.
Up/Down recalls requests, Esc clears the text box, Ctrl+Q quits.

## Playground

`playground/` holds one runnable file per milestone, each frozen with its own copy of the code.
Make the next one with `.venv/bin/python tools/build_playground.py NN-name`. They share this
project's `.venv` and its location, so rebuild them if the project folder moves.

## Layout

- `request.py`: plain English -> structured request
- `stage.py`: the one long-lived manim scene. `Stage.submit("...")` is the entry point for any input, from any thread
- `visuals/`: one file per visual; see `visuals/base.py` for how to add one
- `pieces.py`: shared building blocks (plane, curves, text, sliders); `style.py`: shared colours and layout
- `analysis.py`: Taylor coefficients, convergence, formula writing

## Set up from scratch

Needs Python 3.12 and Pango's headers and PortAudio (`sudo apt install libpango1.0-dev libportaudio2`). LaTeX isn't needed.

```sh
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps silero-vad==6.3   # its dependencies (PyTorch, CUDA) aren't needed
.venv/bin/python -m pytest
```

## License

[MIT](LICENSE)
