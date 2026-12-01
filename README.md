# Chemical Lab Simulator

An interactive educational chemical kinetics simulator with 20 reactions, written
in the baccalaureate form (ionic equations, spectator ions removed, H3O+ for acids).

## Run locally

```bash
pip install -r requirements.txt
python app.py              # website on http://127.0.0.1:8000
```

Optional desktop interface (needs Matplotlib): `python app.py --desktop`

## How it works

* `app.py` holds the reaction library and the reference engine (numpy):
  extent of reaction x, Arrhenius law, explicit Euler (4000 steps), automatic time window.
* `page_template.html` is the website. The same engine is implemented in JavaScript and
  **runs in the browser**: instant response, smooth on phones, no server round trip.
  The reaction data are injected from `app.py`, so both engines use the same constants.
* Features: reaction chooser, sliders, frozen time axis, reference curve (default
  conditions), vertical cursor with species bars, revision panel (progress table).

## Deploy on Render

* `render.yaml` (web service, `python app.py`): works as before. On the free plan the
  service sleeps after inactivity, so the first visit can take ~50 s.
* `render.static.yaml` (recommended): Static Site, free, never sleeps. Build command
  `pip install -r requirements.txt && python app.py --export`, publish directory `public`.

The reaction-rate calibration is illustrative and is not a set of measured
experimental kinetic constants.
