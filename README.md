# Chemical Lab Simulator

An interactive educational chemical kinetics simulator with 20 reactions.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

The web interface is served by the Python application. The optional desktop
interface requires Matplotlib and can be launched locally with:

```bash
pip install matplotlib
python app.py --desktop
```

## Deploy on Render

This repository includes `render.yaml`. Connect the GitHub repository to Render
and create the web service using the settings in that file.

The reaction-rate calibration is illustrative and is not a set of measured
experimental kinetic constants.
