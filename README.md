# Chemical Lab Simulator — Redox Edition

An interactive educational simulator containing 50 balanced oxidation-reduction equations.

## Features
- Search reactions by number, name, or equation.
- First-order illustrative kinetics with exponential concentration curves.
- Exact exponential solver for the standard first-order case, with a numerical fallback for altered limiting-reactant settings.
- Interactive concentration controls and live charts.
- Arabic RTL web interface.

## Run locally
```bash
pip install -r requirements.txt
python app.py
```

Optional desktop interface:
```bash
pip install matplotlib
python app.py --desktop
```

## Deploy
The repository includes `render.yaml` for Render deployment. Connect the GitHub repository to Render and deploy the service.

## Scientific note
All 50 equations are intended as balanced educational redox examples. The kinetic parameters are illustrative, not experimentally measured. The simulator uses a simplified pseudo-first-order model; gaseous and solid species are represented using effective concentrations rather than a full multiphase kinetic model.
