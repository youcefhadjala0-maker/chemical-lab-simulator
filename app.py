"""
Chemical kinetics simulator - 20 reactions (numpy engine + matplotlib interface)

Run in Visual Studio Code / terminal:
    pip install numpy                      (matplotlib only for --desktop)
    python app.py                  -> WEBSITE at http://127.0.0.1:8000 (calculations run in the browser)
    python app.py --export         -> writes public/index.html (Render Static Site)
    python app.py --desktop        -> matplotlib window (menu); add a number to open it directly

Equations are written in the baccalaureate form: ionic, spectator ions removed,
H3O+ for acids, solvent water not tracked as a species.

Same method for every reaction (as in the first Fe + HCl model):
  * the extent of reaction x (mol) is the only state variable;
  * n_i = n_i0 + nu_i x,   x_max = min over reactants of n_i0 / |nu_i|;
  * volumetric rate  v = (1/V) dx/dt = k(T) * prod(C_j ** p_j)
    (solids with order "s" use the shrinking-surface law n ** (2/3));
  * Arrhenius, 25 C reference: k(T) = k_ref k_mult exp(-Ea 1000/R (1/T - 1/298.15));
  * k_ref is calibrated per reaction so that, at the default conditions, the
    rate at 50 % conversion equals x_max / tau50  (ILLUSTRATIVE, not measured);
  * explicit Euler, 4000 steps, x clamped at x_max.
"""
import sys
import os
import numpy as np

# ----------------------------------------------------------------------------
# Reaction library. species: (id, label, nu, kind, default, M)
#   kind: c = dissolved reactant (default in mol/L), m = solid reactant (default
#   in g, M = molar mass g/mol), p = dissolved product, g = gas, s = solid product.
#   order: {species id: p} ; "s" = shrinking surface (n ** 2/3).
# ----------------------------------------------------------------------------
REACTIONS = {
    1: dict(eq="Fe + 2H₃O⁺ → Fe²⁺ + H₂ + 2H₂O", V0=.1, Ea=55, tau=600,
            sp=[("Fe", "Fe", -1, "m", 1.0, 55.845), ("H3O", "H₃O⁺", -2, "c", 2.0),
                ("Fe2", "Fe²⁺", 1, "p"), ("H2", "H₂", 1, "g")],
            order={"Fe": "s", "H3O": 1}),
    2: dict(eq="S₂O₈²⁻ + 2I⁻ → 2SO₄²⁻ + I₂", V0=.1, Ea=55, tau=600,
            sp=[("I", "I⁻", -2, "c", .2), ("S2O8", "S₂O₈²⁻", -1, "c", .05),
                ("I2", "I₂", 1, "p"), ("SO4", "SO₄²⁻", 2, "p")],
            order={"I": 1, "S2O8": 1}),
    3: dict(eq="2H₂O₂ → 2H₂O + O₂ (catalyst)", V0=.1, Ea=55, tau=300,
            sp=[("H2O2", "H₂O₂", -2, "c", .5), ("H2O", "H₂O", 2, "p"), ("O2", "O₂", 1, "g")],
            order={"H2O2": 1}),
    4: dict(eq="Zn + Cu²⁺ → Zn²⁺ + Cu", V0=.1, Ea=40, tau=300,
            sp=[("Zn", "Zn", -1, "m", 2.0, 65.38), ("Cu2", "Cu²⁺", -1, "c", .1),
                ("Zn2", "Zn²⁺", 1, "p"), ("Cu", "Cu", 1, "s")],
            order={"Cu2": 1}),
    5: dict(eq="MnO₄⁻ + 5Fe²⁺ + 8H₃O⁺ → Mn²⁺ + 5Fe³⁺ + 12H₂O", V0=.1, Ea=50, tau=60,
            sp=[("MnO4", "MnO₄⁻", -1, "c", .002), ("Fe2", "Fe²⁺", -5, "c", .05),
                ("H3O", "H₃O⁺", -8, "c", 1.0), ("Mn2", "Mn²⁺", 1, "p"), ("Fe3", "Fe³⁺", 5, "p")],
            order={"MnO4": 1}),
    6: dict(eq="2MnO₄⁻ + 5H₂C₂O₄ + 6H₃O⁺ → 2Mn²⁺ + 10CO₂ + 14H₂O", V0=.05, Ea=55, tau=150,
            sp=[("MnO4", "MnO₄⁻", -2, "c", .0005), ("Ox", "H₂C₂O₄", -5, "c", .01),
                ("H3O", "H₃O⁺", -6, "c", 1.0), ("Mn2", "Mn²⁺", 2, "p"), ("CO2", "CO₂", 10, "g")],
            order={"MnO4": 1}),
    7: dict(eq="Zn + 2H₃O⁺ → Zn²⁺ + H₂ + 2H₂O", V0=.1, Ea=50, tau=400,
            sp=[("Zn", "Zn", -1, "m", 1.0, 65.38), ("H3O", "H₃O⁺", -2, "c", 2.0),
                ("Zn2", "Zn²⁺", 1, "p"), ("H2", "H₂", 1, "g")],
            order={"Zn": "s", "H3O": 1}),
    8: dict(eq="Mg + 2H₃O⁺ → Mg²⁺ + H₂ + 2H₂O", V0=.1, Ea=45, tau=120,
            sp=[("Mg", "Mg", -1, "m", .3, 24.305), ("H3O", "H₃O⁺", -2, "c", 1.0),
                ("Mg2", "Mg²⁺", 1, "p"), ("H2", "H₂", 1, "g")],
            order={"Mg": "s", "H3O": 1}),
    9: dict(eq="2Al + 6H₃O⁺ → 2Al³⁺ + 3H₂ + 6H₂O", V0=.1, Ea=60, tau=500,
            sp=[("Al", "Al", -2, "m", .5, 26.982), ("H3O", "H₃O⁺", -6, "c", 2.0),
                ("Al3", "Al³⁺", 2, "p"), ("H2", "H₂", 3, "g")],
            order={"Al": "s", "H3O": 1}),
    10: dict(eq="CaCO₃ + 2H₃O⁺ → Ca²⁺ + CO₂ + 3H₂O", V0=.1, Ea=45, tau=300,
             sp=[("CaCO3", "CaCO₃", -1, "m", 1.0, 100.09), ("H3O", "H₃O⁺", -2, "c", 1.0),
                 ("Ca2", "Ca²⁺", 1, "p"), ("CO2", "CO₂", 1, "g")],
             order={"CaCO3": "s", "H3O": 1}),
    11: dict(eq="(CH₃)₃C–Cl + 2H₂O → (CH₃)₃C–OH + H₃O⁺ + Cl⁻", V0=.1, Ea=85, tau=400,
             sp=[("RCl", "C₄H₉Cl", -1, "c", .05), ("ROH", "C₄H₉OH", 1, "p"),
                 ("H3O", "H₃O⁺", 1, "p"), ("Cl", "Cl⁻", 1, "p")],
             order={"RCl": 1}),
    12: dict(eq="CH₃COOC₂H₅ + HO⁻ → CH₃COO⁻ + C₂H₅OH", V0=.1, Ea=45, tau=300,
             sp=[("Est", "ester", -1, "c", .02), ("OH", "HO⁻", -1, "c", .02),
                 ("Ac", "CH₃COO⁻", 1, "p"), ("EtOH", "C₂H₅OH", 1, "p")],
             order={"Est": 1, "OH": 1}),
    13: dict(eq="2I⁻ + H₂O₂ + 2H₃O⁺ → I₂ + 4H₂O", V0=.1, Ea=50, tau=200,
             sp=[("I", "I⁻", -2, "c", .1), ("H2O2", "H₂O₂", -1, "c", .02),
                 ("H3O", "H₃O⁺", -2, "c", .5), ("I2", "I₂", 1, "p")],
             order={"I": 1, "H2O2": 1}),
    14: dict(eq="2Fe³⁺ + 2I⁻ → 2Fe²⁺ + I₂", V0=.1, Ea=50, tau=300,
             sp=[("Fe3", "Fe³⁺", -2, "c", .02), ("I", "I⁻", -2, "c", .02),
                 ("Fe2", "Fe²⁺", 2, "p"), ("I2", "I₂", 1, "p")],
             order={"Fe3": 1, "I": 1}),
    15: dict(eq="S₂O₃²⁻ + 2H₃O⁺ → S + SO₂ + 3H₂O", V0=.05, Ea=55, tau=100,
             sp=[("S2O3", "S₂O₃²⁻", -1, "c", .02), ("H3O", "H₃O⁺", -2, "c", .5),
                 ("S", "S", 1, "s"), ("SO2", "SO₂", 1, "p")],
             order={"S2O3": 1}),
    16: dict(eq="CV⁺ + HO⁻ → CVOH (crystal violet)", V0=.05, Ea=50, tau=60,
             sp=[("CV", "CV⁺", -1, "c", 1e-5), ("OH", "HO⁻", -1, "c", .1),
                 ("CVOH", "CVOH", 1, "p")],
             order={"CV": 1}),
    17: dict(eq="C₁₂H₂₂O₁₁ + H₂O → C₆H₁₂O₆ + C₆H₁₂O₆ (H₃O⁺ catalyst)", V0=.1, Ea=108, tau=1200,
             sp=[("Suc", "sucrose", -1, "c", .3), ("Glu", "glucose", 1, "p"),
                 ("Fru", "fructose", 1, "p")],
             order={"Suc": 1}),
    18: dict(eq="CH₃COOC₂H₅ + H₂O → CH₃COOH + C₂H₅OH (H₃O⁺ catalyst)", V0=.1, Ea=60, tau=1800,
             sp=[("Est", "ester", -1, "c", .1), ("Ac", "CH₃COOH", 1, "p"),
                 ("EtOH", "C₂H₅OH", 1, "p")],
             order={"Est": 1}),
    19: dict(eq="Mg + 2CH₃COOH → Mg²⁺ + 2CH₃COO⁻ + H₂", V0=.1, Ea=50, tau=600,
             sp=[("Mg", "Mg", -1, "m", .1, 24.305), ("HA", "CH₃COOH", -2, "c", 1.0),
                 ("Mg2", "Mg²⁺", 1, "p"), ("A", "CH₃COO⁻", 2, "p"), ("H2", "H₂", 1, "g")],
             order={"Mg": "s", "HA": 1}),
    20: dict(eq="S₂O₈²⁻ + 2Fe²⁺ → 2SO₄²⁻ + 2Fe³⁺", V0=.1, Ea=55, tau=400,
             sp=[("S2O8", "S₂O₈²⁻", -1, "c", .01), ("Fe2", "Fe²⁺", -2, "c", .05),
                 ("SO4", "SO₄²⁻", 2, "p"), ("Fe3", "Fe³⁺", 2, "p")],
             order={"S2O8": 1, "Fe2": 1}),
}

R = 8.314
T_REF = 298.15
N_STEPS = 4000
N_COARSE = 400      # coarse steps used only to find the time window


def _default(s):
    return s[4] if len(s) > 4 else 0.0


def _n0(s, v, V):
    """Initial amount (mol) of species s from its input value v."""
    if s[3] == "c":
        return v * V
    if s[3] == "m":
        return v / s[5]
    return np.zeros_like(V)


def _xmax(r, n0):
    return np.minimum.reduce([n0[j] / -s[2] for j, s in enumerate(r["sp"]) if s[2] < 0])


def _rate(r, n, V, k):
    """dx/dt (mol/s) for amounts n (list of arrays), volume V, rate constant k."""
    out = k * V
    for sid, p in r["order"].items():
        j = next(i for i, s in enumerate(r["sp"]) if s[0] == sid)
        m = np.maximum(n[j], 0.0)
        out = out * (m ** (2.0 / 3.0) if p == "s" else (m / V) ** p)
    return out


def _calibrate():
    """k_ref per reaction (ILLUSTRATIVE): rate at 50 % conversion = x_max / tau50."""
    for r in REACTIONS.values():
        V = np.array([r["V0"]])
        n0 = [_n0(s, np.array([_default(s)]), V) for s in r["sp"]]
        xm = _xmax(r, n0)
        half = [np.maximum(n0[j] + s[2] * xm / 2.0, 0.0) for j, s in enumerate(r["sp"])]
        r["kref"] = float(((xm / r["tau"]) / _rate(r, half, V, 1.0))[0])  # ILLUSTRATIVE
        o = list(r["order"].values())
        r["type"] = ("shrinking surface" if "s" in o else
                     "order 1 (exponential)" if sum(o) == 1 else "order 2")


_calibrate()


def _integrate(r, n0, V, k, xm, t_max, steps=None):
    """Explicit Euler (N_STEPS steps unless `steps` is given), x clamped at x_max.
    Returns an array of shape (steps + 1, samples)."""
    steps = N_STEPS if steps is None else steps
    dt = t_max / steps
    hist = np.empty((steps + 1, V.size))
    xi = np.zeros(V.size)
    hist[0] = xi
    for i in range(1, steps + 1):
        n = [n0[j] + s[2] * xi for j, s in enumerate(r["sp"])]
        xi = np.minimum(xi + _rate(r, n, V, k) * dt, xm)
        hist[i] = xi
    return hist


def _auto_window(r, n0, V, k, xm, target=0.97):
    """Time window (s) that shows the whole reaction: 1.3 x the time needed to
    reach `target` conversion (slowest sample). The inputs (amounts, V, T, Ea,
    k_mult) already fix the speed, so the learner never sets a duration."""
    kk = float(np.min(k))
    w = 4.0 * r["tau"] * r["kref"] / kk if kk > 0 else 4.0 * r["tau"]
    for _ in range(14):
        hit = _integrate(r, n0, V, k, xm, w, N_COARSE) / xm >= target
        if not hit.any(axis=0).all():          # not finished: widen
            if w > 1e9:
                break
            w *= 4.0
            continue
        w_new = 1.3 * float((hit.argmax(axis=0) * w / N_COARSE).max())
        if w_new >= 0.8 * w or w_new <= 0:      # window already tight
            break
        w = w_new
    return float(w)


def simulate(reaction, amounts=None, V_L=None, T_C=25.0, Ea_kJ=None, k_mult=1.0,
             t_max_s=None, n_points=201, p_kPa=101.3, v_head_L=0.5):
    """
    Simulate one reaction of the library with the extent-of-reaction method.

    Inputs (scalars or numpy arrays of the same length -> Monte Carlo ready)
    -----------------------------------------------------------------------
    reaction  : reaction number 1..20 (see REACTIONS)
    amounts   : dict {species id: value} for the reactants: mol/L for dissolved
                reactants (kind "c"), grams for solid reactants (kind "m").
                Missing reactants take their default value.
    V_L       : solution volume (L), default = reaction default
    T_C       : temperature (deg C)
    Ea_kJ     : activation energy (kJ/mol), default = reaction default
    k_mult    : dimensionless multiplier on the rate constant
    t_max_s   : simulated duration (s). Default None = AUTOMATIC window (the whole
                reaction is shown; no duration input is needed)
    n_points  : number of output points (including t = 0 and t = t_max_s)
    p_kPa, v_head_L : atmospheric pressure (kPa) and gas headspace (L) used for
                the gas volume and the closed-vessel pressure (gas reactions)

    Returns a dict of numpy arrays (first axis = samples when inputs are
    arrays, last axis = time; for all-scalar inputs the sample axis is dropped):
        "axis"        time grid (s);  "window_s": its end (s)
        "xi_mol"      extent of reaction (mol);   "alpha": xi / xi_max
        "n_mol"       dict species id -> amount (mol)
        "C_M"         dict (dissolved species only) -> concentration (mol/L)
        "extra"       dict: "v [mol/L/s]", "ln n(limiting)", and for gas reactions
                      "V(gas) [mL]" and "P closed vessel [kPa]"
        "scalars"     dict: "x_max [mol]", "k(T)", "t_half [s]" (time at
                      x = x_max/2, NaN if not reached)
        "limiting"    id of the limiting reactant (str, or list for arrays)
        "xi_max_mol"  limiting amount (mol)

    Assumptions: constant T and volume; ideal gas, no gas solubility; reactants
    given without a rate order (excess acid, solvent, excess solid) do not
    influence the rate; k_ref is ILLUSTRATIVE, not a measured value.
    """
    if reaction not in REACTIONS:
        raise ValueError("reaction must be an integer between 1 and 20.")
    r = REACTIONS[reaction]
    amounts = dict(amounts or {})
    inputs = [s for s in r["sp"] if s[3] in ("c", "m")]
    bad = set(amounts) - {s[0] for s in inputs}
    if bad:
        raise ValueError(f"Unknown reactant id(s): {sorted(bad)}")
    V_L = r["V0"] if V_L is None else V_L
    Ea_kJ = r["Ea"] if Ea_kJ is None else Ea_kJ

    raw = [amounts.get(s[0], _default(s)) for s in inputs] + [V_L, T_C, Ea_kJ, k_mult]
    is_scalar = all(np.ndim(x) == 0 for x in raw)
    arr = np.broadcast_arrays(*[np.atleast_1d(np.asarray(x, dtype=float)) for x in raw])
    vals, (V, Tc, Ea, km) = arr[:len(inputs)], arr[len(inputs):]

    for s, v in zip(inputs, vals):
        if np.any(v <= 0):
            raise ValueError(f"Amount of {s[1]} must be positive.")
    if np.any(V <= 0):
        raise ValueError("Solution volume must be positive.")
    if np.any(km < 0):
        raise ValueError("k_mult must not be negative.")
    if np.any(Tc + 273.15 <= 0):
        raise ValueError("Temperature must be above absolute zero.")
    if (t_max_s is not None and t_max_s <= 0) or int(n_points) < 2 or p_kPa <= 0 or v_head_L <= 0:
        raise ValueError("t_max_s, p_kPa, v_head_L must be positive and n_points >= 2.")
    n_points = int(n_points)

    given = dict(zip((s[0] for s in inputs), vals))
    n0 = [_n0(s, given[s[0]], V) if s[0] in given else np.zeros_like(V) for s in r["sp"]]
    xm = _xmax(r, n0)
    T_K = Tc + 273.15
    k = r["kref"] * km * np.exp(-Ea * 1000.0 / R * (1.0 / T_K - 1.0 / T_REF))

    if t_max_s is None:
        t_max_s = _auto_window(r, n0, V, k, xm)
    hist = _integrate(r, n0, V, k, xm, t_max_s)
    idx = np.round(np.linspace(0, N_STEPS, n_points)).astype(int)
    x = hist[idx].T                                   # (samples, n_points)
    t = np.linspace(0.0, t_max_s, n_points)

    col = lambda a: a[:, None]
    nmol = {s[0]: np.maximum(col(n0[j]) + s[2] * x, 0.0) for j, s in enumerate(r["sp"])}
    C = {s[0]: nmol[s[0]] / col(V) for s in r["sp"] if s[3] in ("c", "p")}
    v = np.gradient(x, t, axis=1) / col(V)

    lim = np.argmin(np.stack([n0[j] / -s[2] if s[2] < 0 else np.full(V.size, np.inf)
                              for j, s in enumerate(r["sp"])]), axis=0)
    lim_ids = [r["sp"][j][0] for j in lim]
    n_lim = np.stack([nmol[r["sp"][j][0]][q] for q, j in enumerate(lim)])
    n_lim0 = np.array([n0[j][q] for q, j in enumerate(lim)])
    extra = {"v [mol/L/s]": v,
             "ln n(limiting)": np.log(np.maximum(n_lim, 1e-9 * col(n_lim0)))}
    gas = [s[0] for s in r["sp"] if s[3] == "g"]
    if gas:
        ng = sum(nmol[g] for g in gas)
        extra["V(gas) [mL]"] = ng * R * col(T_K) / p_kPa * 1000.0
        extra["P closed vessel [kPa]"] = p_kPa + ng * R * col(T_K) / v_head_L

    th = np.full(V.size, np.nan)
    for q in range(V.size):
        hit = np.nonzero(x[q] >= xm[q] / 2.0)[0]
        if hit.size and hit[0] > 0:
            p = hit[0]
            th[q] = t[p - 1] + (xm[q] / 2 - x[q, p - 1]) / (x[q, p] - x[q, p - 1]) * (t[p] - t[p - 1])
    out = {"axis": t, "window_s": float(t_max_s), "xi_mol": x,
           "alpha": x / col(xm), "n_mol": nmol, "C_M": C, "extra": extra,
           "scalars": {"x_max [mol]": xm, "k(T)": k, "t_half [s]": th},
           "limiting": lim_ids, "xi_max_mol": xm}
    if is_scalar:
        for key in ("xi_mol", "alpha", "xi_max_mol"):
            out[key] = out[key][0]
        for key in ("n_mol", "C_M", "extra", "scalars"):
            out[key] = {name: a[0] for name, a in out[key].items()}
        out["limiting"] = lim_ids[0]
    return out


# ----------------------------------------------------------------------------
# Desktop interface (matplotlib): sliders for the inputs; the instant is read
# with the MOUSE (hover over the curve): vertical cursor + bars of all species.
# There is no time slider: the time window is automatic (see simulate()).
# ----------------------------------------------------------------------------
def launch_interface(reaction=1, show=True):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, RadioButtons

    r = REACTIONS[reaction]
    labels = {s[0]: s[1] for s in r["sp"]}
    colors = plt.cm.tab10.colors
    fig = plt.figure(figsize=(13.4, 8.8))
    fig.suptitle(f"{reaction}. {r['eq']}      [{r['type']}]", fontsize=12)
    ax = fig.add_axes([0.31, 0.53, 0.38, 0.36])
    axb = fig.add_axes([0.77, 0.53, 0.21, 0.36])
    axr = fig.add_axes([0.02, 0.45, 0.23, 0.45])
    axr.set_title("Quantity to plot", fontsize=10)

    ctrl = []   # (key, label, lo, hi, start, step)
    for s in r["sp"]:
        if s[3] in ("c", "m"):
            d = s[4]
            lab = f"c({s[1]}) [mol/L]" if s[3] == "c" else f"m({s[1]}) [g]"
            ctrl.append((s[0], lab, d / 5, d * 5, d, d / 50))
    ctrl += [("V", "V [L]", r["V0"] / 5, r["V0"] * 5, r["V0"], r["V0"] / 50),
             ("T", "T [deg C]", 0, 80, 25, 1),
             ("Ea", "Ea [kJ/mol]", 0, 120, r["Ea"], 1),
             ("km", "k_mult", .2, 5, 1.0, .1)]
    step = min(0.05, 0.40 / (len(ctrl) + 1))
    sliders = {}
    for k, (key, lab, lo, hi, v0, st) in enumerate(ctrl):
        sax = fig.add_axes([0.31, 0.43 - k * step, 0.40, 0.024])
        sliders[key] = Slider(sax, lab, lo, hi, valinit=v0, valstep=st, valfmt="%.3g")

    def run():
        amounts = {k: sliders[k].val for k in sliders if k in labels}
        return simulate(reaction, amounts, sliders["V"].val, sliders["T"].val,
                        sliders["Ea"].val, sliders["km"].val)

    state = {"i": 0, "res": run()}
    r0 = state["res"]
    opts = {}
    for sid in labels:
        opts[f"n({labels[sid]}) [mol]"] = (lambda res, sid=sid: res["n_mol"][sid])
    for sid in r0["C_M"]:
        opts[f"[{labels[sid]}] [mol/L]"] = (lambda res, sid=sid: res["C_M"][sid])
    opts["extent x [mol]"] = lambda res: res["xi_mol"]
    opts["conversion alpha"] = lambda res: res["alpha"]
    for name in r0["extra"]:
        opts[name] = (lambda res, name=name: res["extra"][name])
    radio = RadioButtons(axr, list(opts), active=0)
    for tx in radio.labels:
        tx.set_fontsize(8)
    info = fig.text(0.02, 0.005, "", fontsize=9)
    fig.text(0.31, 0.47, "Move the mouse over the curve to read the species at that moment.",
             fontsize=9, color="gray")

    def redraw(_=None):
        res, i = state["res"], state["i"]
        t = res["axis"]
        label = radio.value_selected
        y = np.asarray(opts[label](res), dtype=float)
        ax.cla()
        ax.plot(t, y, lw=2.2, color="#c2410c")
        ax.axvline(t[i], color="k", lw=1.2, ls="--")
        ax.plot([t[i]], [y[i]], "o", color="k")
        lo, hi = float(y.min()), float(y.max())
        if not (label.startswith("ln") or label.startswith("P ")):
            lo = min(lo, 0.0)
        span = hi - lo if hi > lo else 1.0
        ax.set_ylim(lo - 0.03 * span, hi + 0.08 * span)
        ax.set_xlim(0, t[-1])
        ax.set_xlabel("t (s)")
        ax.set_ylabel(label, fontsize=9)
        ax.grid(alpha=0.3)
        ax.set_title(f"{label} = {y[i]:.4g}   at t = {t[i]:.4g} s", fontsize=9)

        ids = list(labels)
        now = [res["n_mol"][s][i] for s in ids]
        ini = [res["n_mol"][s][0] for s in ids]
        top = max(float(res["n_mol"][s].max()) for s in ids) * 1.2 or 1.0
        axb.cla()
        axb.bar(range(len(ids)), ini, fill=False, edgecolor="k", linestyle="--", lw=1)
        bars = axb.bar(range(len(ids)), now, color=colors[:len(ids)], alpha=0.85)
        axb.set_xticks(range(len(ids)))
        axb.set_xticklabels([labels[s] for s in ids], fontsize=8, rotation=30)
        axb.set_ylim(0, top)
        for b, v in zip(bars, now):
            axb.text(b.get_x() + b.get_width() / 2, v + top * 0.01, f"{v:.3g}",
                     ha="center", va="bottom", fontsize=8)
        axb.set_ylabel("n (mol)")
        axb.set_title(f"Species at t = {t[i]:.4g} s", fontsize=9)
        sc = res["scalars"]
        info.set_text(f"limiting: {labels[res['limiting']]}   x_max = {sc['x_max [mol]']:.4g} mol"
                      f"   t_half = {sc['t_half [s]']:.4g} s   k(T) = {sc['k(T)']:.4g}"
                      f"   window = {res['window_s']:.4g} s   alpha(t) = {res['alpha'][i]:.3f}")
        fig.canvas.draw_idle()

    def recompute(_=None):
        state["res"] = run()
        redraw()

    def on_mouse(ev):
        if ev.inaxes is ax and ev.xdata is not None:
            t = state["res"]["axis"]
            i = int(np.clip(round(ev.xdata / t[-1] * (len(t) - 1)), 0, len(t) - 1))
            if i != state["i"]:
                state["i"] = i
                redraw()

    for s in sliders.values():
        s.on_changed(recompute)
    radio.on_clicked(redraw)
    fig.canvas.mpl_connect("motion_notify_event", on_mouse)
    fig.canvas.mpl_connect("button_press_event", on_mouse)
    redraw()
    fig._widgets = (radio, sliders)   # keep references alive
    if show:
        plt.show()
    return fig


def _choose_backend():
    """Desktop sliders need an interactive (GUI) matplotlib backend."""
    import matplotlib
    for name in ("QtAgg", "TkAgg", "Qt5Agg", "WXAgg"):
        try:
            matplotlib.use(name, force=True)
            import matplotlib.pyplot as plt
            plt.figure()
            plt.close("all")
            return name
        except Exception:
            continue
    print("No GUI backend found. Install one:  pip install PyQt5   "
          "(Linux: sudo apt install python3-tk)")
    return None


# ----------------------------------------------------------------------------
# Website: a tiny local web server (standard library only). The page is served
# from this file and every calculation is done by simulate() (numpy) through a
# JSON API:  GET /api/reactions   and   GET /api/simulate?reaction=N&...
# ----------------------------------------------------------------------------
def _clean(o):
    """Make numpy results JSON-safe (NaN / inf -> null)."""
    if isinstance(o, np.ndarray):
        o = o.tolist()
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def _api_reactions():
    out = []
    for rid, r in REACTIONS.items():
        inputs = []
        for s in r["sp"]:
            if s[3] in ("c", "m"):
                d = s[4]
                lab = f"c({s[1]}) [mol/L]" if s[3] == "c" else f"m({s[1]}) [g]"
                inputs.append(dict(key=s[0], label=lab, min=d / 5, max=d * 5, step=d / 50, val=d))
        inputs += [dict(key="V", label="V [L]", min=r["V0"] / 5, max=r["V0"] * 5,
                        step=r["V0"] / 50, val=r["V0"]),
                   dict(key="T", label="T [°C]", min=0, max=80, step=1, val=25),
                   dict(key="Ea", label="Ea [kJ/mol]", min=0, max=120, step=1, val=r["Ea"]),
                   dict(key="km", label="k_mult", min=0.2, max=5, step=0.1, val=1.0)]
        out.append(dict(id=rid, eq=r["eq"], type=r["type"], inputs=inputs))
    return out


def _api_simulate(q):
    rid = int(q["reaction"][0])
    if rid not in REACTIONS:
        raise ValueError("unknown reaction")
    r = REACTIONS[rid]
    labels = {s[0]: s[1] for s in r["sp"]}
    amounts = {s[0]: float(q[s[0]][0]) for s in r["sp"] if s[3] in ("c", "m") and s[0] in q}
    res = simulate(rid, amounts, V_L=float(q["V"][0]), T_C=float(q["T"][0]),
                   Ea_kJ=float(q["Ea"][0]), k_mult=float(q["km"][0]))
    series = [[f"n({labels[sid]}) [mol]", a] for sid, a in res["n_mol"].items()]
    series += [[f"[{labels[sid]}] [mol/L]", a] for sid, a in res["C_M"].items()]
    series += [["x [mol]", res["xi_mol"]], ["α (conversion)", res["alpha"]]]
    series += [[name, a] for name, a in res["extra"].items()]
    return _clean({
        "t": res["axis"], "series": series,
        "species": [{"label": labels[sid], "n": a} for sid, a in res["n_mol"].items()],
        "limiting": labels[res["limiting"]], "scalars": res["scalars"],
        "window": res["window_s"], "alpha": res["alpha"]})


_HERE = os.path.dirname(os.path.abspath(__file__))
_PAGE_CACHE = {}


def _js_data():
    """Reaction library as JSON for the in-browser engine (single source of truth)."""
    import json
    out = []
    for rid, r in REACTIONS.items():
        out.append(dict(id=rid, eq=r["eq"], V0=r["V0"], Ea=r["Ea"], tau=r["tau"],
                        sp=[list(x) for x in r["sp"]], order=r["order"],
                        kref=r["kref"], type=r["type"]))
    return json.dumps(out, ensure_ascii=False).replace("</", "<\\/")


def build_page():
    """HTML of the website: page_template.html + the reaction data from this file.
    All calculations run in the visitor's browser (fast, smooth on phones, no
    server round trip); the Python engine below remains the reference."""
    if "html" not in _PAGE_CACHE:
        with open(os.path.join(_HERE, "page_template.html"), encoding="utf-8") as fh:
            tpl = fh.read()
        _PAGE_CACHE["html"] = tpl.replace("/*DATA*/", "const REACTIONS_DATA=" + _js_data() + ";")
    return _PAGE_CACHE["html"]


def export_static(folder="public"):
    """Write public/index.html (for a Render *Static Site*: no sleeping, instant)."""
    path = os.path.join(_HERE, folder)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(build_page())
    print("Wrote", os.path.join(path, "index.html"))


def serve(port=None, open_browser=False):
    import gzip
    import json
    import threading
    import webbrowser
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlparse, parse_qs

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype, cache=None):
            data = body.encode("utf-8")
            gz = "gzip" in self.headers.get("Accept-Encoding", "") and len(data) > 1024
            if gz:
                data = gzip.compress(data, 6)
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            if gz:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
            if cache:
                self.send_header("Cache-Control", cache)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            u = urlparse(self.path)
            try:
                if u.path in ("/", "/index.html"):
                    self._send(200, build_page(), "text/html", "public, max-age=300")
                elif u.path == "/health":
                    self._send(200, "ok", "text/plain")
                elif u.path == "/api/reactions":
                    self._send(200, json.dumps(_clean(_api_reactions())), "application/json")
                elif u.path == "/api/simulate":
                    self._send(200, json.dumps(_api_simulate(parse_qs(u.query))), "application/json")
                else:
                    self._send(404, "not found", "text/plain")
            except (ValueError, KeyError) as e:
                self._send(400, json.dumps({"error": str(e)}), "application/json")

        def do_HEAD(self):
            self.do_GET()

        def log_message(self, *args):
            pass

    # Render supplies the listening port through the PORT environment variable.
    # Bind to 0.0.0.0 so the hosted service can receive external requests.
    port = int(os.environ.get("PORT", port or 8000))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Website running at {url}   (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


def main():
    args = sys.argv[1:]
    if "--export" in args:
        export_static()
        return
    if "--desktop" not in args:
        serve(open_browser="--no-browser" not in args)
        return
    _choose_backend()
    nums = [a for a in args if a.isdigit()]
    if nums:
        launch_interface(int(nums[0]))
        return
    while True:
        print("\n=== Reactions ===")
        for k, r in REACTIONS.items():
            print(f"{k:>3}) {r['eq']}   [{r['type']}]")
        try:
            choice = input("\nReaction number (1-20, empty = quit): ").strip()
        except EOFError:
            return
        if not choice:
            return
        if choice.isdigit() and int(choice) in REACTIONS:
            launch_interface(int(choice))      # returns when the window is closed
        else:
            print("Please enter a number between 1 and 20.")


if __name__ == "__main__":
    main()