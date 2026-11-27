"""
Chemical redox kinetics simulator - 50 balanced oxidation-reduction reactions.

Web mode:
    pip install -r requirements.txt
    python app.py

Optional desktop interface:
    pip install matplotlib
    python app.py --desktop

Kinetic model:
  * Each reaction is represented with stoichiometric extent x.
  * All 50 examples use an illustrative pseudo-first-order model.
  * The first reactant is the limiting reactant at default settings.
  * For this first-order case, the solver uses the exact exponential solution
    x(t) = x_max * (1 - exp(-lambda*t)), rather than thousands of Euler steps.
  * tau is the illustrative half-life at the default settings, not a measured
    experimental constant. Solid/gas species use effective concentrations in
    this simplified teaching model; this is not a detailed heterogeneous model.
"""
import sys
import os
import numpy as np

# ----------------------------------------------------------------------------
# Library of 50 balanced redox equations.
# Species: (id, label, stoichiometric coefficient, kind, default concentration)
# Reactants use kind "c"; products use kind "p".
# Default concentrations make the first reactant limiting and other reactants
# stoichiometrically in excess. The model is intentionally pseudo-first-order.
# ----------------------------------------------------------------------------
REACTIONS = {
    1: dict(name="إزاحة الحديد للنحاس", eq="Fe(s) + Cu²⁺ → Fe²⁺ + Cu(s)", V0=0.1, Ea=45, tau=120,
            sp=[("Fe", "Fe(s)", -1, "c", 0.01), ("Cu2", "Cu²⁺", -1, "c", 0.02), ("Fe2", "Fe²⁺", 1, "p"), ("Cu", "Cu(s)", 1, "p")], order={"Fe": 1}),
    2: dict(name="إزاحة الزنك للنحاس", eq="Zn(s) + Cu²⁺ → Zn²⁺ + Cu(s)", V0=0.1, Ea=40, tau=90,
            sp=[("Zn", "Zn(s)", -1, "c", 0.01), ("Cu2", "Cu²⁺", -1, "c", 0.02), ("Zn2", "Zn²⁺", 1, "p"), ("Cu", "Cu(s)", 1, "p")], order={"Zn": 1}),
    3: dict(name="المغنيسيوم مع الحمض", eq="Mg(s) + 2H⁺ → Mg²⁺ + H₂(g)", V0=0.1, Ea=45, tau=75,
            sp=[("Mg", "Mg(s)", -1, "c", 0.01), ("H", "H⁺", -2, "c", 0.04), ("Mg2", "Mg²⁺", 1, "p"), ("H2", "H₂(g)", 1, "p")], order={"Mg": 1}),
    4: dict(name="الحديد مع الحمض", eq="Fe(s) + 2H⁺ → Fe²⁺ + H₂(g)", V0=0.1, Ea=55, tau=180,
            sp=[("Fe", "Fe(s)", -1, "c", 0.01), ("H", "H⁺", -2, "c", 0.04), ("Fe2", "Fe²⁺", 1, "p"), ("H2", "H₂(g)", 1, "p")], order={"Fe": 1}),
    5: dict(name="الألومنيوم مع الحمض", eq="2Al(s) + 6H⁺ → 2Al³⁺ + 3H₂(g)", V0=0.1, Ea=60, tau=150,
            sp=[("Al", "Al(s)", -2, "c", 0.02), ("H", "H⁺", -6, "c", 0.12), ("Al3", "Al³⁺", 2, "p"), ("H2", "H₂(g)", 3, "p")], order={"Al": 1}),
    6: dict(name="الصوديوم مع الماء", eq="2Na(s) + 2H₂O → 2Na⁺ + 2OH⁻ + H₂(g)", V0=0.1, Ea=35, tau=35,
            sp=[("Na", "Na(s)", -2, "c", 0.02), ("H2O", "H₂O", -2, "c", 0.04), ("Na1", "Na⁺", 2, "p"), ("OH", "OH⁻", 2, "p"), ("H2", "H₂(g)", 1, "p")], order={"Na": 1}),
    7: dict(name="الكلوريد مع اليود", eq="Cl₂ + 2I⁻ → 2Cl⁻ + I₂", V0=0.1, Ea=35, tau=25,
            sp=[("Cl2", "Cl₂", -1, "c", 0.01), ("I", "I⁻", -2, "c", 0.04), ("Cl", "Cl⁻", 2, "p"), ("I2", "I₂", 1, "p")], order={"Cl2": 1}),
    8: dict(name="البروم مع اليود", eq="Br₂ + 2I⁻ → 2Br⁻ + I₂", V0=0.1, Ea=35, tau=30,
            sp=[("Br2", "Br₂", -1, "c", 0.01), ("I", "I⁻", -2, "c", 0.04), ("Br", "Br⁻", 2, "p"), ("I2", "I₂", 1, "p")], order={"Br2": 1}),
    9: dict(name="اختزال الحديد الثلاثي باليوديد", eq="2Fe³⁺ + 2I⁻ → 2Fe²⁺ + I₂", V0=0.1, Ea=45, tau=100,
            sp=[("Fe3", "Fe³⁺", -2, "c", 0.02), ("I", "I⁻", -2, "c", 0.04), ("Fe2", "Fe²⁺", 2, "p"), ("I2", "I₂", 1, "p")], order={"Fe3": 1}),
    10: dict(name="أكسدة الحديد الثنائي بالكلور", eq="Cl₂ + 2Fe²⁺ → 2Cl⁻ + 2Fe³⁺", V0=0.1, Ea=40, tau=45,
            sp=[("Cl2", "Cl₂", -1, "c", 0.01), ("Fe2", "Fe²⁺", -2, "c", 0.04), ("Cl", "Cl⁻", 2, "p"), ("Fe3", "Fe³⁺", 2, "p")], order={"Cl2": 1}),
    11: dict(name="برمنغنات مع الحديد الثنائي", eq="MnO₄⁻ + 5Fe²⁺ + 8H⁺ → Mn²⁺ + 5Fe³⁺ + 4H₂O", V0=0.1, Ea=50, tau=70,
            sp=[("MnO4", "MnO₄⁻", -1, "c", 0.01), ("Fe2", "Fe²⁺", -5, "c", 0.1), ("H", "H⁺", -8, "c", 0.16), ("Mn2", "Mn²⁺", 1, "p"), ("Fe3", "Fe³⁺", 5, "p"), ("H2O", "H₂O", 4, "p")], order={"MnO4": 1}),
    12: dict(name="ثنائي كرومات مع الحديد الثنائي", eq="Cr₂O₇²⁻ + 6Fe²⁺ + 14H⁺ → 2Cr³⁺ + 6Fe³⁺ + 7H₂O", V0=0.1, Ea=50, tau=90,
            sp=[("Cr2O7", "Cr₂O₇²⁻", -1, "c", 0.01), ("Fe2", "Fe²⁺", -6, "c", 0.12), ("H", "H⁺", -14, "c", 0.28), ("Cr3", "Cr³⁺", 2, "p"), ("Fe3", "Fe³⁺", 6, "p"), ("H2O", "H₂O", 7, "p")], order={"Cr2O7": 1}),
    13: dict(name="بيروكسيد ثنائي الكبريتات مع اليوديد", eq="S₂O₈²⁻ + 2I⁻ → 2SO₄²⁻ + I₂", V0=0.1, Ea=50, tau=80,
            sp=[("S2O8", "S₂O₈²⁻", -1, "c", 0.01), ("I", "I⁻", -2, "c", 0.04), ("SO4", "SO₄²⁻", 2, "p"), ("I2", "I₂", 1, "p")], order={"S2O8": 1}),
    14: dict(name="بيروكسيد ثنائي الكبريتات مع الحديد", eq="S₂O₈²⁻ + 2Fe²⁺ → 2SO₄²⁻ + 2Fe³⁺", V0=0.1, Ea=50, tau=100,
            sp=[("S2O8", "S₂O₈²⁻", -1, "c", 0.01), ("Fe2", "Fe²⁺", -2, "c", 0.04), ("SO4", "SO₄²⁻", 2, "p"), ("Fe3", "Fe³⁺", 2, "p")], order={"S2O8": 1}),
    15: dict(name="بيروكسيد الهيدروجين مع اليوديد", eq="H₂O₂ + 2I⁻ + 2H⁺ → I₂ + 2H₂O", V0=0.1, Ea=45, tau=55,
            sp=[("H2O2", "H₂O₂", -1, "c", 0.01), ("I", "I⁻", -2, "c", 0.04), ("H", "H⁺", -2, "c", 0.04), ("I2", "I₂", 1, "p"), ("H2O", "H₂O", 2, "p")], order={"H2O2": 1}),
    16: dict(name="تفكك بيروكسيد الهيدروجين", eq="2H₂O₂ → 2H₂O + O₂(g)", V0=0.1, Ea=45, tau=100,
            sp=[("H2O2", "H₂O₂", -2, "c", 0.02), ("H2O", "H₂O", 2, "p"), ("O2", "O₂(g)", 1, "p")], order={"H2O2": 1}),
    17: dict(name="تفكك أيون النحاس الأحادي", eq="2Cu⁺ → Cu²⁺ + Cu(s)", V0=0.1, Ea=35, tau=60,
            sp=[("Cu1", "Cu⁺", -2, "c", 0.02), ("Cu2", "Cu²⁺", 1, "p"), ("Cu", "Cu(s)", 1, "p")], order={"Cu1": 1}),
    18: dict(name="القصدير الثنائي مع الزئبق الثنائي", eq="Hg²⁺ + Sn²⁺ → Hg(l) + Sn⁴⁺", V0=0.1, Ea=35, tau=60,
            sp=[("Hg2", "Hg²⁺", -1, "c", 0.01), ("Sn2", "Sn²⁺", -1, "c", 0.02), ("Hg", "Hg(l)", 1, "p"), ("Sn4", "Sn⁴⁺", 1, "p")], order={"Hg2": 1}),
    19: dict(name="إزاحة الفضة بالنحاس", eq="2Ag⁺ + Cu(s) → 2Ag(s) + Cu²⁺", V0=0.1, Ea=35, tau=50,
            sp=[("Ag", "Ag⁺", -2, "c", 0.02), ("Cu", "Cu(s)", -1, "c", 0.02), ("Ag0", "Ag(s)", 2, "p"), ("Cu2", "Cu²⁺", 1, "p")], order={"Ag": 1}),
    20: dict(name="إزاحة الفضة بالزنك", eq="2Ag⁺ + Zn(s) → 2Ag(s) + Zn²⁺", V0=0.1, Ea=35, tau=40,
            sp=[("Ag", "Ag⁺", -2, "c", 0.02), ("Zn", "Zn(s)", -1, "c", 0.02), ("Ag0", "Ag(s)", 2, "p"), ("Zn2", "Zn²⁺", 1, "p")], order={"Ag": 1}),
    21: dict(name="اختزال الذهب بالزنك", eq="2Au³⁺ + 3Zn(s) → 2Au(s) + 3Zn²⁺", V0=0.1, Ea=40, tau=70,
            sp=[("Au3", "Au³⁺", -2, "c", 0.02), ("Zn", "Zn(s)", -3, "c", 0.06), ("Au", "Au(s)", 2, "p"), ("Zn2", "Zn²⁺", 3, "p")], order={"Au3": 1}),
    22: dict(name="أكسدة القصدير بالحديد الثلاثي", eq="2Fe³⁺ + Sn²⁺ → 2Fe²⁺ + Sn⁴⁺", V0=0.1, Ea=40, tau=75,
            sp=[("Fe3", "Fe³⁺", -2, "c", 0.02), ("Sn2", "Sn²⁺", -1, "c", 0.02), ("Fe2", "Fe²⁺", 2, "p"), ("Sn4", "Sn⁴⁺", 1, "p")], order={"Fe3": 1}),
    23: dict(name="أكسدة اليوديد بالكوبالت", eq="2Co³⁺ + 2I⁻ → 2Co²⁺ + I₂", V0=0.1, Ea=45, tau=80,
            sp=[("Co3", "Co³⁺", -2, "c", 0.02), ("I", "I⁻", -2, "c", 0.04), ("Co2", "Co²⁺", 2, "p"), ("I2", "I₂", 1, "p")], order={"Co3": 1}),
    24: dict(name="برمنغنات مع الأوكسالات", eq="2MnO₄⁻ + 5C₂O₄²⁻ + 16H⁺ → 2Mn²⁺ + 10CO₂ + 8H₂O", V0=0.1, Ea=55, tau=100,
            sp=[("MnO4", "MnO₄⁻", -2, "c", 0.02), ("Ox", "C₂O₄²⁻", -5, "c", 0.1), ("H", "H⁺", -16, "c", 0.32), ("Mn2", "Mn²⁺", 2, "p"), ("CO2", "CO₂", 10, "p"), ("H2O", "H₂O", 8, "p")], order={"MnO4": 1}),
    25: dict(name="ثنائي كرومات مع الكبريتيت", eq="Cr₂O₇²⁻ + 3SO₃²⁻ + 8H⁺ → 2Cr³⁺ + 3SO₄²⁻ + 4H₂O", V0=0.1, Ea=50, tau=90,
            sp=[("Cr2O7", "Cr₂O₇²⁻", -1, "c", 0.01), ("SO3", "SO₃²⁻", -3, "c", 0.06), ("H", "H⁺", -8, "c", 0.16), ("Cr3", "Cr³⁺", 2, "p"), ("SO4", "SO₄²⁻", 3, "p"), ("H2O", "H₂O", 4, "p")], order={"Cr2O7": 1}),
    26: dict(name="برمنغنات مع بيروكسيد الهيدروجين", eq="2MnO₄⁻ + 5H₂O₂ + 6H⁺ → 2Mn²⁺ + 5O₂ + 8H₂O", V0=0.1, Ea=50, tau=85,
            sp=[("MnO4", "MnO₄⁻", -2, "c", 0.02), ("H2O2", "H₂O₂", -5, "c", 0.1), ("H", "H⁺", -6, "c", 0.12), ("Mn2", "Mn²⁺", 2, "p"), ("O2", "O₂", 5, "p"), ("H2O", "H₂O", 8, "p")], order={"MnO4": 1}),
    27: dict(name="برمنغنات مع النتريت", eq="2MnO₄⁻ + 5NO₂⁻ + 6H⁺ → 2Mn²⁺ + 5NO₃⁻ + 3H₂O", V0=0.1, Ea=50, tau=95,
            sp=[("MnO4", "MnO₄⁻", -2, "c", 0.02), ("NO2", "NO₂⁻", -5, "c", 0.1), ("H", "H⁺", -6, "c", 0.12), ("Mn2", "Mn²⁺", 2, "p"), ("NO3", "NO₃⁻", 5, "p"), ("H2O", "H₂O", 3, "p")], order={"MnO4": 1}),
    28: dict(name="ثنائي كرومات مع كبريتيد الهيدروجين", eq="Cr₂O₇²⁻ + 3H₂S + 8H⁺ → 2Cr³⁺ + 3S(s) + 7H₂O", V0=0.1, Ea=50, tau=100,
            sp=[("Cr2O7", "Cr₂O₇²⁻", -1, "c", 0.01), ("H2S", "H₂S", -3, "c", 0.06), ("H", "H⁺", -8, "c", 0.16), ("Cr3", "Cr³⁺", 2, "p"), ("S", "S(s)", 3, "p"), ("H2O", "H₂O", 7, "p")], order={"Cr2O7": 1}),
    29: dict(name="أكسدة كبريتيد الهيدروجين بالحديد", eq="2Fe³⁺ + H₂S → 2Fe²⁺ + S(s) + 2H⁺", V0=0.1, Ea=45, tau=80,
            sp=[("Fe3", "Fe³⁺", -2, "c", 0.02), ("H2S", "H₂S", -1, "c", 0.02), ("Fe2", "Fe²⁺", 2, "p"), ("S", "S(s)", 1, "p"), ("H", "H⁺", 2, "p")], order={"Fe3": 1}),
    30: dict(name="أكسدة اليوديد بأيون النحاس", eq="2Cu²⁺ + 4I⁻ → 2CuI(s) + I₂", V0=0.1, Ea=40, tau=80,
            sp=[("Cu2", "Cu²⁺", -2, "c", 0.02), ("I", "I⁻", -4, "c", 0.08), ("CuI", "CuI(s)", 2, "p"), ("I2", "I₂", 1, "p")], order={"Cu2": 1}),
    31: dict(name="عدم تناسب الكلور في الوسط القاعدي", eq="Cl₂ + 2OH⁻ → Cl⁻ + ClO⁻ + H₂O", V0=0.1, Ea=35, tau=50,
            sp=[("Cl2", "Cl₂", -1, "c", 0.01), ("OH", "OH⁻", -2, "c", 0.04), ("Cl", "Cl⁻", 1, "p"), ("ClO", "ClO⁻", 1, "p"), ("H2O", "H₂O", 1, "p")], order={"Cl2": 1}),
    32: dict(name="عدم تناسب الهيبوكلوريت", eq="3ClO⁻ → 2Cl⁻ + ClO₃⁻", V0=0.1, Ea=40, tau=70,
            sp=[("ClO", "ClO⁻", -3, "c", 0.03), ("Cl", "Cl⁻", 2, "p"), ("ClO3", "ClO₃⁻", 1, "p")], order={"ClO": 1}),
    33: dict(name="أكسدة الفلور للماء", eq="2F₂ + 2H₂O → 4HF + O₂", V0=0.1, Ea=35, tau=25,
            sp=[("F2", "F₂", -2, "c", 0.02), ("H2O", "H₂O", -2, "c", 0.04), ("HF", "HF", 4, "p"), ("O2", "O₂", 1, "p")], order={"F2": 1}),
    34: dict(name="احتراق الهيدروجين", eq="2H₂ + O₂ → 2H₂O", V0=0.1, Ea=35, tau=30,
            sp=[("H2", "H₂", -2, "c", 0.02), ("O2", "O₂", -1, "c", 0.02), ("H2O", "H₂O", 2, "p")], order={"H2": 1}),
    35: dict(name="احتراق الميثان", eq="CH₄ + 2O₂ → CO₂ + 2H₂O", V0=0.1, Ea=50, tau=60,
            sp=[("CH4", "CH₄", -1, "c", 0.01), ("O2", "O₂", -2, "c", 0.04), ("CO2", "CO₂", 1, "p"), ("H2O", "H₂O", 2, "p")], order={"CH4": 1}),
    36: dict(name="أكسدة أول أكسيد الكربون", eq="2CO + O₂ → 2CO₂", V0=0.1, Ea=45, tau=50,
            sp=[("CO", "CO", -2, "c", 0.02), ("O2", "O₂", -1, "c", 0.02), ("CO2", "CO₂", 2, "p")], order={"CO": 1}),
    37: dict(name="تكوّن أكسيد الحديد الثلاثي", eq="4Fe + 3O₂ → 2Fe₂O₃", V0=0.1, Ea=55, tau=180,
            sp=[("Fe", "Fe(s)", -4, "c", 0.04), ("O2", "O₂", -3, "c", 0.06), ("Fe2O3", "Fe₂O₃(s)", 2, "p")], order={"Fe": 1}),
    38: dict(name="احتراق المغنيسيوم", eq="2Mg + O₂ → 2MgO", V0=0.1, Ea=40, tau=35,
            sp=[("Mg", "Mg(s)", -2, "c", 0.02), ("O2", "O₂", -1, "c", 0.02), ("MgO", "MgO(s)", 2, "p")], order={"Mg": 1}),
    39: dict(name="تكوّن أكسيد الألومنيوم", eq="4Al + 3O₂ → 2Al₂O₃", V0=0.1, Ea=60, tau=160,
            sp=[("Al", "Al(s)", -4, "c", 0.04), ("O2", "O₂", -3, "c", 0.06), ("Al2O3", "Al₂O₃(s)", 2, "p")], order={"Al": 1}),
    40: dict(name="تكوّن أكسيد النحاس", eq="2Cu + O₂ → 2CuO", V0=0.1, Ea=45, tau=100,
            sp=[("Cu", "Cu(s)", -2, "c", 0.02), ("O2", "O₂", -1, "c", 0.02), ("CuO", "CuO(s)", 2, "p")], order={"Cu": 1}),
    41: dict(name="أكسدة ثاني أكسيد الكبريت", eq="2SO₂ + O₂ → 2SO₃", V0=0.1, Ea=50, tau=90,
            sp=[("SO2", "SO₂", -2, "c", 0.02), ("O2", "O₂", -1, "c", 0.02), ("SO3", "SO₃", 2, "p")], order={"SO2": 1}),
    42: dict(name="أكسدة الأمونيا", eq="4NH₃ + 5O₂ → 4NO + 6H₂O", V0=0.1, Ea=50, tau=80,
            sp=[("NH3", "NH₃", -4, "c", 0.04), ("O2", "O₂", -5, "c", 0.1), ("NO", "NO", 4, "p"), ("H2O", "H₂O", 6, "p")], order={"NH3": 1}),
    43: dict(name="أكسدة أكسيد النيتروجين", eq="2NO + O₂ → 2NO₂", V0=0.1, Ea=40, tau=45,
            sp=[("NO", "NO", -2, "c", 0.02), ("O2", "O₂", -1, "c", 0.02), ("NO2", "NO₂", 2, "p")], order={"NO": 1}),
    44: dict(name="احتراق كبريتيد الهيدروجين", eq="2H₂S + 3O₂ → 2SO₂ + 2H₂O", V0=0.1, Ea=45, tau=60,
            sp=[("H2S", "H₂S", -2, "c", 0.02), ("O2", "O₂", -3, "c", 0.06), ("SO2", "SO₂", 2, "p"), ("H2O", "H₂O", 2, "p")], order={"H2S": 1}),
    45: dict(name="احتراق الكربون", eq="C + O₂ → CO₂", V0=0.1, Ea=45, tau=60,
            sp=[("C", "C(s)", -1, "c", 0.01), ("O2", "O₂", -1, "c", 0.02), ("CO2", "CO₂", 1, "p")], order={"C": 1}),
    46: dict(name="تفاعل الصوديوم مع الكلور", eq="2Na + Cl₂ → 2NaCl", V0=0.1, Ea=35, tau=25,
            sp=[("Na", "Na(s)", -2, "c", 0.02), ("Cl2", "Cl₂", -1, "c", 0.02), ("NaCl", "NaCl", 2, "p")], order={"Na": 1}),
    47: dict(name="تفاعل البوتاسيوم مع البروم", eq="2K + Br₂ → 2KBr", V0=0.1, Ea=35, tau=25,
            sp=[("K", "K(s)", -2, "c", 0.02), ("Br2", "Br₂", -1, "c", 0.02), ("KBr", "KBr", 2, "p")], order={"K": 1}),
    48: dict(name="أكسدة كلوريد الحديد الثنائي", eq="2FeCl₂ + Cl₂ → 2FeCl₃", V0=0.1, Ea=40, tau=45,
            sp=[("FeCl2", "FeCl₂", -2, "c", 0.02), ("Cl2", "Cl₂", -1, "c", 0.02), ("FeCl3", "FeCl₃", 2, "p")], order={"FeCl2": 1}),
    49: dict(name="أكسدة كلوريد القصدير الثنائي", eq="SnCl₂ + Cl₂ → SnCl₄", V0=0.1, Ea=40, tau=55,
            sp=[("SnCl2", "SnCl₂", -1, "c", 0.01), ("Cl2", "Cl₂", -1, "c", 0.02), ("SnCl4", "SnCl₄", 1, "p")], order={"SnCl2": 1}),
    50: dict(name="أكسدة الثيوكبريتات باليود", eq="I₂ + 2S₂O₃²⁻ → 2I⁻ + S₄O₆²⁻", V0=0.1, Ea=35, tau=45,
            sp=[("I2", "I₂", -1, "c", 0.01), ("S2O3", "S₂O₃²⁻", -2, "c", 0.04), ("I", "I⁻", 2, "p"), ("S4O6", "S₄O₆²⁻", 1, "p")], order={"I2": 1}),
}

R = 8.314
T_REF = 298.15
N_STEPS = 1200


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
    """Set k_ref so the default first-order model has the illustrative half-life tau."""
    for r in REACTIONS.values():
        first_id = next(iter(r["order"]))
        first_j = next(i for i, s in enumerate(r["sp"]) if s[0] == first_id)
        coeff = abs(r["sp"][first_j][2])
        r["kref"] = float(np.log(2.0) / (coeff * r["tau"]))
        r["type"] = "رتبة أولى (منحنى أسي)"
        r["model_note"] = "نموذج رتبة أولى توضيحي؛ معاملات السرعة ليست قياسات تجريبية."


_calibrate()


def _first_order_info(r, n0, xm):
    """Return (lambda, exact-mask) for samples where the first-order species limits x."""
    sid = next(iter(r["order"]))
    j = next(i for i, s in enumerate(r["sp"]) if s[0] == sid)
    coeff = abs(r["sp"][j][2])
    cap = n0[j] / coeff
    mask = np.isclose(cap, xm, rtol=1e-8, atol=1e-14)
    return j, coeff, mask


def _integrate(r, n0, V, k, xm, t_max):
    """Integrate the extent. Use exact exponential kinetics whenever applicable."""
    j, coeff, mask = _first_order_info(r, n0, xm)
    times = np.linspace(0.0, t_max, N_STEPS + 1)
    hist = np.empty((N_STEPS + 1, V.size))
    if np.all(mask):
        lam = k * coeff
        hist[:] = xm[None, :] * (-np.expm1(-times[:, None] * lam[None, :]))
        return hist

    # Safe numerical fallback for user settings where another reactant becomes limiting.
    dt = t_max / N_STEPS
    xi = np.zeros(V.size)
    hist[0] = xi
    for i in range(1, N_STEPS + 1):
        n = [n0[q] + s[2] * xi for q, s in enumerate(r["sp"])]
        xi = np.minimum(xi + _rate(r, n, V, k) * dt, xm)
        hist[i] = xi
    return hist


def _auto_window(r, n0, V, k, xm, target=0.97):
    """Choose a window reaching target conversion; analytic for first-order cases."""
    j, coeff, mask = _first_order_info(r, n0, xm)
    if np.all(mask):
        lam = k * coeff
        if np.all(lam > 0):
            return float(1.3 * np.max(-np.log1p(-target) / lam))
    kk = float(np.min(k))
    w = 4.0 * r["tau"] * r["kref"] / kk if kk > 0 else 4.0 * r["tau"]
    for _ in range(10):
        hit = _integrate(r, n0, V, k, xm, w) / xm >= target
        if not hit.any(axis=0).all():
            w *= 4.0
            continue
        w_new = 1.3 * float((hit.argmax(axis=0) * w / N_STEPS).max())
        if w_new >= 0.8 * w or w_new <= 0:
            break
        w = w_new
    return float(w)


def simulate(reaction, amounts=None, V_L=None, T_C=25.0, Ea_kJ=None, k_mult=1.0,
             t_max_s=None, n_points=201, p_kPa=101.3, v_head_L=0.5):
    """
    Simulate one reaction of the library with the extent-of-reaction method.

    Inputs (scalars or numpy arrays of the same length -> Monte Carlo ready)
    -----------------------------------------------------------------------
    reaction  : reaction number 1..50 (see REACTIONS)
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
        raise ValueError("reaction must be an integer between 1 and 50.")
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
        # Display Y-axis tick labels as ordinary decimal numbers.
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.yaxis.get_major_formatter().set_scientific(False)
        ax.yaxis.get_major_formatter().set_useOffset(False)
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
        out.append(dict(id=rid, name=r["name"], eq=r["eq"], type=r["type"], model=r["model_note"], inputs=inputs))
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


def serve(port=None, open_browser=False):
    import json
    import threading
    import webbrowser
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlparse, parse_qs

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            u = urlparse(self.path)
            try:
                if u.path == "/":
                    self._send(200, _PAGE, "text/html")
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

        def log_message(self, *args):
            pass

    # Render supplies the listening port through the PORT environment variable.
    # Bind to 0.0.0.0 so the hosted service can receive external requests.
    port = int(os.environ.get("PORT", port or 8000))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    url = f"http://0.0.0.0:{server.server_address[1]}/"
    print(f"Website running at {url}   (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


_PAGE = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>محاكي الحركية الكيميائية</title>
<style>
:root{--bg:#f6f7fb;--fg:#1f2430;--mut:#667085;--card:#fff;--line:#dfe3ec;--acc:#c2410c;--soft:#fff3ec;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#12151b;--fg:#e8eaf0;--mut:#9aa3b5;--card:#1b2029;--line:#303846;--acc:#fb923c;--soft:#2a2019;color-scheme:dark}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,"Segoe UI",Tahoma,Arial,sans-serif}
header{background:var(--card);border-bottom:1px solid var(--line);padding:12px 18px;display:flex;justify-content:space-between;align-items:center;gap:10px}
header h1{font-size:1.1rem;margin:0}header span{color:var(--mut);font-size:.8rem}
.wrap{display:grid;grid-template-columns:290px 1fr;gap:14px;padding:14px;max-width:1300px;margin:auto}
@media(max-width:860px){.wrap{grid-template-columns:1fr}aside{max-height:210px}}
aside{background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:auto;max-height:calc(100vh - 100px);position:sticky;top:10px}
.searchbox{position:sticky;top:0;background:var(--card);padding:10px;border-bottom:1px solid var(--line);z-index:2}
.searchbox input{width:100%;padding:10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--fg);font:inherit;direction:rtl}
#no-results{display:none;padding:14px;color:var(--mut);font-size:.85rem;text-align:center}
aside button{display:block;width:100%;text-align:right;background:none;border:0;border-bottom:1px solid var(--line);color:var(--fg);padding:9px 12px;cursor:pointer;font:inherit;font-size:.85rem}
aside button small{display:block;color:var(--mut);font-size:.72rem}
aside button.on{background:var(--soft);border-right:4px solid var(--acc)}
aside .eqs{direction:ltr;text-align:left;font-weight:600}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 14px}
#eq{direction:ltr;text-align:center;font-size:1.25rem;font-weight:700;color:var(--acc);margin:0 0 2px}
#tp{text-align:center;color:var(--mut);font-size:.8rem;margin-bottom:10px}
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:8px;margin-bottom:10px}
.g div{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:6px 10px}
.g label{display:flex;justify-content:space-between;font-size:.82rem;gap:6px}.g b{color:var(--acc);direction:ltr}
input[type=range]{width:100%;accent-color:var(--acc)}
select{width:100%;padding:8px;background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:8px;font:inherit;margin-bottom:10px}
.p{display:grid;grid-template-columns:2fr 1fr;gap:10px}@media(max-width:700px){.p{grid-template-columns:1fr}}
canvas{width:100%;height:330px;display:block;touch-action:pan-y}
.hint{color:var(--mut);font-size:.78rem;margin:8px 2px}
.k{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}
.k div{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 12px;direction:ltr}
.k small{display:block;color:var(--mut);font-size:.72rem}.k b{font-size:1rem}
</style></head><body>
<header><h1>محاكي تفاعلات الأكسدة والاختزال</h1><span>50 تفاعلًا • حركية رتبة أولى • منحنيات أسية</span></header>
<div class="wrap"><aside id="list"></aside><main>
<div class="card"><div id="eq"></div><div id="tp"></div>
<div class="g" id="ctl"></div>
<select id="q"></select>
<div class="p"><canvas id="c1"></canvas><canvas id="c2"></canvas></div>
<div class="hint">مرّر الفأرة (أو اللمس) على المنحنى لاختيار اللحظة: يظهر الخط العمودي وتتحدّث أعمدة المواد.</div>
<div class="k" id="kpi"></div></div></main></div>
<script>
let RX=[],cur=0,vals={},D=null,idx=0,qi=0,seq=0,tmr;
const PL=64,PR=12,PT=14,PB=36;
const f=v=>{if(v==null||!Number.isFinite(Number(v)))return"—";return new Intl.NumberFormat("en-US",{useGrouping:false,maximumSignificantDigits:6}).format(Number(v))};
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n);
async function init(){RX=await(await fetch("/api/reactions")).json();
 const aside=document.getElementById("list");
 aside.innerHTML='<div class="searchbox"><input id="rx-search" type="search" placeholder="ابحث باسم التفاعل أو المعادلة أو رقمه..." autocomplete="off"></div><div id="rx-items"></div><div id="no-results">لا توجد تفاعلات مطابقة لبحثك.</div>';
 document.getElementById("rx-items").innerHTML=RX.map((r,i)=>`<button id="b${i}" onclick="pick(${i})"><span class="eqs">${r.id}. ${r.eq}</span><small>${r.name} • ${r.type}</small></button>`).join("");
 document.getElementById("rx-search").addEventListener("input",filterReactions);
 pick(0)}
function filterReactions(){const q=document.getElementById("rx-search").value.trim().toLocaleLowerCase();let visible=0;
 RX.forEach((r,i)=>{const hay=[r.id,r.name,r.eq,r.type].join(" ").toLocaleLowerCase();const show=hay.includes(q);document.getElementById("b"+i).style.display=show?"block":"none";if(show)visible++});
 document.getElementById("no-results").style.display=visible?"none":"block"}
function pick(i){cur=i;const r=RX[i];vals={};r.inputs.forEach(x=>vals[x.key]=x.val);idx=0;qi=0;
 RX.forEach((_,j)=>document.getElementById("b"+j).classList.toggle("on",j==i));
 document.getElementById("eq").textContent=r.eq;document.getElementById("tp").textContent=r.name+" • "+r.type;
 document.getElementById("ctl").innerHTML=r.inputs.map(x=>`<div><label><span>${x.label}</span><b id="o_${x.key}">${f(x.val)}</b></label><input type="range" data-k="${x.key}" min="${x.min}" max="${x.max}" step="${x.step}" value="${x.val}"></div>`).join("");
 run(true)}
document.addEventListener("input",e=>{const k=e.target.dataset&&e.target.dataset.k;if(!k)return;vals[k]=+e.target.value;document.getElementById("o_"+k).textContent=f(vals[k]);clearTimeout(tmr);tmr=setTimeout(()=>run(false),40)});
document.getElementById("q").onchange=e=>{qi=+e.target.value;draw()};
async function run(rebuild){const my=++seq,p=new URLSearchParams({reaction:RX[cur].id,...vals});
 const r=await fetch("/api/simulate?"+p),d=await r.json();if(my!=seq)return;
 if(d.error){document.getElementById("kpi").textContent=d.error;return}
 D=d;if(rebuild||qi>=D.series.length){document.getElementById("q").innerHTML=D.series.map((s,i)=>`<option value="${i}">${s[0]}</option>`).join("");qi=0}
 document.getElementById("q").value=qi;draw()}
function cv(id){const c=document.getElementById(id),d=devicePixelRatio||1,W=c.clientWidth,H=c.clientHeight;c.width=W*d;c.height=H*d;const g=c.getContext("2d");g.setTransform(d,0,0,d,0,0);return[g,W,H,c]}
function draw(){if(!D)return;const t=D.t,N=t.length,tm=t[N-1],[nm,y]=D.series[qi],fg=css("--fg"),mut=css("--mut"),ln=css("--line"),acc=css("--acc");
 let[g,W,H]=cv("c1");const pw=W-PL-PR,ph=H-PT-PB;let lo=Math.min(...y),hi=Math.max(...y);
 if(!/^ln|^P /.test(nm))lo=Math.min(lo,0);if(hi-lo<1e-15)hi=lo+1;hi+=(hi-lo)*.06;
 const X=v=>PL+v/tm*pw,Y=v=>PT+ph-(v-lo)/(hi-lo)*ph;g.font="11px system-ui";
 for(let k=0;k<=5;k++){const v=lo+(hi-lo)*k/5;g.strokeStyle=ln;g.beginPath();g.moveTo(PL,Y(v));g.lineTo(PL+pw,Y(v));g.stroke();g.fillStyle=mut;g.textAlign="right";g.fillText(f(v),PL-5,Y(v)+4)}
 for(let k=0;k<=4;k++){g.fillStyle=mut;g.textAlign="center";g.fillText(f(tm*k/4),X(tm*k/4),PT+ph+15)}
 g.fillStyle=fg;g.textAlign="center";g.fillText("t (s)",PL+pw/2,H-4);g.textAlign="left";g.fillStyle=mut;g.fillText(nm,PL+4,PT+10);
 g.strokeStyle=acc;g.lineWidth=2.5;g.beginPath();t.forEach((v,p)=>p?g.lineTo(X(v),Y(y[p])):g.moveTo(X(v),Y(y[p])));g.stroke();
 g.strokeStyle=fg;g.lineWidth=1.2;g.setLineDash([5,4]);g.beginPath();g.moveTo(X(t[idx]),PT);g.lineTo(X(t[idx]),PT+ph);g.stroke();g.setLineDash([]);
 g.fillStyle=fg;g.beginPath();g.arc(X(t[idx]),Y(y[idx]),4,0,7);g.fill();
 g.textAlign="right";g.fillStyle=fg;g.fillText(`t = ${f(t[idx])} s ، ${f(y[idx])}`,W-8,PT+10);
 [g,W,H]=cv("c2");const sp=D.species,m=sp.length,top=Math.max(...sp.map(s=>Math.max(...s.n)))*1.2||1,bw=(W-20)/m,pal=["#c2410c","#2563eb","#16a34a","#9333ea","#d97706","#0891b2"];
 g.font="11px system-ui";g.textAlign="center";
 sp.forEach((s,j)=>{const x0=10+j*bw+bw*.15,w=bw*.7,h0=s.n[0]/top*(H-60),h1=s.n[idx]/top*(H-60);
  g.fillStyle=pal[j%6];g.globalAlpha=.85;g.fillRect(x0,H-28-h1,w,h1);g.globalAlpha=1;
  g.strokeStyle=fg;g.setLineDash([4,3]);g.strokeRect(x0,H-28-h0,w,h0);g.setLineDash([]);
  g.fillStyle=fg;g.fillText(f(s.n[idx]),x0+w/2,H-32-h1);g.fillStyle=mut;g.fillText(s.label,x0+w/2,H-12)});
 g.textAlign="right";g.fillStyle=mut;g.fillText(`n (mol) عند t = ${f(t[idx])} s`,W-6,14);
 const sc=D.scalars,card=(a,b)=>`<div><small>${a}</small><b>${b}</b></div>`;
 document.getElementById("kpi").innerHTML=card("limiting reagent",D.limiting)+card("x_max [mol]",f(sc["x_max [mol]"]))+card("t½ [s]  (x = x_max/2)",f(sc["t_half [s]"]))+card("k(T)",f(sc["k(T)"]))+card("time window [s] (auto)",f(D.window))+card("α(t)",f(D.alpha[idx]))}
function move(e){if(!D)return;const c=document.getElementById("c1"),rc=c.getBoundingClientRect(),pw=rc.width-PL-PR,N=D.t.length;
 idx=Math.max(0,Math.min(N-1,Math.round((e.clientX-rc.left-PL)/pw*(N-1))));draw()}
const c1=document.getElementById("c1");c1.addEventListener("pointermove",move);c1.addEventListener("pointerdown",move);
addEventListener("resize",draw);matchMedia("(prefers-color-scheme: dark)").addEventListener("change",draw);
init();
</script></body></html>
"""


def main():
    args = sys.argv[1:]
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
            choice = input("\nReaction number (1-50, empty = quit): ").strip()
        except EOFError:
            return
        if not choice:
            return
        if choice.isdigit() and int(choice) in REACTIONS:
            launch_interface(int(choice))      # returns when the window is closed
        else:
            print("Please enter a number between 1 and 50.")


if __name__ == "__main__":
    main()