# Safety limits for a Formlabs Silicone 40A specimen: an engineering estimate

Written 2026-12-24. Status: **an estimate from published data, not a measurement.** When
it was written the limits in the code (`geometry_design/constraints.py`) were stretch 1.5,
averaged stretch 1.5, peel 0.65 MPa and shear 0.65 MPa; the tables below compare against
those. They are kept as `constraints.BONDED`. The limits now in force were decided by the
user afterwards, from the rig, and differ from this estimate: see
[Decisions taken after this estimate](#decisions-taken-after-this-estimate).

## Summary

| Limit | In the code | This estimate | Verdict |
|---|---|---|---|
| Largest principal stretch (pointwise and 5 mm average) | 1.5 | 1.5 (range 1.3 to 1.7) | keep |
| Peel traction on a bonded face | 0.65 MPa | 0.60 MPa (range 0.5 to 0.7) | lower, pending the adhesive |
| Shear traction on a bonded face | 0.65 MPa | 0.60 MPa (range 0.5 to 0.7) | lower, pending the adhesive |

Three things decide where in the range the bond limits sit, and none is known here:

1. which adhesive and primer the rig uses (with DOWSIL 734 the estimate is nearer 0.5 MPa);
2. how many load cycles a specimen sees (the estimate assumes many; a few dozen would allow
   more);
3. the stress at the rim of the bonded face, which no route below covers.

An **unprimed** bond is estimated to fail below the load the plain bar already applies.

## What the limits are applied to

- *Stretch*: the largest principal stretch anywhere in the specimen, pointwise in the
  designable part and averaged over 5 mm balls everywhere (`safety.py`).
- *Peel* and *shear*: the normal and tangential traction on the two 20 x 20 mm bonded faces,
  from nodal reaction forces, averaged with a cone weight of radius 5 mm. So the number
  compared with the limit is a local average over about a quarter of the face width, not the
  peak at the rim (where the traction of this model is singular) and not the face mean.
- The model's material: Young's modulus 1.31 MPa, Poisson ratio 0.45, so shear modulus
  mu = 1.31 / 2.9 = 0.45 MPa.

## Inputs

### Formlabs Silicone 40A Resin, technical data sheet (rev. 01, 18 Aug 2023), post-cured

| Property | Value | Method |
|---|---|---|
| Ultimate tensile strength | 5 MPa | ASTM D412-06 Type C, 500 mm/min |
| Elongation at break | 230% (stretch 3.3) | same |
| Stress at 50% elongation | 0.4 MPa | same |
| Stress at 100% elongation | 1 MPa | same |
| Stress at 150% elongation | 2.1 MPa | same |
| Tear strength | 12 kN/m | ASTM D624-00 Type C |
| Shore hardness | 40A | ASTM D2240 |
| Ross flexing fatigue, 23 C, notched | more than 500,000 cycles | ASTM D1052, 60 degree bending |

The sheet notes that the values are from internal testing on bars printed at 100 micron
layers, and that properties "may vary based on part geometry, print orientation, print
settings, temperature". Formlabs' product page gives 5.5 MPa tensile strength under a longer
post-cure; the lower figure is used here.

Formlabs' guidance on bonding ("Using Silicone 40A Resin"): prime with the DOWSIL 1200
series, bond with a silicone adhesive such as DOWSIL 734, do not use cyanoacrylate. It gives
no bond strength.

### Adhesives

| Product | Property | Value | Source |
|---|---|---|---|
| DOWSIL 734 | tensile strength (bulk) | 1.5 MPa | Dow data sheet, ASTM D412 |
| DOWSIL 734 | elongation at break | 315% | same |
| DOWSIL 734 | tear strength, die B | 3.0 kN/m | same, ASTM D624 |
| Sil-Poxy | tensile strength (bulk) | 750 psi = 5.17 MPa | Smooth-On bulletin |
| Sil-Poxy | peel strength, silicone to silicone | 100 ppi = 17.5 kN/m | same |
| NuSil silicone adhesive on gold-plated panels | lap shear, primed | 254 to 331 psi = 1.75 to 2.28 MPa | NuSil study |
| same | lap shear, unprimed | 24 psi = 0.17 MPa | same |

The lap-shear figures are for a different adhesive on a hard-to-bond metal. They are the only
adhesive-to-metal numbers found, and stand in for "a primed silicone bond to a fixture".
Nothing was found for Silicone 40A itself bonded to anything, or for Sil-Poxy on metal or
plastic.

### Literature values

- Fatigue threshold of elastomers (the energy release rate below which a crack does not grow
  under cyclic load): commonly about **50 J/m^2**, against a toughness of 10^3 to 10^5 J/m^2.
- Cavitation in rubber (Gent and Lindley, 1959): a small cavity grows without bound when the
  hydrostatic tension reaches **5E/6** (equivalently 2.5 mu for an incompressible material).
  Later work treats this as a fracture process that depends on flaw size, and the criterion
  is not universally accepted; it is used here as an order-of-magnitude bound.

## Check: does the data sheet agree with the model's stiffness?

For an incompressible neo-Hookean bar in uniaxial tension the nominal stress is
`sigma = mu (lambda - lambda^-2)`.

| Elongation | lambda - lambda^-2 | Data sheet stress | Implied mu |
|---|---|---|---|
| 50% | 1.056 | 0.4 MPa | 0.38 MPa |
| 100% | 1.750 | 1.0 MPa | 0.57 MPa |
| 150% | 2.340 | 2.1 MPa | 0.90 MPa |

The material stiffens with strain. In the range the specimen works in (stretch up to 1.5) the
data sheet implies mu = 0.38 MPa; the model uses 0.45 MPa. A second check, Gent's relation
between Shore A hardness and modulus (quoted from memory, not fetched), gives E = 1.7 MPa for
40A, that is mu = 0.57 MPa. The model's value sits between the two. Where a route below
depends on the modulus, both 0.38 and 0.45 MPa are carried.

## Stretch limit

### Route 1: no growth of a print flaw under repeated loading

An edge flaw of depth `c` in a rubber sheet stretched to `lambda` has energy release rate

    G = 2 k W c,     k ~ 3 / sqrt(lambda),     W = (mu / 2) (lambda^2 + 2 / lambda - 3)

(the Rivlin and Thomas result with Lake's approximation for `k`; a textbook relation quoted
from memory, not from a fetched source). `W` is the neo-Hookean strain energy density in
uniaxial tension.

Assumptions: flaw depth `c` = 0.1 mm, one print layer; threshold `T0` = 50 J/m^2.

Worked at lambda = 1.5, mu = 0.38 MPa:

    W = 0.19 MPa x (2.25 + 1.333 - 3) = 0.19 x 0.583 = 0.111 MJ/m^3
    k = 3 / sqrt(1.5) = 2.45
    G = 2 x 2.45 x 0.111e6 J/m^3 x 1e-4 m = 54 J/m^2

So at the present limit a one-layer flaw sits at the fatigue threshold. `G` in J/m^2:

| mu, MPa | flaw, mm | 1.3 | 1.4 | 1.5 | 1.6 | 1.8 | 2.0 |
|---|---|---|---|---|---|---|---|
| 0.38 | 0.05 | 11 | 19 | 27 | 37 | 57 | 81 |
| 0.38 | 0.1 | 23 | 37 | 54 | 73 | 115 | 161 |
| 0.38 | 0.2 | 46 | 75 | 109 | 146 | 230 | 322 |
| 0.45 | 0.05 | 14 | 22 | 32 | 43 | 68 | 95 |
| 0.45 | 0.1 | 27 | 44 | 64 | 86 | 136 | 191 |
| 0.45 | 0.2 | 54 | 89 | 129 | 173 | 272 | 382 |

The stretch at which `G` reaches the threshold:

| mu, MPa | flaw, mm | T0 = 50 J/m^2 | T0 = 100 J/m^2 |
|---|---|---|---|
| 0.38 | 0.05 | 1.73 | 2.16 |
| 0.38 | 0.1 | **1.48** | 1.73 |
| 0.38 | 0.2 | 1.32 | 1.48 |
| 0.45 | 0.05 | 1.66 | 2.03 |
| 0.45 | 0.1 | **1.43** | 1.66 |
| 0.45 | 0.2 | 1.29 | 1.43 |

Central estimate 1.43 to 1.48; range 1.3 to 1.7 over a factor of four in flaw size.

What this route leaves out: it is an infinite-life criterion. A specimen that sees tens of
cycles, not thousands, could go higher; that needs a crack-growth law for this material,
which was not found. The Ross flex result (more than 500,000 cycles, notched) says the
material is not unusually fatigue-sensitive but gives no number to use.

### Route 2: derating the break strain, single pull

    2.3 (strain at break) x 0.8 x 0.7 x 0.8 = 1.03      ->  stretch 2.0

| Factor | Value | For | Basis |
|---|---|---|---|
| Print orientation and layer bonding | 0.8 | the sheet warns of it, gives no number | assumption |
| Multiaxial state near the mounts | 0.7 | uniaxial test, constrained specimen | assumption |
| Scatter between parts | 0.8 | a typical value, not a guaranteed minimum | assumption |

A limit of 1.5 uses half of that derated strain (0.5 of 1.03). A second view of the same
margin: the nominal stress at 50% elongation, 0.4 MPa, is 8% of the tensile strength.

### Verdict

Both routes support **1.5** for a specimen that is loaded repeatedly: the first puts the
no-growth stretch at 1.43 to 1.48 for a one-layer flaw, the second puts a single-pull
ceiling near 2.0. Keep 1.5.

## Peel and shear limits on the bonded faces

Four routes. A and D bound what the rubber and the bond line can carry; B and C bound what
the adhesive can carry.

### Route A (peel only): cavitation behind the bonded face

Close to a bonded face a nearly incompressible rubber cannot contract sideways, so a normal
traction pulling on the face appears in the rubber as hydrostatic tension of about the same
size. Gent's criterion:

    p_c = 5 E / 6 = 5 x 1.31 / 6 = 1.09 MPa        (model modulus)
    p_c = 2.5 mu  = 2.5 x 0.38  = 0.95 MPa        (data sheet modulus at 50%)

With a safety factor of 1.5 to 2 (assumption): **0.55 to 0.73 MPa** (0.48 to 0.63 MPa with
the data sheet modulus).

### Route B: the adhesive tears cohesively

A bond cannot carry more than the adhesive itself.

    allowable = bulk tensile strength x 0.4 (repeated loading) x 0.8 (hand-made bond)

| Adhesive | Bulk strength | Allowable |
|---|---|---|
| DOWSIL 734 | 1.5 MPa | **0.48 MPa** |
| Sil-Poxy | 5.17 MPa | 1.65 MPa (not limiting) |

### Route C: the adhesive lets go of the fixture

    allowable = primed lap shear x 0.4 x 0.8 = (1.75 to 2.28) x 0.32 = 0.56 to 0.73 MPa
    unprimed: 0.17 MPa static, before any factor

The unprimed figure is below the 0.56 to 0.58 MPa the plain bar already applies under its
best trajectory: **without primer the bond is estimated to fail.**

### Route D: a bond-line flaw does not grow

A flat flaw of half-length `a` between a rigid fixture and the rubber, under remote traction
`sigma`, has about half the energy release rate of the same crack in a homogeneous body
(only one side stores energy):

    G = pi sigma^2 a / (2 E'),      E' = E / (1 - nu^2) = 1.31 / (1 - 0.45^2) = 1.64 MPa
    sigma = sqrt(2 E' T0 / (pi a))

With T0 = 50 J/m^2:

    a = 0.1 mm:  sigma = sqrt(2 x 1.64e6 x 50 / (pi x 1e-4)) = 0.72 MPa
    a = 0.2 mm:  sigma = 0.51 MPa

This uses the rubber's fatigue threshold for the interface, which assumes the bond is as
tough as the rubber: true at best for a primed bond that fails cohesively.

### The two factors used in B and C

| Factor | Value | Basis |
|---|---|---|
| Repeated loading | 0.4 | **assumption.** No fatigue data for silicone adhesive joints was found. Reviews say adhesive joints can fail at a small fraction of static strength under cyclic load and have no true endurance limit. |
| Hand-made bond (voids, thickness, cure) | 0.8 | assumption |

### Collected

| Route | Limit, MPa | Applies to |
|---|---|---|
| A, cavitation, safety factor 1.5 to 2 | 0.55 to 0.73 | peel |
| B, DOWSIL 734 cohesive | 0.48 | peel and shear |
| C, primed bond to metal | 0.56 to 0.73 | peel and shear |
| D, bond-line flaw 0.1 to 0.2 mm | 0.51 to 0.72 | peel and shear (the shear case taken as the same size) |

**Estimate: 0.60 MPa for both, range 0.5 to 0.7.** With DOWSIL 734 as the adhesive, route B
governs and the limit is nearer 0.5 MPa.

## What none of this covers

- **The rim of the bonded face.** The traction there is singular in the model and
  concentrated in reality. The 5 mm average does not see it, and a debond would start there.
  A fillet of adhesive around the rim is the usual remedy; its effect is not estimated.
- **The number of cycles.** Routes 1 and D are no-growth criteria and the 0.4 factor is for
  many cycles. If a specimen is used for a few dozen runs these are conservative.
- **Rate and hold time.** The data sheet values are at 500 mm/min; the specimen is loaded
  more slowly and may be held. Silicone is weaker under sustained load; not estimated.
- **Print orientation**, beyond the 0.8 factor in route 2.
- **Sil-Poxy or any other adhesive on the actual fixture material.** No data found.

## What adopting 0.60 MPa would do to the designs on record

Figures from `docs/thrust5-progress.md` (six 1.8 mm meshes each).

| Design | Peel on record | Against 0.60 MPa |
|---|---|---|
| Bar under its best trajectory | 0.56 to 0.58 MPa | inside |
| Primary candidate (free-form deformation, joint) | 0.615 to 0.641 MPa | up to 7% over |

Bringing the candidate inside by scaling its trajectory: tractions scale about linearly with
the trajectory, so the scale is 0.60 / 0.641 = 0.936. The Fisher information of two
parameters scales as the fourth power of that, so log det changes by about
4 ln(0.936) = **-0.26**. The gain over the bar would fall from +0.89 to about +0.6. This is
an estimate from linear scaling, not a run; the bar's best trajectory would also have to be
found again under the lower limit before the comparison is fair.

## What would replace this estimate

1. **Bond pull test**: 20 x 20 mm printed Silicone 40A blocks bonded to the fixture material
   with the adhesive and primer the rig uses, pulled to failure in tension and in shear,
   five each. This replaces routes B and C and the 0.8 factor.
2. **The same, cycled** at 0.5, 0.6 and 0.7 MPa for the number of cycles a specimen is
   expected to see. This replaces the 0.4 factor.
3. **Printed tensile bars in the specimen's print orientation**, to failure and cycled to
   stretch 1.5. This replaces route 2's factors and tests route 1.

## Decisions taken after this estimate

Recorded 2026-12-25. Both are the user's, from experience with the rig; neither is a result
of the calculation above.

| Limit | This estimate | Now in the code (`constraints.LIMITS`) | Basis |
|---|---|---|---|
| Stretch, pointwise and 5 mm average | 1.5 for repeated loading; about 2.0 for one pull | 2.5 | fewer than ten load cycles per specimen |
| Peel and shear on a bonded face | 0.60 MPa (0.5 to 0.7) | none: the bond is treated as rigid | the glued joint (Gorilla glue) has held at loads well above those modelled |

What the estimate still says about each:

- **Bond.** Routes A to D assumed a primed silicone adhesive and many cycles. The observation
  that the joint holds overrides them for this rig; it was not quantified here (no load at
  which it held is on record). Route A, cavitation in the silicone behind the bonded face
  (5E/6, about 1.1 MPa before derating), is a property of the specimen and not of the glue.
  The designs made since read a peel of 0.58 to 0.70 MPa, below it.
- **Stretch.** Route 2 gives about 2.0 for a single pull (break at 3.3, derated); Route 1's
  flaw-growth argument weakens with fewer than ten cycles but does not vanish, since a print
  flaw of 0.1 mm starts to grow above about 1.45. 2.5 is 65% of the way from rest to the data
  sheet's break stretch, with no allowance for print flaws or for the stress concentration
  at the mount edge. This is the reservation stated to the user when the limit was set.
- **Model validity.** The simulation's stiffness is constant (mu = 0.45 MPa). The data sheet
  implies 0.38, 0.57 and 0.90 MPa at stretches of 1.5, 2.0 and 2.5. Above about 1.5 the
  simulated forces are low, by up to a factor of two at 2.5, so a design that relies on the
  higher limit may exceed the sensor's force limits on the rig where the simulation says it
  does not.

What the designs did with the new limits (README, "A rigid bond and a stretch limit of
2.5"): the averaged stretch stayed at 1.46 to 1.49; pointwise stretch reached 1.96 to 2.31
on about half the meshes and 1.51 to 1.55 on the rest; the limit that bound was the Fy force.

## Sources

- Formlabs, Silicone 40A Resin technical data sheet:
  https://cdn.shopify.com/s/files/1/0603/6609/files/2301817-TDS-ENUS-0.pdf
- Formlabs, Using Silicone 40A Resin: https://formlabs.com/support/Using-Silicone-40A-Resin/
- Formlabs, Silicone 40A Resin product page: https://formlabs.com/products/silicone-40a-resin/
- Dow, DOWSIL 734 Flowable Sealant technical data sheet:
  https://www.aircraftspruce.ca/catalog/pdf/734TDS.pdf
- Smooth-On, Sil-Poxy technical bulletin:
  https://sialart.com/img/product/description/SIL_POXY_ANG.pdf
- NuSil lap-shear data with and without primer, in "Meeting Silicone Adhesion Challenges
  with Primers": https://www.mddionline.com/materials/meeting-silicone-adhesion-challenges-with-primers
- Fatigue threshold of elastomers (about 50 J/m^2): https://suo.seas.harvard.edu/resource/418pdf
- The Gent and Lindley cavitation criterion and its later critique:
  https://arxiv.org/html/2312.14797v1
- Not fetched, quoted from memory: Rivlin and Thomas (1953) and Lake (1970) for the edge-crack
  relation; Gent (1958) for hardness against modulus.
