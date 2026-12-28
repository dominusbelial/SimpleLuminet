# SimpleLuminet

## V4 — A Schwarzschild black hole in ink

[SimpleLuminetV4.py](SimpleLuminetV4.py) traces light backwards to a thin, opaque accretion disc. The view is 10° above the plane, with the approaching gas on the left. Light from the far side bends over the hole to form the bright arch. Look inside the dark gap for a much finer dotted arc. This is the visible part of the secondary image.

![Wide disc drawn in warm stipples on synthetic paper](luminet_v4_plate.png)

[White ink on black](luminet_v4_final.png) · [Smooth flux](luminet_v4_flux.png) · [Radius and redshift contours](luminet_v4_contours.png)

### What the foreground hides

The default frame covers 76.8 × 38.1 M, matching the proportions of Luminet’s 1979 plate. The disc extends to 180 M, well past the frame. A ray aimed below the hole meets the near side before it can reach the underside on its second crossing.

Use `--compact-disc` to see what happens when the disc ends at 30 M. The camera now fits the whole disc. Some rays miss the near rim and reach the disc on their second crossing, revealing the crescent below.

![Compact disc showing the exposed secondary crescent](luminet_v4_compact.png)

### Run

V4 uses NumPy, Matplotlib and Pillow (installed with Matplotlib). From the repository root, run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python SimpleLuminetV4.py --preview
.venv/bin/python SimpleLuminetV4.py
.venv/bin/python SimpleLuminetV4.py --compact-disc
.venv/bin/python -m unittest discover -s tests -v
```

The default command writes the white-on-black, aged plate, flux and contour PNGs. The compact command writes only `luminet_v4_compact.png`. Preview replaces the corresponding files with 1328-pixel-wide ink renders using 22,000 dots and, for the wide view, a coarser contour mesh. Explicit options override the defaults. The full wide render is equivalent to

```bash
.venv/bin/python SimpleLuminetV4.py --inclination 80 --outer-radius 180 \
    --size 3984 --dots 86000 --irregularity 0.6 --seed 1979
```

Inclination is measured in degrees from the disc normal, from 0 (face-on) up to but excluding 90. The outer radius must exceed 6 M. In the wide view the camera stays fixed as the disc changes. The contour plots show emission radii through 30 M and account for obscuration by the entire disc.

### Light paths and visibility

Use $G=c=1$ and measure lengths in black hole masses $M$. In the plane of each null geodesic, let $u=1/r$ and let $\psi$ increase from the observer at infinity. With impact parameter $b$, the radial first integral and its derivative give

$$
(u')^2=b^{-2}-u^2+2u^3, \qquad u''+u=3u^2, \qquad u(0)=0, \quad u'(0)=1/b.
$$

The double root at $u=1/3$ gives the critical impact parameter $3\sqrt{3}$. V4 integrates with fourth-order Runge–Kutta and interpolates $u$ across angle and impact parameter. It never paints a ring at the critical radius.

On the sky $x=b\sin\alpha$ points right and $y=b\cos\alpha$ points up. The ray's direction from the centre has vertical component $\cos i\cos\psi+(y/b)\sin i\sin\psi$. Its first two zeros occur at

$$
\psi_1=\operatorname{atan2}(b\cos i,-y\sin i), \qquad \psi_2=\psi_1+\pi.
$$

The first crossing with $6\le r\le R_{\rm out}$ wins. A ray that passes through the central opening or outside the rim can still reach the disc at the second crossing. Capture and escape end the ray. Higher orders are omitted.

### Flux and redshift

For circular geodesics, $\Omega=r^{-3/2}$, $L=r/\sqrt{r-3}$ and $E-\Omega L=\sqrt{1-3/r}$. The zero-torque Page–Thorne integral from the innermost stable circular orbit is

$$
I(r)=\int_6^r (E-\Omega L)\frac{dL}{dr'}\,dr'
=\int_{\sqrt6}^{\sqrt r}\left(1-\frac{3}{s^2-3}\right)ds.
$$

Writing $s=\sqrt r$, $a=\sqrt6$, $q=\sqrt3$, the emitted flux per face for $r\ge6$ is

$$
F(r)\propto\frac{-\Omega' I(r)}{r(E-\Omega L)^2}
\propto\frac{s-a+\tfrac{q}{2}\ln\left[\frac{(s+q)(a-q)}{(s-q)(a+q)}\right]}{(r-3)r^{5/2}}.
$$

The flux vanishes inside 6 M. The photon's axial angular momentum per unit energy is $-x\sin i$. Contracting its momentum with the orbiting emitter's four-velocity gives

$$
1+z=\frac{1+x\sin i\,r^{-3/2}}{\sqrt{1-3/r}},\qquad F_{\rm obs}=\frac{F(r)}{(1+z)^4}.
$$

Three powers follow from the invariance of $I_\nu/\nu^3$. Integrating over observed frequency supplies the fourth, assuming isotropic emission.

For a soft finite rim the renderer multiplies the flux by $t^2(3-2t)$, where $t=(R_{\rm out}-r)/[0.35(R_{\rm out}-6)]$ is clipped to $[0,1]$. The disc remains opaque through the taper. At the default inclination and radius, every direct hit in the frame lies inside the start of the taper.

### From flux to ink

The smooth flux PNG uses the square root of peak-normalized flux. The stipples follow one steeper drawing curve. At 12%, 50% and 100% of peak flux, the nominal ink area is 24%, 125% and 480% of the local area. Marks overlap to fill the bright wedge and separate into isolated dots toward the edges.

On the wide plate, `HALO_NIB = 0.75` scales the pen radius for visible secondary rays. This deliberately uses less ink than the curve calls for, leaving gaps along the fine arc. The compact view uses the regular nib throughout. Neither drawing choice changes the computed flux.

The sampler groups nearby pixels, draws a point from each interval of accumulated ink and gently separates close pairs. `--irregularity` runs from 0 to 1 and varies interval weights, spacing and the size and shape of each pen mark. More dots at fixed width give a finer nib. The same seed gives the same file on the same computer. Another processor may round differently and move single dots; the light they add up to stays the same. The aged print uses the same marks with slight diffusion, a warm palette and seeded paper grain. Rendering needs no reference files.

## Earlier experiments

V1 through V3.6 are artistic particle models. Their displacement and brightness rules do not solve the light paths or the relativistic transfer equation. The scripts and images are preserved for comparison.

### V1 — Continuous scatter

[SimpleLuminet.py](SimpleLuminet.py) draws particles against a dark background.

![V1 output](luminet_style_blackhole.png)

### V2.1 — Ordered dithering

[SimpleLuminetV2_1.py](SimpleLuminetV2_1.py) uses SciPy to smooth a particle histogram, applies a repeating threshold pattern and imitates printer jitter and banding. The printer effect was a stylistic choice for this version.

![V2.1 output](luminet_v2_1_final.png)

## Historical reference

Jean-Pierre Luminet, “Image of a spherical black hole with thin accretion disk,” *Astronomy & Astrophysics* **75**, 228 (1979). Luminet used an IBM 7040 for the calculations and placed the dots by hand in ink. The published image was not line-printer output.

## License

[GNU General Public License, version 3](LICENSE)
