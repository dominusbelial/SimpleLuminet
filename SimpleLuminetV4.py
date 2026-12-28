"""Schwarzschild thin-disc ray tracing and ink stippling (lengths in M)."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter

ISCO = 6.0
B_CRIT = 3 * np.sqrt(3)
OUTER = 180.0
COMPACT = 30.0
IRREGULARITY = .6
HALO_NIB = .75  # Wide plate only. Use less ink on secondary rays, without changing flux.


def step(u, v, h):
    """RK4 for u = 1/r, v = du/dpsi along a backwards null ray."""
    def acceleration(s):
        return s * (3*s - 1)

    a = acceleration(u)
    b = acceleration(u + h*v/2)
    c = acceleration(u + h*v/2 + h*h*a/4)
    d = acceleration(u + h*v + h*h*b/2)
    return (u + h*v + h*h*(a + b + c)/6,
            v + h*(a + 2*b + 2*c + d)/6)


def cubic(t, a, b, c, d):
    """Lagrange interpolant at t in [0,1] with knots -1,0,1,2."""
    return b + t*(c-b + (t-1)*((c-2*b+a)/2 + (t+1)*(d-3*c+3*b-a)/6))


class Rays:
    """Reuse orbits by spherical symmetry. Tabulate u(b, psi), not singular r."""
    n = 16384
    steps = 256
    h = np.pi/steps

    def __init__(self):
        # Uniform in b/(6+b) to resolve the critical region with a bounded table.
        j = np.arange(self.n+2)
        u = np.zeros_like(j, dtype=float)
        v = (self.n-j) / (6*np.maximum(j, 1))
        self.table = np.empty((2*self.steps+4, len(j)))
        self.table[0] = step(u, v, -self.h)[0]
        for k, row in enumerate(self.table[1:]):
            row[:] = u
            # Extend slightly past infinity / the horizon for interpolation,
            # retaining at least the two knots needed near psi = 0.
            active = (k < 2) | ((u < 0.55) & (u > -0.02))
            u1, v1 = step(u, v, self.h)
            u, v = np.where(active, u1, u), np.where(active, v1, 0)

    def inverse_radius(self, impact, psi):
        """Interpolate across impact parameters and polar angles in each ray plane."""
        x = np.maximum(self.n * impact/(6+impact), 1)
        y = np.asarray(psi)/self.h
        j, i = x.astype(int), y.astype(int)

        def row(k):
            return cubic(x-j, *(self.table[i+k, j+l] for l in (-1, 0, 1, 2)))

        return cubic(y-i, *(row(k) for k in range(4)))

    def crossing(self, impact, psi):
        """Radius at a plane crossing, or NaN after capture/escape."""
        u = self.inverse_radius(impact, psi)
        return np.divide(1, u, out=np.full_like(u, np.nan),
                         where=(u > 0) & (u < 0.5) & (impact > 0))

    def trace(self, x, y, inclination, outer):
        """Visible radii at the first two equator crossings. x right, y up."""
        b = np.hypot(x, y)
        psi = angle(b, y, inclination)
        direct = self.crossing(b, psi)
        second = self.crossing(b, psi + np.pi)
        valid = (direct >= ISCO) & (direct <= outer)
        ghost = ~valid & (second >= ISCO) & (second <= outer)
        return np.where(valid, direct, np.nan), np.where(ghost, second, np.nan)


def angle(b, y, inclination):
    """First zero of cos(i) cos(psi) + y/b sin(i) sin(psi)."""
    inc = np.deg2rad(inclination)
    return np.arctan2(b*np.cos(inc), -y*np.sin(inc))


def emitted(r):
    """Page-Thorne flux per face up to a constant, with zero stress at ISCO."""
    s, a, q = np.sqrt(np.maximum(r, ISCO)), np.sqrt(ISCO), np.sqrt(3)
    # log1p reduces cancellation near the inner edge.
    integral = s-a + q/2 * np.log1p(-2*q*(s-a) / ((s-q)*(a+q)))
    return np.maximum(0, integral) / ((s*s-3)*s**5)


def redshift(r, x, inclination):
    return (1 + x*np.sin(np.deg2rad(inclination))*r**-1.5) / np.sqrt(1-3/r) - 1


def extent(outer):
    # Even a photon emitted tangentially at the rim fits inside this frame.
    return 1.07 * outer / np.sqrt(1-2/outer)


def plate_grid(size):
    """Pixel centres in the measured field of view. Rows run upwards."""
    scale = size / 1328
    x = ((np.arange(size)+.5)/scale - 665) / 17.3
    y = ((np.arange(round(659*scale))+.5)/scale - 322) / 17.3
    return x, y


def flux_map(rays, size, inclination, outer, plate=False):
    if plate:
        x, y = plate_grid(size)
    else:
        x = y = (np.arange(size) - (size-1)/2) * (2*extent(outer)/size)
    flux = np.zeros((len(y), size))
    for start in range(0, len(y), 64):
        rows = slice(start, start+64)
        first, second = rays.trace(x, y[rows, None], inclination, outer)
        r = np.fmin(first, second)
        taper = np.clip((outer-r) / (0.35*(outer-ISCO)), 0, 1)
        flux[rows] = np.nan_to_num(emitted(r) * taper**2 * (3-2*taper)
                                   / (1 + redshift(r, x, inclination))**4)
    # Trim only empty rows, keeping similar margins on all four sides.
    live = np.flatnonzero(flux.any(axis=1))
    if not live.size:
        raise ValueError("Disc unresolved. Increase --size or adjust --outer-radius.")
    if plate:
        return flux
    pad = round(0.035*size)
    return flux[max(0, live[0]-pad):live[-1]+pad+1].copy()


def density_map(flux):
    """Drawing curve. Allow extra ink in highlights so that dots coalesce."""
    return np.interp(flux/flux.max(),
                     [0, .003, .02, .06, .12, .3, .5, .6, 1],
                     [0, .009, .047, .08, .24, .53, 1.25, 1.8, 4.8])


def save(name, field, seed=None):
    image = Image.fromarray(np.rint(255*field[::-1]).astype(np.uint8))
    if seed is not None:
        # Slight diffusion of the same ink mask on paper.
        ink = np.asarray(image.filter(ImageFilter.GaussianBlur(.8)), dtype=np.float32)
        # Synthetic paper grain. Palette indices encode a single warm tonal ramp.
        rng = np.random.default_rng([seed, 2])
        h, w = field.shape
        grain = rng.standard_normal(field.shape, dtype=np.float32)*3
        for step, strength in [(3, 7), (12, 3), (48, 1.5)]:
            noise = rng.standard_normal((h//step+1, w//step+1), dtype=np.float32)
            grain += strength*np.asarray(Image.fromarray(noise).resize((w, h), Image.Resampling.BILINEAR))
        tone = np.rint(25 + (155/255)*ink + grain).clip(0, 205).astype(np.uint8)
        image = Image.fromarray(tone)
        t = (np.arange(206)[:, None]-25)/155
        palette = np.rint([83, 84, 79] + t*[160, 150, 138]).clip(0, 255)
        image.putpalette(palette.astype(np.uint8).tobytes())
    image.save('luminet_v4_' + name + '.png')


def stipple(density, count, seed, irregularity=IRREGULARITY):
    """Stratify the mass in spatial order, then push close pairs apart."""
    rng = np.random.default_rng(seed)
    y, x = np.nonzero(density)
    # Interleave coordinate bits (Morton order) for local mass sampling.
    # Jitter only the sort keys so square boundaries leave no periodic imprint.
    coords = np.arange(max(density.shape))
    spread = sum(((coords >> k) & 1) << (2*k) for k in range(len(coords).bit_length()))
    def key(axis):
        return spread[np.clip(axis + rng.integers(-4, 5, len(axis)), 0, len(coords)-1)]

    order = np.argsort(key(x) + 2*key(y))
    cdf = density[y, x][order].cumsum()
    mass = cdf[-1]/count
    # Vary the mass per stratum to allow small groups and gaps.
    weights = 1 + irregularity*rng.uniform(-1, 1, count)
    samples = weights.cumsum() - weights*rng.random(count)
    index = order[np.searchsorted(cdf, samples*(cdf[-1]/weights.sum()))]
    p = x[index] + rng.random(count) + 1j*(y[index] + rng.random(count))
    spacing = np.sqrt(mass / density[y[index], x[index]])
    # Each sweep sees a different subset of neighbours. Rotate narrow
    # strips, sort points along each and check a few successors.
    width = 3*np.median(spacing)
    spacing *= 1.02 - irregularity*rng.uniform(0, .75, count)
    for rotation in rng.random(8)*np.pi:
        q = p * np.exp(1j * rotation)
        ids = np.lexsort((q.real, np.floor(q.imag/width)))
        points, scale = p[ids], spacing[ids]
        move = np.zeros_like(p)
        for k in range(1, 8):
            d = points[k:] - points[:-k]
            want = np.minimum(scale[k:], scale[:-k])
            push = 0.30*d*np.maximum(0, want/np.abs(d)-1)
            move[k:] += push
            move[:-k] -= push
        trial = points + move
        inside = (trial.real >= 0) & (trial.real < density.shape[1])
        inside &= (trial.imag >= 0) & (trial.imag < density.shape[0])
        trial = np.where(inside, trial, points)
        valid = density[trial.imag.astype(int), trial.real.astype(int)] > 0
        p[ids] = np.where(valid, trial, points)
    return p, mass


def halo_dots(rays, size, inclination, outer, points):
    """Check the visible crossing at each final dot's pixel on the wide plate."""
    x, y = plate_grid(size)
    _, second = rays.trace(x[points.real.astype(int)], y[points.imag.astype(int)],
                           inclination, outer)
    return np.isfinite(second)


def ink(shape, points, mass, seed, irregularity=IRREGULARITY, halo=None):
    """Antialiased elliptical pen marks with random size and direction."""
    rng = np.random.default_rng([seed, 1])
    radius = np.sqrt(max(.25, mass/np.pi - 1/12))
    size = radius * (1 + irregularity*rng.uniform(-.48, .48, len(points)))
    if halo is not None:
        size[halo] *= HALO_NIB
    stretch = 1 + irregularity*rng.uniform(0, .65, len(points))
    rotate = np.exp(1j*rng.uniform(0, np.pi, len(points)))
    pad = int(np.ceil(((size+.5)*stretch).max()))
    image = np.zeros((shape[0]+2*pad, shape[1]+2*pad), dtype=np.float32)
    x, y = points.real.astype(int), points.imag.astype(int)
    for j in range(-pad, pad+1):
        for i in range(-pad, pad+1):
            z = (x+i+.5 + 1j*(y+j+.5) - points)*rotate
            distance = np.hypot(z.real*stretch, z.imag/stretch)
            np.add.at(image, (pad+y+j, pad+x+i), np.maximum(0, size+.5-distance))
    image *= min(1, mass/(np.pi/3))
    return image[pad:-pad, pad:-pad].clip(max=1)


def contours(rays, inclination, limit, preview):
    outer = min(COMPACT, limit)
    # Invert the same orbits on a polar mesh in source radius and sky angle.
    # Cartesian marching squares can skip the very narrow upper secondary.
    a = np.linspace(0, 2*np.pi, 721 if preview else 1441)
    r = np.geomspace(ISCO, outer, 48 if preview else 96)[:, None]
    fig, (top, bottom) = plt.subplots(2, figsize=(12, 8 + 12*np.cos(np.deg2rad(inclination))),
                                      constrained_layout=True)
    top.set_title('Emission radius  r / M', loc='left', weight='bold')
    bottom.set_title('Redshift  z', loc='left', weight='bold')
    for order, color in enumerate(('#293745', '#007e89')):
        psi = angle(1, np.cos(a), inclination) + order*np.pi
        lo, hi = 0., extent(outer)
        for _ in range(25):
            b = (lo+hi)/2
            small = rays.inverse_radius(b, psi) > 1/r
            lo, hi = np.where(small, b, lo), np.where(small, hi, b)
        x, y = b*np.sin(a), b*np.cos(a)
        if order == 0:
            hidden = np.zeros_like(x, dtype=bool)
            ymin, ymax = y.min(), y.max()
        else:
            foreground = rays.crossing(b, psi-np.pi)
            hidden = (foreground >= ISCO) & (foreground <= limit)
            ymin = min(ymin, y[~hidden].min(initial=0))
        radius = np.where(hidden, np.nan, r)
        levels = [v for v in (8, 10, 12, 15, 20, 25) if v < outer-1]
        if levels:
            lines = top.contour(x, y, radius, levels, colors=color, linewidths=1)
            # Label only on broad arcs. The default upper ghost is <0.1 M wide.
            for k, level in enumerate(levels):
                j = (len(a)-1)//2 if order else (len(a)-1)//(7+k)
                if order and (level in (8, 12, 20) or b[-1, j]-b[0, j] < .1*outer):
                    continue
                i = np.argmin(abs(r[:, 0]-level))
                if not hidden[i, j]:
                    top.clabel(lines, [level], fmt='%g', fontsize=9, inline_spacing=3,
                               manual=[(x[i, j], y[i, j])])
        for j in (0, -1):
            for ax in (top, bottom):
                ax.plot(x[j], np.where(hidden[j], np.nan, y[j]), c=color, lw=1.4)
        z = redshift(radius, x, inclination)
        for levels, hue in [([-.2, -.1], '#1169b4'), ([0], '#293745'),
                            ([.1, .2, .3, .4, .6, .8], '#b34125')]:
            lines = bottom.contour(x, y, z, levels, colors=hue, linewidths=1,
                                   linestyles='solid')
            if not order:
                # One label per level, away from the crowded near side.
                for level in levels:
                    if z.min() < level < z.max():
                        target = (np.sign(level)*outer*.52, outer*.36)
                        if level == .1:
                            target = (0, outer*.4)
                        elif level > .3:
                            target = (outer*.55, outer*(.8-level)*.65)
                        bottom.clabel(lines, [level], fmt='%g', fontsize=9,
                                      inline_spacing=3, manual=[target])
    for ax in (top, bottom):
        ax.use_sticky_edges = False
        ax.margins(x=.03)
        pad = .08*(ymax-ymin)
        ax.set_ylim(ymin-pad, ymax+pad)
        ax.set(aspect='equal', ylabel='y / M', xlabel='x / M')
        ax.spines[['right', 'top']].set_visible(False)
        ax.grid(color='#e6e9ec', linewidth=.5)
        ax.set_axisbelow(True)
        ax.tick_params(colors='#435565')
    top.set_title(f'Direct (slate)    Secondary (teal)      {ISCO:g} ≤ r/M ≤ {outer:g}      rim {limit:g} M      i = {inclination:g}°',
                  loc='right', fontsize=10)
    bottom.set_title('Blueshift (blue)    Zero (slate)    Redshift (red)', loc='right', fontsize=10)
    fig.savefig('luminet_v4_contours.png', dpi=110 if preview else 200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inclination', type=float, default=80., help='degrees from pole [0, 90)')
    parser.add_argument('--outer-radius', type=float, help='disc edge in M (180, compact 30)')
    parser.add_argument('--compact-disc', action='store_true', help='fit the whole disc and save compact PNG')
    parser.add_argument('--size', type=int, help='width in pixels (3984, preview 1328)')
    parser.add_argument('--dots', type=int, help='number of stipples (86000, preview 22000)')
    parser.add_argument('--irregularity', type=float, default=IRREGULARITY, help='pen and spacing variation [0, 1]')
    parser.add_argument('--seed', type=int, default=1979)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    size = args.size if args.size is not None else (1328 if args.preview else 3984)
    count = args.dots if args.dots is not None else (22000 if args.preview else 86000)
    outer = args.outer_radius
    if outer is None:
        outer = COMPACT if args.compact_disc else OUTER
    if not 0 <= args.inclination < 90 or not ISCO < outer < np.inf:
        parser.error('need 0 ≤ inclination < 90 and outer radius > 6')
    if size < 3 or count < 1 or args.seed < 0 or not 0 <= args.irregularity <= 1:
        parser.error('need size ≥ 3, dots ≥ 1, seed ≥ 0 and irregularity in [0, 1]')
    rays = Rays()
    flux = flux_map(rays, size, args.inclination, outer, plate=not args.compact_disc)
    density = density_map(flux)
    points, mass = stipple(density, count, args.seed, args.irregularity)
    halo = None if args.compact_disc else halo_dots(rays, size, args.inclination, outer, points)
    field = ink(density.shape, points, mass, args.seed, args.irregularity, halo)
    if args.compact_disc:
        save('compact', field)
    else:
        save('final', field)
        save('plate', field, args.seed)
        save('flux', np.sqrt(flux/flux.max()))
        contours(rays, args.inclination, outer, args.preview)
    print(f'{size} × {len(flux)}, {count} dots, nominal diameter {2*np.sqrt(mass/np.pi):.2f} px')


if __name__ == '__main__':
    main()
