"""Numerical checks for SimpleLuminetV4. Run with unittest discover -s tests."""
import unittest

import numpy as np

import SimpleLuminetV4 as v4


def escapes(b):
    u, v = 0., 1/b
    for _ in range(4000):
        u, v = v4.step(u, v, v4.Rays.h)
        if u < 0 or u >= .5:
            return u < 0
    raise AssertionError("Undecided orbit")


def deflection(b):
    u, v, h = 0., 1/b, v4.Rays.h
    for k in range(512):
        old, slope = u, v
        u, v = v4.step(u, v, h)
        if u < 0:
            lo, hi = 0., h
            for _ in range(40):
                t = (lo+hi)/2
                if v4.step(old, slope, t)[0] > 0:
                    lo = t
                else:
                    hi = t
            return k*h + t - np.pi
    raise AssertionError("Ray did not escape")


# Independent orbit calculation from the first integral, t = b/r.
# The quadrature nodes span [0,1]. Invert elapsed angle by bisection.
nodes, weights = np.polynomial.legendre.leggauss(48)
nodes, weights = (nodes+1)/2, weights/2


def reference_crossing(b, psi):
    if b < np.sqrt(27):
        def angle(t):
            x = t*nodes
            return t*np.sum(weights/np.sqrt(1-x*x+2*x**3/b))
        lo, hi = 0., b/6
        if psi > angle(hi):
            return np.nan  # Already inside the ISCO and falling in.
        target = psi
    else:
        # First positive root of 1-t^2+2t^3/b. Set t = root*(1-s^2)
        # to cancel the square-root singularity at closest approach.
        lo, hi = 1., np.sqrt(3)
        for _ in range(55):
            t = (lo+hi)/2
            if 1-t*t+2*t**3/b > 0:
                lo = t
            else:
                hi = t
        root = (lo+hi)/2

        def angle(s):
            q = (s*nodes)**2
            p = root**2*(2-q) - (root**2-1)*(3-3*q+q*q)
            return 2*root*s*np.sum(weights/np.sqrt(p))

        lo, hi = 0., 1.
        target = abs(psi-angle(1.))
        if target >= angle(1.):
            return np.nan
    for _ in range(45):
        m = (lo+hi)/2
        if angle(m) < target:
            lo = m
        else:
            hi = m
    return b/m if b < np.sqrt(27) else b/(root*(1-m*m))


def density_errors(density, points, mass, tile):
    """Counts per tile divided by the count expected for solid white."""
    y, x = points.imag.astype(int), points.real.astype(int)
    observed = np.zeros_like(density)
    np.add.at(observed, (y, x), mass)

    def bins(field):
        h, w = field.shape
        padded = np.pad(field, ((0, -h % tile), (0, -w % tile)))
        return padded.reshape(len(padded)//tile, tile, -1, tile).mean((1, 3)).ravel()

    a, b = bins(density), bins(observed)
    active = (a+b) > 0
    return np.corrcoef(a[active], b[active])[0, 1], np.max(abs(a-b))


def peak_power(density, points, mass):
    """Subtract expected counts, so the FFT measures the dot pattern alone."""
    residual = -density/mass
    np.add.at(residual, (points.imag.astype(int), points.real.astype(int)), 1)
    return np.abs(np.fft.rfft2(residual)).max()**2 / len(points)


class TestV4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rays = v4.Rays()

    def test_capture(self):
        lo, hi = 4., 6.
        for _ in range(40):
            b = (lo+hi)/2
            if escapes(b):
                hi = b
            else:
                lo = b
        error = abs(b/v4.B_CRIT-1)
        print(f'Capture threshold {b:.13g}, relative error {error:.4g}')
        self.assertLess(error, 1e-6)

    def test_weak_field(self):
        b = 10000.
        d = deflection(b)
        print(f'Bending {d:.12g} rad, relative difference {abs(d*b/4-1):.5g}')
        self.assertLess(abs(d*b/4-1), 4e-4)

    def test_face_on(self):
        theta = np.linspace(0, 2*np.pi, 721)
        b = np.array([5.5, 5.7, 5.9, 7.5, 12, 21, 30])[:, None]
        first, second = self.rays.trace(b*np.cos(theta), b*np.sin(theta), 0., 30.)
        spread = np.max(np.ptp(np.fmin(first, second), axis=1))
        f = v4.flux_map(self.rays, 513, 0., 30.)
        asymmetry = np.max(abs(f-np.rot90(f)))/f.max()
        print(f'Face-on radius range {spread:.4g} M, rotation residual {asymmetry:.4g}')
        self.assertLess(spread, 1e-10)
        self.assertLess(asymmetry, 1e-13)

    def test_emission(self):
        # Integrate (E - Omega L) dL/dr directly in r.
        r = np.linspace(6.01, 80, 512)
        t = 6 + (r[:, None]-6)*nodes
        integrand = np.sqrt(1-3/t)*(t-6)/(2*(t-3)**1.5)
        integral = (r-6)*np.sum(weights*integrand, axis=1)
        expected = integral/((r-3)*r**2.5)
        error = np.max(abs(v4.emitted(r)/expected-1))
        grid = np.linspace(6, 20, 140001)
        peak = grid[np.argmax(v4.emitted(grid))]
        print(f'Flux max relative error {error:.4g}, F(6)={v4.emitted(6)}, peak {peak:g} M')
        self.assertLess(error, 1e-10)
        self.assertEqual(v4.emitted(6), 0.)
        self.assertEqual(v4.emitted(4), 0.)
        self.assertAlmostEqual(peak, 9.55, delta=.01)

    def test_redshift(self):
        r = np.linspace(6, 30, 1000)
        z = v4.redshift(r, -r, 0.)
        error = np.max(abs(z-(1/np.sqrt(1-3/r)-1)))
        print(f'Face-on redshift max error {error:.4g}')
        self.assertEqual(error, 0.)
        self.assertLess(v4.redshift(10., -10., 80.), 0.)
        self.assertGreater(v4.redshift(10., 10., 80.), 0.)

    def test_crossings(self):
        rng = np.random.default_rng(1979)
        b = np.r_[rng.uniform(.5, 33, 1500), rng.uniform(5.2, 8, 500)]
        alpha = rng.uniform(0, 2*np.pi, len(b))
        x, y = b*np.sin(alpha), b*np.cos(alpha)
        # cot(psi) = -cos(alpha) tan(i), on the interval (0, pi).
        psi = np.pi/2 + np.arctan(np.cos(alpha)*np.tan(np.deg2rad(80.)))
        first, second = self.rays.trace(x, y, 80., 30.)
        for k, result in enumerate((first, second)):
            radii = np.array([reference_crossing(p, a+k*np.pi) for p, a in zip(b, psi)])
            valid = (radii >= 6) & (radii <= 30)
            if k:
                valid &= ~foreground
            else:
                foreground = valid.copy()
            np.testing.assert_array_equal(np.isfinite(result), valid)
            err = np.max(abs(radii[valid]-result[valid]))
            print(f'Order {k}: {sum(valid)} visible, max radius error {err:.6g} M')
            self.assertLess(err, 1e-5)

    def test_opacity(self):
        # Both crossings touch the disc here. Only the first may contribute.
        b = np.array([7.5])
        psi = np.deg2rad(10.)
        for a in (psi, psi+np.pi):
            self.assertTrue(6 < self.rays.crossing(b, a)[0] < 50)
        first, second = self.rays.trace(0., -b, 80., 50.)
        self.assertTrue(np.isfinite(first[0]) and np.isnan(second[0]))
        first, second = self.rays.trace(0., -b, 80., 30.)
        self.assertTrue(np.isnan(first[0]) and np.isfinite(second[0]))

    def test_wide_crossings(self):
        # Aim at wide radii, oversampling both sides of the rim. The independent
        # quadrature evaluates each resulting ray, including occulted crossings.
        rng = np.random.default_rng(1979)
        for order in (0, 1):
            alpha = rng.uniform(0, 2*np.pi, 800)
            psi = np.pi/2 + np.arctan(np.cos(alpha)*np.tan(np.deg2rad(80.))) + order*np.pi
            target = np.r_[rng.uniform(30, v4.OUTER, 500),
                           rng.uniform(v4.OUTER-1, v4.OUTER+1, 300)]
            lo, hi = 0., v4.extent(v4.OUTER+1)
            for _ in range(40):
                b = (lo+hi)/2
                small = self.rays.inverse_radius(b, psi) > 1/target
                lo, hi = np.where(small, b, lo), np.where(small, hi, b)
            ref = np.array([reference_crossing(x, y) for x, y in zip(b, psi)])
            result = self.rays.crossing(b, psi)
            inside = ref <= v4.OUTER
            np.testing.assert_array_equal(result <= v4.OUTER, inside)
            err = abs(ref-result)
            print(f'Order {order}: {inside.sum()} inside rim up to {ref[inside].max():.5f} M, '
                  f'max error {err[inside].max():.6g} M, including outside {err.max():.6g} M')
            self.assertLess(err.max(), 1e-5)
            self.assertGreater(ref[inside].max(), v4.OUTER-.1)

    def test_stipple(self):
        f = v4.flux_map(self.rays, 3984, 80., v4.OUTER, plate=True)
        self.assertEqual(f.shape, (1977, 3984))
        density = v4.density_map(f)
        p, mass = v4.stipple(density, 86000, 1979)
        self.assertEqual(len(p), 86000)
        np.testing.assert_array_equal(p, v4.stipple(density, 86000, 1979)[0])
        corr, dev = density_errors(density, p, mass, 48)
        print(f'Density correlation {corr:.6f}, max deviation {dev:.5f}')
        self.assertGreater(corr, .999)
        self.assertLess(dev, .1)
        peak = peak_power(density, p, mass)
        print(f'Disc residual peak power {peak:.3f}')
        self.assertLess(peak, 30)
        halo = v4.halo_dots(self.rays, 3984, 80., v4.OUTER, p)
        image = v4.ink(f.shape, p, mass, 1979, halo=halo)
        # Rows count up from the bottom. The core merges, the opening stays dark.
        self.assertGreater(image[930:1020, 1360:1540].mean(), .99)
        # Average over squares six scan pixels wide, dropping partial edge tiles.
        cells = image[:109*18, :221*18].reshape(109, 18, 221, 18).mean((1, 3))
        self.assertTrue(180 < (cells > .9).sum() < 220)
        self.assertTrue(600 < (cells > .5).sum() < 720)
        self.assertFalse(image[930:1170, 1870:2110].any())
        # The upper arc stays faint but carries ink in every ten-degree sector.
        y, x = np.ogrid[:330, -330:330]
        radius = np.hypot(x+.5, y+.5)/3
        angle = np.degrees(np.arctan2(x+.5, y+.5))
        arc = (radius >= 86) & (radius < 97) & (abs(angle) < 70)
        light = image[966:1296, 1665:2325][arc]
        self.assertTrue(.015 < light.mean() < .03)
        sectors, _ = np.histogram(angle[arc], 14, (-70, 70), weights=light)
        self.assertTrue((sectors > 0).all())
        for edge in (f[0], f[-1], f[:, 0], f[:, -1]):
            self.assertTrue((edge > 0).all())
        for edge in (image[:24], image[-24:], image[:, :24], image[:, -24:]):
            self.assertGreater(edge.mean(), .001)

    def test_compact_borders(self):
        f = v4.flux_map(self.rays, 3600, 80., v4.COMPACT)
        p, mass = v4.stipple(v4.density_map(f), 86000, 1979)
        image = v4.ink(f.shape, p, mass, 1979)
        for field in (f, image):
            self.assertFalse(field[:100].any() or field[-100:].any())
            self.assertFalse(field[:, :100].any() or field[:, -100:].any())
            self.assertTrue(field[150:250, 1600:2000].any())  # lower crescent

    def test_spacing_and_spectrum(self):
        # Isolate the point process from the disc's own spatial frequencies.
        density = np.ones((512, 512))
        p, mass = v4.stipple(density, 4096, 1979)
        distances = []
        for chunk in np.split(p, 32):
            d = np.abs(chunk[:, None]-p)
            distances.extend(np.partition(d, 1, axis=1)[:, 1]/np.sqrt(mass))
        peak = peak_power(density, p, mass)
        mean, spread = np.mean(distances), np.std(distances)
        print(f'Flat field spacing {mean:.4f} ± {spread:.4f}, peak power {peak:.3f}')
        self.assertTrue(.65 < mean < .85)
        self.assertTrue(.09 < spread < .2)
        self.assertLess(peak, 25)


if __name__ == '__main__':
    unittest.main()
