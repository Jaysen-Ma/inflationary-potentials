import unittest

import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares

from inflation.physics import STEP, evaluate, score, shape
from inflation.search import decode, run_search


class InflationTests(unittest.TestCase):
    def test_observable_thresholds(self):
        half_width = (10**.3-1)*.0042
        self.assertEqual(score(60,54,.9649+half_width*.999,.061,.027),0)
        self.assertLess(score(60,54,.9649+half_width*1.001,.061,.027),0)
        self.assertLess(score(60,54,.9649,.062,.027),0)
        self.assertLess(score(53,54,.9649,.05,.027),0)

    def test_neutral_lane_and_endpoints(self):
        self.assertEqual(list(decode(np.array([0,0x111111,0xffffff,0x888888]))),
                         [(0,0,0),(0,0,0),(63,63,63),(63,0,0)])
        self.assertEqual(evaluate("ats",-10,0.,.3).fitness,-25.)

    def test_natural_inflation_limit(self):
        # arctan(b z) / b -> z. Integrate (1-cos(cx))/(c sin(cx)) exactly.
        b, c = 1e-5,.12
        e = evaluate("ats",-5,b,c)
        self.assertGreater(e.pivot,e.end)
        crossing = 2/c*np.arccos(np.cos(c*e.end/2)*np.exp(-c*c*e.target/2))
        self.assertLessEqual(abs(e.pivot-crossing),2.01*STEP)
        eps = .5*(c/np.tan(c*e.pivot/2))**2
        eta = c*c*np.cos(c*e.pivot)/(1-np.cos(c*e.pivot))
        np.testing.assert_allclose([e.r,e.ns],[16*eps,1-6*eps+2*eta],rtol=1e-7)

    def test_viable_band_pivot_predictions(self):
        # At the marked points in the two bands, independently differentiate the potential.
        for b, c in [(3.2, .29), (3.6, .31), (4.5, .35)]:
            e = evaluate("ats", -10.5, b, c)
            self.assertEqual(e.fitness, 0)
            h = 0.001
            x = e.pivot + np.array([-h, 0, h])
            left, centre, right = 10**-10.5 * (np.arctan(b) - np.arctan(b*np.cos(c*x)))
            eps = 0.5*((right - left)/(2*h*centre))**2
            eta = (left - 2*centre + right)/(h*h*centre)
            np.testing.assert_allclose([e.ns, e.r, e.mass],
                                       [1-6*eps+2*eta, 16*eps, (centre/eps)**0.25], rtol=1e-6)

    def test_connected_roll_and_duration(self):
        for b,c in [(3.2,.29),(4.,.33),(4.5,.35),(165.,2.67)]:
            e = evaluate("ats",-10.5,b,c)
            def integrand(x):
                w,dw,_ = shape("ats",b,c,x)
                return w/dw
            exact = quad(integrand,e.end,e.initial)[0]
            self.assertAlmostEqual(e.total,exact,delta=max(1e-5,2e-4*exact))
        gap = evaluate("ats",-10.5,4.,.33)
        self.assertLess(gap.total,1)
        self.assertEqual(gap.pivot,0)

    def test_arctangent_power_fit(self):
        x = np.linspace(0,15,10000)
        y = 7.74*shape("ats",2.89,.28,x)[0]
        fit = least_squares(lambda p: abs(np.arctan(p[0]*x))**p[1]-y,[.8,8])
        np.testing.assert_allclose(fit.x,[.785,7.75],rtol=.001)

    def test_seed_repeat(self):
        first = run_search("narrow",20230524,30,6)
        self.assertGreater(len(first[0]),0)
        self.assertEqual(first,run_search("narrow",20230524,30,6))


if __name__ == "__main__":
    unittest.main()
