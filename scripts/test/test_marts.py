from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marts_isaac import MIX, UNMIX, cable_forces
from marts_planner import CACHE, GRAVITY, INERTIA, LENGTH, MASS, transport, violations
from omni_drones.controllers.indi import IncrementalController, hopf


class DynamicsTest(unittest.TestCase):
    def setUp(self):
        angles = np.arange(3) * 2 * np.pi / 3
        self.direction = np.column_stack((.6 * np.cos(angles), .6 * np.sin(angles), np.full(3, .8)))
        self.load = .2
        self.tension = self.direction * (self.load * 9.81 / 2.4)
        self.thrust = self.tension + MASS * GRAVITY

    def test_hover_and_slack(self):
        delta = self.direction[None] * LENGTH
        force = cable_forces(delta, np.zeros_like(delta), self.thrust[None], np.array([self.load]))
        np.testing.assert_allclose(force[0], self.tension, atol=1e-9)
        np.testing.assert_allclose(force[0].sum(0), self.load * GRAVITY, atol=1e-9)
        np.testing.assert_allclose(np.cross(delta, force).sum(1), 0., atol=1e-9)
        delta[:, 0] *= .9
        slack = cable_forces(delta, np.zeros_like(delta), self.thrust[None], np.array([self.load]))
        np.testing.assert_array_equal(slack[0, 0], np.zeros(3))
        self.assertTrue(((slack * delta).sum(-1) >= 0.).all())

    def test_indi_hover_without_cable_measurement(self):
        controller = IncrementalController(MASS, INERTIA, GRAVITY, ['P2'] * 3, .003, self.thrust)
        zero = np.zeros_like(self.thrust)
        wrench = controller.command(zero, hopf(self.thrust), zero, zero, self.thrust, zero, [zero] * 6)
        np.testing.assert_allclose(controller.external_force(), -self.tension, atol=1e-12)
        np.testing.assert_allclose(wrench[:, 1:], 0., atol=1e-12)
        np.testing.assert_allclose(wrench @ UNMIX.T @ MIX.T, wrench, atol=1e-12)

    @unittest.skipUnless((CACHE / 'export').exists(), 'Build the optional MARTS exporter first')
    def test_planned_derivatives(self):
        route = transport()
        self.assertFalse(violations(route.audit()))
        times = np.linspace(.1, route.duration - .1, 80)
        reference = route.sample(times)
        before, after = route.sample(times - 1e-5), route.sample(times + 1e-5)
        for key, derivative in [('pos', 'vel'), ('vel', 'acc')]:
            np.testing.assert_allclose((after[key] - before[key]) / 2e-5, reference[derivative], atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(reference['pos'] - reference['load'][:, None], axis=2), LENGTH)


if __name__ == '__main__':
    unittest.main()
