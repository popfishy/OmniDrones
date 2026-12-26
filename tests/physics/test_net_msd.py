import unittest

import numpy as np
import torch

from omni_drones.planning.net_dynamics import (
    CORNERS, EDGES, MASS, REST, equilibrium, interface_modes, internal, rollout, strain, tension,
)


class NetMechanicsTest(unittest.TestCase):
    def test_warning_precedes_limit_without_changing_truth(self):
        from research.transport.stress import risk
        actual = np.zeros((3,20))
        actual[:,9:13] = 1.
        actual[:,13] = [.111,.121,.122]
        estimate = actual.copy()
        estimate[1,13] = .118
        result = risk(actual,estimate,3.)
        self.assertEqual((result['alarm'],result['truth'],result['predicted_crossing']),(1,2,3))
        self.assertEqual(result['late'],0)

    def test_energy_balance_converges(self):
        from omni_drones.planning.net_attachment import PROFILES
        from research.transport.stress import decay_balance
        for key in ('A','D'):
            coarse,fine = (decay_balance(step,PROFILES[key]) for step in (.002,.001))
            self.assertLess(fine['delta'],0.)
            self.assertLess(fine['max_drift'],.6*coarse['max_drift'])

    def test_independent_cpp_roller(self):
        import tempfile
        from pathlib import Path
        from research.transport.prediction import library, predict, projection
        with tempfile.TemporaryDirectory() as directory:
            function = library(Path(directory))
            tips = REST[CORNERS]*.65
            nodes = equilibrium(tips,80.)
            initial = np.zeros(289)
            initial[:108] = nodes.ravel()
            initial[216:228] = tips.ravel()
            initial[282] = 1.
            command = np.zeros((125,4,36))
            command[:,:,:12] = tips.ravel()
            config = dict(mode='empty',stiffness=80.,damping=.2)
            for basis in (np.empty((108,0)),interface_modes(nodes,80.,8)[0]):
                result = predict(function,initial,command,config,True,projection(basis))
                np.testing.assert_allclose(result[-1,:3],nodes.mean(0),atol=1e-6)
                np.testing.assert_allclose(result[-1,9:13],20.*np.linalg.norm(tips-nodes[CORNERS],axis=-1),atol=1e-6)
            command[0,0,:12] = (nodes[CORNERS]+[0.,0.,.11]).ravel()
            for key,limit,demand in [('A',2.,2.2),('B',2.2,2.2),('C',3.,3.3),('D',3.,3.3)]:
                result = predict(function,initial,command[:1,:1].copy(),dict(config,attachment_profile=key),True,projection(np.empty((108,0))))
                np.testing.assert_allclose(result[0,9:13],limit,atol=1e-6)
                self.assertAlmostEqual(result[0,18],demand)

    def test_tension_and_slack(self):
        extension = torch.tensor([-.01, 0., .02, .01])
        rate = torch.tensor([10., 1., -5., .2])
        torch.testing.assert_close(tension(extension, rate, 20., .5), torch.tensor([0., 0., 0., .3]))
        self.assertEqual(EDGES.shape, (60, 2))
        self.assertAlmostEqual(MASS.sum(), .4)

    def test_internal_wrench_and_dissipation(self):
        rng = np.random.default_rng(124)
        nodes = REST + rng.normal(size=REST.shape) * .04
        velocity = rng.normal(size=nodes.shape)
        forces = internal(nodes, velocity, 80., .2)
        np.testing.assert_allclose(forces.sum(0), 0., atol=1e-12)
        np.testing.assert_allclose(np.cross(nodes, forces).sum(0), 0., atol=1e-12)
        elastic = internal(nodes, velocity, 80., 0.)
        self.assertLess(((forces - elastic) * velocity).sum(), 0.)
        for transform in (np.diag([-1., 1., 1.]), np.eye(3)[[1, 0, 2]]):
            transformed = internal(nodes @ transform, velocity @ transform, 80., .2)
            np.testing.assert_allclose(transformed, forces @ transform, atol=1e-12)

    def test_gravity_and_interfaces(self):
        tips = REST[CORNERS] * .68
        nodes = equilibrium(tips, 80.)
        reaction = 20. * (tips - nodes[CORNERS])
        np.testing.assert_allclose(reaction.sum(0), [0., 0., .4 * 9.81], atol=1e-5)
        basis, frequencies = interface_modes(nodes, 80., 8)
        self.assertTrue((frequencies > 0).all())
        rows = basis.reshape(36, 3, -1)[CORNERS].reshape(12, -1)
        np.testing.assert_allclose(rows, np.eye(12, 20))
        for modes in (None, 4, 8, 12):
            path, _ = rollout(nodes, np.repeat(tips[None], 101, 0), 80., .2, .002, modes)
            self.assertLess(abs(path[-1] - nodes).max(), 1e-6)

    def test_energy_decay(self):
        tips = REST[CORNERS] * .68
        nodes = equilibrium(tips, 80.)
        nodes[14, 2] += .03
        for period in (.002, .001):
            path, _ = rollout(nodes, np.repeat(tips[None], int(.6 / period), 0), 80., .2, period)
            potential = 40. * (strain(path)[0].clip(min=0.)**2).sum(1)
            potential += 10. * ((path[:, CORNERS] - tips)**2).sum((1, 2))
            potential += 9.81 * (path[:, :, 2] @ MASS)
            kinetic = .5 * ((np.diff(path, axis=0) / period)**2).sum(2) @ MASS
            self.assertLess(potential[-1] + kinetic[-1], potential[0])
