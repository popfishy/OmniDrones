import unittest
from types import SimpleNamespace

import numpy as np
import torch

from omni_drones.controllers.pickup import PickupObserver
from research.capture.stage7.reference import measurement, scenario
from research.capture.stage7.score import LiveScore, segment, score
from research.capture.stage7.series import acceptance


class PickupTest(unittest.TestCase):
    def test_target_channel_is_delayed_and_blind(self):
        case = scenario(8300000,'generalization')
        self.assertEqual(case,scenario(8300000,'generalization'))
        with self.assertRaises(ValueError):
            measurement(case,'none',.039)
        estimate = measurement(case,'none')
        changed = dict(case,mass_kg=.29,dimensions=[.4]*3,rpy=[1.,0.,0.],shape='box')
        np.testing.assert_array_equal(estimate,measurement(changed,'none'))
        self.assertLess(np.linalg.norm(estimate-case['center']),.02)
        self.assertFalse(np.array_equal(estimate,measurement(case,'occlusion')))

    def test_independent_draws(self):
        cases = [scenario(identifier,'mission') for identifier in range(8300000,8300090)]
        np.testing.assert_array_equal(np.bincount([item['group'] for item in cases]),[10]*9)
        for item in cases:
            self.assertLessEqual(np.ptp(item['height']),.100001)
            self.assertAlmostEqual(np.mean(item['height']),0.)
            self.assertLessEqual(np.max(np.abs(np.array(item['center'])-[0.,0.,3.2])),.15)

    def test_progress_is_not_stitched(self):
        samples = np.zeros((601,25))
        samples[:,4] = 1.
        samples[:,9] = samples[:,12] = np.arange(len(samples))*.003
        samples[300,4] = 0.
        support,ticks,distance,eligible = segment(samples,2)
        self.assertFalse(eligible.any())
        self.assertEqual(ticks[-1],300)
        self.assertEqual(distance[301],0.)
        self.assertFalse(support[300])

    def test_strict_speed_and_single_substep_loss(self):
        samples = np.zeros((4000,25))
        trace = np.zeros((1000,50))
        trace[:,14] = 1.
        trace[:,8] = -.187
        samples[0,5] = 1.
        samples[0,6] = 4.5
        samples[:,4] = 1.
        samples[:,9] = samples[:,12] = np.minimum(np.arange(4000)*.004,1.2)
        config = dict(ms=2,stage='nominal',speed=4.8)
        case = scenario(8100000,'nominal')
        def evaluate():
            return score(case,trace,samples,np.zeros((1000,13)),np.zeros((1000,3,3)),config,0.)
        self.assertEqual(evaluate()['actual'],0)
        samples[0,6] += .001
        self.assertEqual(evaluate()['passed'],1)
        samples[700,4] = 0.
        result = evaluate()
        self.assertEqual((result['arrived'],result['actual'],result['passed']),(1,0,0))
        samples[701:,9] = samples[701:,12] = 1.2+np.minimum(np.arange(3299)*.004,1.2)
        result = evaluate()
        self.assertEqual((result['arrived'],result['actual'],result['passed']),(1,1,0))
        trace[300:,26] = 1.
        self.assertEqual(evaluate()['actual'],0)

    def test_live_first_loss_matches_physics_substep(self):
        data = np.zeros((600,25))
        data[0,5:7] = (1.,4.52)
        data[:,4] = 1.
        data[:,9] = data[:,12] = np.arange(600)*.005
        data[362,4] = 0.
        live = LiveScore(SimpleNamespace(ms=2,speed=4.97))
        self.assertFalse(live.lost(data[:360]))
        self.assertTrue(live.lost(data[360:364]))
        self.assertEqual(live.tick,362)

    def test_joint_gate_requires_same_slots_and_all_groups(self):
        rows = [dict(scene=index,group=index%9,shape='cube',mass=.2,high_speed=1,arrived=1,
                     actual=1,passed=1,false_positive=0,rms=.18,error_250_g=None,error_500_g=None,
                     error_1000_g=14.,error_1500_g=12.,reason='') for index in range(90)]
        result = acceptance(rows,rows[:18])
        self.assertTrue(result['strict'] and result['practical'])
        with self.assertRaises(ValueError):
            acceptance(rows,rows[1:19])
        for row in rows[::9][:5]:
            row.update(actual=0,passed=0)
        result = acceptance(rows,rows[:18])
        self.assertFalse(result['strict'] or result['practical'])

    def test_observer_no_object_state_or_prior_feedforward(self):
        flight = SimpleNamespace(mass=2.,maximum=torch.ones(4)*14,period=.008,gravity=torch.tensor([0.,0.,9.81]),
                                 saturated=torch.zeros(1,4,dtype=torch.bool),nominal=torch.zeros(1,4,3))
        group = SimpleNamespace(n_nodes=36,node_mass=.01,corner_mass=.02,rope_links=12,rope_link_mass=.01,
                                attachment_stiffness=30.,attachment_damping=.61)
        observer = PickupObserver('S4',[1],flight,group,256,4)
        observer.variant = 4
        observer.target = observer.center = observer.velocity = torch.zeros(1,3)
        observer.outage = False
        observer.extension = observer.corners = torch.zeros(1,4,3)
        observer.extension_rate = torch.zeros_like(observer.extension)
        flight.force_bias = torch.zeros(1,4,3)
        for payload in (0.,.24):
            flight.force_bias[:,:,2] = (observer.suspended+payload)*9.81/8.
            for _ in range(160):
                observer.weigh(flight,False,observer.corners)
                observer.compensate(flight,False)
            self.assertAlmostEqual(observer.mass.item(),payload,places=3)
            self.assertAlmostEqual(flight.nominal[0,0,2].item(),(observer.suspended+payload)*9.81/8.,places=3)
        self.assertTrue(observer.ready.item())
        observer.reset()
        self.assertFalse(observer.ready.item())
        self.assertEqual(observer.mass.item(),0.)
