from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'omni_drones/envs/transport'))
from cube_capture_contract import SupportSegment, high_speed_success, release_update


class CubeCaptureContractTest(unittest.TestCase):
    def test_release_latches_and_ignores_invalid_slots(self):
        released = torch.tensor([False, False])
        force = torch.tensor([[0., 0., .04], [0., 0., .3]])
        valid = torch.tensor([True, False])
        self.assertEqual(release_update(released, force, valid, .04).tolist(), [True, False])
        self.assertFalse(release_update(released, force, valid, .04).any().item())
        self.assertEqual(released.tolist(), [True, False])

    def test_speed_must_be_strictly_greater(self):
        success = torch.tensor([True, True, False])
        speed = torch.tensor([4.5, 4.50001, 4.6])
        self.assertEqual(high_speed_success(success, speed, 4.5).tolist(), [False, True, False])

    def test_interruption_clears_transport_and_recovery_but_not_reward_budget(self):
        segment = SupportSegment(torch.zeros(2))
        both = torch.tensor([True, True])
        coordinates = torch.zeros((2, 2))
        segment.update(both, coordinates, 1)
        segment.update(both, coordinates + .6, 299)
        segment.recover(both, 20)
        self.assertAlmostEqual(segment.credit(.002, .5, 1., True)[1][0].item(), 2.4, places=5)
        segment.update(torch.tensor([False, True]), coordinates + .6, 1)
        self.assertEqual(segment.recovery_steps.tolist(), [0, 20])
        segment.update(both, coordinates + 1.0, 1)
        segment.update(both, coordinates + 1.6, 299)
        self.assertAlmostEqual(segment.transport[0].item(), .6, places=5)
        self.assertAlmostEqual(segment.credit(.002, .5, 1., True)[1][0].item(), 1.6, places=5)
        self.assertFalse(segment.credit(.002, .5, 1., True)[1].any().item())
        segment.reset(torch.tensor([0]))
        self.assertEqual(segment.transport_credit.tolist(), [0., 1.])


if __name__ == '__main__':
    unittest.main()
