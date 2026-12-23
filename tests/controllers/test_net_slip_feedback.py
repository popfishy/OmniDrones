import unittest

import torch

from omni_drones.controllers.net_slip_feedback import SLIP, SlipFeedback


class SlipFeedbackTest(unittest.TestCase):
    def setUp(self):
        self.command = torch.zeros(3, 4, 3)
        self.controller = SlipFeedback(self.command, [SLIP, SLIP, {}], .008)
        self.tips = torch.tensor([[.115, .07, .115, .07]]).expand(3, 4)

    def step(self, time, released=True, speed=4.):
        command = self.command.clone()
        self.controller.apply(command, torch.full((3,), time), torch.full((3,), released),
                              torch.full((3,), speed), self.tips)
        return command

    def test_no_early_or_low_slip_action(self):
        self.assertFalse(self.step(.08, False).any())
        self.assertFalse(self.step(.024).any())
        for tick in range(4, 12):
            self.assertFalse(self.step(tick * .008, speed=1.5).any())

    def test_response_limits_and_release(self):
        for tick in range(4, 12):
            command = self.step(tick * .008)
        self.assertFalse(command[2].any())
        self.assertFalse(command[..., :2].any())
        self.assertLess(command[0, 0, 2], command[0, 1, 2])
        self.assertGreaterEqual(float(command.min()), -9.)
        self.assertAlmostEqual(float(command[0, :, 2].mean()), -5., places=5)
        self.assertAlmostEqual(float(self.step(.45)[0, :, 2].mean()), 0., places=5)
        self.assertFalse(self.step(3.5).any())

    def test_partial_reset_and_closed_observation_window(self):
        for tick in range(4, 12):
            self.step(tick * .008)
        self.controller.reset([0])
        command = self.step(.16, speed=0.)
        self.assertFalse(command[0].any())
        self.assertTrue(command[1].any())
        self.assertFalse(command[2].any())


if __name__ == '__main__':
    unittest.main()
