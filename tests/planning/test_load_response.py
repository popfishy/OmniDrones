import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from research.transport.load_response import adapt_carriers, features, response_drive
from research.transport.mission import rotation


class LoadResponseTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(route='spatial',method='wrench',variant='hspatial',review=True,
                                    count=2,base=7710009,load_trim='relief')
        self.plan = dict(coeff=np.ones(2),durations=np.ones(1))
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        drive = np.zeros((3,1300,2))
        drive[0] = [3.,4.]
        np.savez(self.folder/'spatial-hspatial-wrench.npz',route='spatial',method='wrench',variant='hspatial',
                 drive=drive,**self.plan)

    def test_mirror_rotation_and_reference_binding(self):
        observations = np.array([.1,.3]),np.array([.9,.96])
        drive = response_drive(self.folder,self.args,self.plan,*observations)
        for slot,sign in enumerate((-1.,1.)):
            expected = np.array([3.,4.*sign])@rotation(self.args,slot)[:2,:2]
            np.testing.assert_allclose(drive[0,slot],expected)
        self.plan['coeff'][1] += .01
        self.assertRaises(AssertionError,response_drive,self.folder,self.args,self.plan,*observations)
        self.assertRaises(ValueError,features,np.array([.2]),np.array([np.nan]))

    def test_preview_only_changes_carrier_tables(self):
        observer = SimpleNamespace(sag=torch.tensor([.9,.96]),mass=torch.tensor([.1,.3]),sag_samples=125,
                                   motion_preview=lambda: torch.tensor([3,8]))
        commands = torch.zeros(1927,2,3,4,3)
        forces = torch.arange(1927,dtype=torch.float32)[:,None,None,None].repeat(1,2,4,3)
        normals = torch.zeros(1927,2,3)
        path = torch.randn(1927,2,3,3)
        original = path.clone()
        adapt_carriers(self.folder,self.args,self.plan,observer,commands,forces,normals,path)
        torch.testing.assert_close(path,original)
        self.assertFalse(commands[:625].any())
        self.assertEqual(forces[800,:,0,0].tolist(),[803.,808.])
        self.assertLessEqual(commands[:,:,2,:,:2].norm(dim=-1).max(),1.500001)
        self.assertFalse(commands[:,0,:,:,2].any())
        self.assertAlmostEqual(float(commands[:,1,0,:,2].min()),-.064,places=4)
        self.args.load_trim = 'span'
        observer.corners = torch.tensor([[[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]]]).repeat(2,1,1)
        commands.zero_()
        adapt_carriers(self.folder,self.args,self.plan,observer,commands,forces,normals,path)
        self.assertAlmostEqual(float(commands[:,0,0,:,:2].norm(dim=-1).max()),.18,places=5)
        self.assertFalse(commands[:,1,0,:,:2].any())
        torch.testing.assert_close(path,original)

    def test_reduced_speed_preserves_path(self):
        from omni_drones.planning.net_minco import sample
        from research.transport.flight import slow_reference
        plan = dict(coeff=np.random.default_rng(1).normal(size=(2,8,15)),durations=np.array([1.,2.]),
                    knots=np.zeros((3,3,15)))
        time = np.linspace(0.,3.,121)
        expected = sample(plan['coeff'],plan['durations'],time)
        scale = slow_reference(plan,1)
        self.assertGreater(scale,1.)
        actual = sample(plan['coeff'],plan['durations'],time*scale)
        np.testing.assert_allclose(actual*scale**np.arange(3)[None,:,None],expected,atol=1e-10)

    def test_even_turn_lift_is_mass_limited_and_common(self):
        self.args.route = 'figure-eight'
        self.args.load_trim = 'liftblend'
        self.plan['durations'] = np.full(24,.4)
        np.savez(self.folder/'figure-eight-hspatial-wrench.npz',route=self.args.route,method=self.args.method,
                 variant=self.args.variant,drive=np.zeros((3,1300,2)),**self.plan)
        observer = SimpleNamespace(sag=torch.tensor([.95,.95]),mass=torch.tensor([.2,.3]),sag_samples=125,
                                   motion_preview=lambda: torch.tensor([5,8]))
        commands = torch.zeros(1927,2,3,4,3)
        adapt_carriers(self.folder,self.args,self.plan,observer,commands,torch.zeros(1927,2,4,3),
                       torch.zeros(1927,2,3),torch.zeros(1927,2,3,3))
        self.assertFalse(commands[:,0].any())
        for tick in (1030,1630):
            torch.testing.assert_close(commands[tick,1,0,:,2],torch.full((4,),.03456))
