import unittest
from types import SimpleNamespace

import numpy as np
import torch

from omni_drones.controllers.continuous_pickup import axial_relief, front_ceiling, safe_residual, terminal_damping
from omni_drones.learning.transport_residual import TransportResidual, features
from research.capture.stage7.score import segment
from research.capture.stage8.scenarios import draw, frame, target_stream
from research.capture.stage8.run import evaluate_case, fixed_response, host_trace, projected
from research.capture.stage8.train import reward
from research.capture.stage8.evaluate import eligible, paired_difference, targets
from research.capture.stage8.plans import BINARY, plan_case, transport


class ContinuousTest(unittest.TestCase):
    def test_anticipatory_unload_keeps_physical_ceiling(self):
        previous = torch.tensor([[1.,1.5,1.,.4]]).repeat(2,1)
        available = torch.tensor([[3.,3.,3.,.1]]).repeat(2,1)
        front = torch.tensor([[False,True,False,True]])
        output = front_ceiling(available,previous,.144,front,torch.tensor([True,False]))
        torch.testing.assert_close(output[0],torch.tensor([3.,1.356,3.,.1]))
        torch.testing.assert_close(output[1],available[1])

    def test_terminal_damping_is_local_and_bounded(self):
        error = torch.tensor([[.1,.2],[.1,.2],[.1,.2],[3.,4.]])
        remaining = torch.tensor([3.,2.6,2.,0.])
        output = terminal_damping(error,remaining,torch.full_like(remaining,2.))
        torch.testing.assert_close(output,torch.tensor([[0.,0.],[-.1,-.2],[-.2,-.4],[-.54,-.72]]))
        self.assertFalse(terminal_damping(error,remaining,remaining*0.).any())

    def test_fixed_response(self):
        weights = np.zeros((2,15)).tolist()
        self.assertIsNone(fixed_response({}))
        self.assertEqual(fixed_response(dict(response_gain=.8,response_weights=weights))['weights'],weights)
        for invalid in (dict(response_gain=.8),dict(response_weights=weights),
                        dict(response_gain=.8,response_weights=weights[:1])):
            with self.assertRaises(ValueError):
                fixed_response(invalid)

    def test_axial_relief(self):
        stretch = torch.tensor([[[.08,0.,-.06],[0.,0.,0.],[0.,.04,0.],[0.,0.,-.1]]])
        gain = torch.tensor([80.])
        prediction = torch.tensor([[.15,.15,.15,.08]])
        delta = axial_relief(stretch,prediction,gain)
        torch.testing.assert_close(delta[0,0],torch.tensor([1.6,0.,-1.2]))
        self.assertFalse(delta[0,1:].any())
        self.assertFalse(axial_relief(stretch,prediction,gain*0.).any())
        axes = torch.tensor(frame(1.3),dtype=stretch.dtype)
        torch.testing.assert_close(axial_relief(stretch@axes,prediction,gain),delta@axes)

    def test_chunked_recording(self):
        frames = list(torch.arange(513*4*3).reshape(513,4,3).unbind())
        np.testing.assert_array_equal(host_trace(frames),torch.stack(frames).numpy())

    def test_ignore_artifacts_after_hard_stop(self):
        case = draw(8870000,8,'wide')
        trace = np.zeros((128,1,73))
        raw = np.zeros((512,1,25))
        raw[:,:,12:15] = case['center']
        raw[:300,:,18] = case['mass_kg']*9.81
        raw[300,0,5:7] = [1.,5.]
        raw[313,0,3] = .0452
        raw[313:,0,19] = 1.
        raw[314:,0,20:22] = 1.
        trace[78:,0,32] = 1.
        trace[80:,0,33] = 1.
        plan = dict(horizon=128,frame=frame(case['yaw']),mid=1.,turns=None,reference=np.zeros((129,3,3)))
        result = evaluate_case(0,case,plan,trace,raw,np.zeros((128,1,18)),2)
        self.assertEqual(result['reason'],'depth')
        self.assertEqual(result['hard_stop_s'],.626)
        self.assertEqual(result['under']+result['side']+result['actual']+result['passed'],0)

    def test_paired_limits(self):
        rows = [dict(scene=slot,group=slot%9,shape='box',mass=.2,actual=1,passed=1,hard_stop_s='') for slot in range(45)]
        self.assertTrue(eligible(rows))
        other = [dict(row,actual=int(row['group']!=4)) for row in rows]
        self.assertFalse(eligible(other))
        self.assertEqual(paired_difference(rows,other,'actual')['losses'],5)
        stats = dict(rms=[.2,.3],error_1500_g=[15,30])
        limits = dict(groups=[9]*9,captured=86,arrived=86,actual=81,passed=72,tip_fail=2,
                      joint=dict(actual=15,passed=13),stage7=dict(main=stats,paired=stats))
        self.assertTrue(targets(limits))
        self.assertFalse(targets(limits,True))
        self.assertFalse(targets(dict(limits,tip_fail=3)))
        self.assertFalse(targets(dict(limits,groups=[6,10,10]+[10]*6)))

    @unittest.skipUnless(BINARY.exists(),'Stage 6 MINCO reference unavailable')
    def test_projected_response(self):
        case = draw(8904002,2,'wide')
        weights = np.zeros((2,15))
        weights[0,0] = .02
        base = plan_case(case,'paper-circle',bend_gain=.7,inward=.04)
        fitted = plan_case(case,'paper-circle',bend_gain=.7,inward=.04,model=weights)
        for key in ('reference','command','normal','force'):
            np.testing.assert_array_equal(base[key],fitted[key])
        self.assertFalse(fitted['feed'][:fitted['entry']].any())
        self.assertGreater(abs(fitted['feed']).max(),.01)
        self.assertFalse(fitted['feed'][:,1].any())

    @unittest.skipUnless(BINARY.exists(),'Stage 6 MINCO reference unavailable')
    def test_short_approach_lift(self):
        case = draw(100007008,764,'wide',True)
        before = plan_case(case,'line')
        after = plan_case(case,'line',lift_lead=.05)
        np.testing.assert_array_equal(before['reference'],after['reference'])
        change = (after['command']-before['command'])@before['frame'].T
        np.testing.assert_allclose(change[...,1],0.,atol=1e-12)
        self.assertLess(np.abs(change[:,0,:,0]).max(),.0003)
        self.assertGreater(np.abs(change[...,2]).max(),.1)
        case = draw(8800000,0,'original')
        np.testing.assert_array_equal(plan_case(case,'line')['command'],plan_case(case,'line',lift_lead=.05)['command'])

    @unittest.skipUnless(BINARY.exists(),'Stage 6 MINCO reference unavailable')
    def test_front_pair_pulse(self):
        case = draw(8904008,8,'wide')
        plan = plan_case(case,'line')
        changed = plan_case(case,'line',bow=.04)
        np.testing.assert_array_equal(plan['reference'],changed['reference'])
        delta = changed['command']-plan['command']
        phase = np.arange(len(delta))*.008-plan['mid']-3.
        self.assertFalse(delta[phase<-.02].any())
        self.assertFalse(delta[phase>1.22].any())
        self.assertFalse(delta[:,:,[0,2]].any())
        self.assertFalse(delta[...,:2].any())
        self.assertAlmostEqual(delta[:,0,1,2].max(),.04,places=5)
        np.testing.assert_allclose(delta[:,:,1],delta[:,:,3])

    @unittest.skipUnless(BINARY.exists(),'Stage 6 MINCO reference unavailable')
    def test_speed_dependent_tilt(self):
        case = draw(8904008,8,'wide')
        baseline = plan_case(case,'line')
        constant = plan_case(case,'line',pitch_delta=.105)
        adaptive = plan_case(case,'line',fast_pitch=.105)
        early = plan_case(case,'line',fast_pitch=.105,release_lead=.28)
        np.testing.assert_allclose(adaptive['command'],constant['command'],atol=1e-9)
        np.testing.assert_array_equal(baseline['reference'],early['reference'])
        np.testing.assert_array_equal(baseline['command'][:,:,:,:2],early['command'][:,:,:,:2])
        self.assertGreater(np.abs(adaptive['command']-early['command']).max(),.1)
        np.testing.assert_allclose(baseline['command'][-100:],early['command'][-100:])
        for speed in (2.,4.97):
            case['speed'] = speed
            np.testing.assert_array_equal(plan_case(case,'line')['command'],
                                          plan_case(case,'line',fast_pitch=.105,release_lead=.28)['command'])

    @unittest.skipUnless(BINARY.exists(),'Stage 6 MINCO reference unavailable')
    def test_transport_join_and_horizon(self):
        case = draw(8800001,1,'wide')
        for route in ('paper-circle','spatial','figure-eight'):
            plan = plan_case(case,route)
            corrected = plan_case(case,route,clearance=.02,bend_gain=1.,heave_gain=1.)
            heave = corrected['heave']
            self.assertFalse(heave[:plan['entry']].any())
            self.assertFalse(heave[-240:].any())
            self.assertLessEqual(abs(heave[:,0]).max(),.065)
            if route=='spatial':
                self.assertLess(heave[:,0].min(),-.05)
            if route=='figure-eight':
                self.assertGreater(heave[:,0].max(),.03)
            np.testing.assert_array_equal(plan['reference'],corrected['reference'])
            for key in ('corridor','join','windows'):
                np.testing.assert_array_equal(plan['turns'][key],corrected['turns'][key])
            delta = corrected['command'][:,2,:,:2]-plan['command'][:,2,:,:2]
            self.assertFalse(delta[:plan['entry']].any())
            self.assertGreater(np.abs(delta).max(),.01)
            self.assertLessEqual(np.linalg.norm(delta,axis=-1).max(),1.20001)
            start = plan['entry']
            reference = plan['reference']
            self.assertEqual(len(reference),plan['horizon']+1)
            self.assertLess(np.abs(np.diff(reference[start-1:start+2],axis=0)).max(),.25)
            self.assertLess(max(plan['turns']['windows'])+50,plan['horizon'])
            command,path,_,_,points,_ = transport(route)
            self.assertLess(np.linalg.norm(path[:,0,:2]+[10.8,0.],axis=1).max(),28.)
            self.assertLess(np.abs(command[0]).max(),1e-6)
            self.assertLess(np.linalg.norm(points[-1]-path[-1,0]),.45)

    def test_distribution(self):
        cases = [draw(9200000+slot,slot,'wide') for slot in range(90)]
        self.assertEqual(cases[2],draw(9200002,2,'wide'))
        self.assertEqual(np.bincount([case['group'] for case in cases]).tolist(),[10]*9)
        for case in cases:
            start = (np.array(case['start'])-case['center'])@frame(case['yaw']).T
            self.assertTrue(-13.01<start[0]<-8.99 and abs(start[1])<=.501)
            self.assertLessEqual(np.ptp(case['height']),.1)
            self.assertTrue(4.85<=case['speed']<=5.3)
            self.assertTrue(np.all(np.abs(np.array(case['physics'])-1)<=[.101,.101,.151,.031,.051]))
        self.assertGreater(np.ptp([case['yaw'] for case in cases]),5.)

    def test_causal_measurement(self):
        case = draw(9300000,0,'wide')
        case['sensors'][6] = 0.
        positions,age = target_stream(case,1200)
        self.assertTrue(np.isinf(age[0]))
        self.assertFalse(positions[0].any())
        np.testing.assert_array_equal(positions[:600],target_stream(dict(case,mass_kg=.3,shape='sphere'),600)[0])
        self.assertTrue((age>=case['sensors'][1]-1e-8).all())

    def test_projected_progress_and_loss(self):
        samples = np.zeros((600,25))
        samples[:,4] = True
        for heading in (0.,1.2,2.,-3.):
            axes = frame(heading)
            samples[:,9:12] = samples[:,12:15] = np.arange(600)[:,None]*.003*axes[0]
            self.assertTrue(segment(projected(samples,axes),2)[3][-1])
            self.assertFalse(segment(projected(samples,frame(heading+np.pi)),2)[3].any())
            samples[300,4] = False
            self.assertFalse(segment(projected(samples,axes),2)[3].any())
            samples[300,4] = True

    def test_limits(self):
        previous = torch.zeros(3,4,3)
        delta,scale = safe_residual(torch.full_like(previous,100.),previous,torch.tensor([.09,.12,.08])[:,None],
                                  torch.tensor([1.,1.,.59]),torch.ones(3,4),torch.zeros(3,4,dtype=torch.bool))
        self.assertLessEqual(float(delta.abs().max()),.10001)
        self.assertTrue(scale[0].all())
        self.assertFalse(delta[1:].any())

    def test_observation_and_zero_residual(self):
        vector = torch.ones(3,4,3)
        group = torch.ones(3,4)
        center = torch.ones(3,3)
        scalar = torch.ones(3)
        obs = SimpleNamespace(axes=torch.eye(3).repeat(3,1,1),position=vector,center=center,stiffness=30,extension=vector,
            damping=.61,extension_rate=vector,imu_velocity=vector,endpoint=vector,throttle=vector,corners=vector,delta=vector,
            target=center,age_ticks=scalar,velocity=center,offset=center[:,:2],rate=center[:,:2],sag=scalar,estimate=scalar,
            weight=scalar,gate=scalar,response=scalar,lost=scalar,target_age=scalar,speed=scalar,filtered=group,
            vertical_load=scalar,preview=torch.ones(3,4,3,3))
        control = SimpleNamespace(corner_force=group,flight=SimpleNamespace(saturated=group),previous_normal=center,normal_rate=center)
        def read():
            return features(obs,control,torch.ones(3,4,3,3),vector,vector,vector)
        inputs = read()
        obs.target,obs.payload_mass,obs.released = center*5,.32,False
        torch.testing.assert_close(inputs,read())
        net = TransportResidual()
        dist,_,_,hidden = net(inputs[None])
        self.assertFalse(dist.mean.any())
        changed = inputs.clone()
        changed[1] *= -1
        torch.testing.assert_close(net(changed[None])[-1][:,0],hidden[:,0])

    def test_sequence_update_and_restore(self):
        torch.manual_seed(100)
        net = TransportResidual()
        opt = net.optimizer()
        inputs = torch.randn(12,3,sum(net.widths))
        with torch.no_grad():
            dist,values,_,_ = net(inputs)
            actions = dist.sample()
            records = list(zip(inputs,actions,dist.log_prob(actions).sum(-1),values))
        valid = torch.ones(12,3,dtype=torch.bool)
        valid[7:,1] = False
        losses = net.update(opt,records,[None],torch.randn(12,3),torch.zeros(12,3,3,dtype=torch.bool),valid)
        self.assertTrue(np.isfinite(losses).all())
        self.assertGreater(float(net.actor.weight.norm()),0.)
        other = TransportResidual()
        other.load_state_dict(net.state_dict())
        other.optimizer().load_state_dict(opt.state_dict())
        torch.testing.assert_close(net(inputs)[0].mean,other(inputs)[0].mean)

    def test_reward_mask(self):
        trace = np.zeros((500,73))
        trace[400:,26] = 1
        plan = dict(horizon=500,turns=None,frame=frame(0.),reference=np.zeros((501,3,3)))
        result,events,valid = reward(trace,np.zeros((2000,25)),plan,dict(actual=0,passed=0),63)
        self.assertEqual(valid.sum(),13)
        self.assertLess(result[12],-49.)
        self.assertFalse(result[13:].any())
