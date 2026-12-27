from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from omni_drones.planning.net_minco import ARMS, Problem, build, geometry, sample
from research.marts.planner import CACHE, paper_config, plan
from research.transport.identify import forecast_errors
from research.transport.mission import score, tables


class ForecastTest(unittest.TestCase):
    def test_attachment_warning_includes_end_of_control_period(self):
        from research.transport.prediction import attachment_peak
        trace = np.zeros((2,3,394))
        trace[0,1,26] = .121
        trace[1,2,230] = .122
        self.assertEqual(attachment_peak(trace[0,1]),.121)
        np.testing.assert_array_equal(attachment_peak(trace).max(1),[.121,.122])

    def test_missing_full_error_cannot_be_dropped_from_p90(self):
        from research.transport.flight import tracking_pass
        with np.errstate(invalid='raise'):
            for count in (5,10,20):
                records = [dict(rms=.16)]*(count-1)+[dict(rms='')]
                self.assertEqual(tracking_pass(records,'loaded'),count==20)
            records[-3:-1] = [dict(rms=.32)]*2
            self.assertFalse(tracking_pass(records,'loaded'))

    def test_turn_window_respects_physical_time_across_unequal_segments(self):
        import torch
        from omni_drones.planning.net_minco import turn_window_speeds
        duration = torch.tensor([.8,1.2,.7,1.1],dtype=torch.float64)
        coeff = torch.zeros((4,8,3),dtype=duration.dtype)
        coeff[:,1,0] = 2.+duration.cumsum(0)-duration
        coeff[:,2,0] = .5
        coeff.requires_grad_()
        result = turn_window_speeds(coeff,duration,(1,2))
        np.testing.assert_allclose(result.detach().numpy(),[2.9,3.875])
        result.sum().backward()
        self.assertTrue(torch.isfinite(coeff.grad).all())

    def test_circle_windows_use_all_three_scored_intervals(self):
        import torch
        from omni_drones.planning.net_minco import turn_window_speeds
        duration = torch.linspace(.6,1.2,14,dtype=torch.float64)
        coeff = torch.zeros((14,8,3),dtype=duration.dtype)
        bounds = torch.cat((duration.new_zeros(1),duration.cumsum(0)))
        coeff[:,1,0] = 2.+bounds[:-1]
        coeff[:,2,0] = .5
        expected = 2.+(bounds[[2,5,10]]+bounds[[4,9,12]])/2
        np.testing.assert_allclose(turn_window_speeds(coeff,duration),expected)

    def test_short_bend_uses_51_samples_from_actual_scoring_start(self):
        import torch
        from omni_drones.planning.net_minco import turn_window_speeds
        from research.transport.dynamic import bend_windows
        durations = torch.full((24,),.32,dtype=torch.float64,requires_grad=True)
        coeff = torch.zeros((24,8,3),dtype=durations.dtype)
        coeff[:,1,0] = 2.+.32*torch.arange(24,dtype=durations.dtype)
        coeff[:,2,0] = .5
        averages = turn_window_speeds(coeff,durations,(3,9,15,21))
        clock = np.arange(961)*.008
        reference = np.zeros((len(clock),3,3))
        reference[:,1,0] = 2.+clock
        reference[:,2,0] = 1.
        scored = bend_windows('figure-eight',durations.detach().numpy(),reference)
        np.testing.assert_array_equal(scored[:,0],[100,340,580,820])
        np.testing.assert_allclose(averages.detach().numpy(),scored[:,1])
        averages.sum().backward()
        self.assertTrue(torch.isfinite(durations.grad).all())

    def test_time_dilation_preserves_geometry_and_scales_derivatives(self):
        from research.transport.dynamic import dilate
        generator = np.random.default_rng(19)
        plan = dict(durations=np.array([.3,.7]),coeff=generator.normal(size=(2,8,15)),
                    knots=generator.normal(size=(3,3,15)))
        scaled = dilate(plan,1.1)
        clock = np.linspace(0.,1.,51)
        original = sample(plan['coeff'],plan['durations'],clock)
        slower = sample(scaled['coeff'],scaled['durations'],clock*1.1)
        np.testing.assert_allclose(slower,original/1.1**np.arange(3)[None,:,None],atol=1e-11)
        np.testing.assert_array_equal(plan['knots'][:,0],scaled['knots'][:,0])

    def test_centered_spatial_turn_preserves_span_and_offsets(self):
        from research.transport.flight import review_start,rotation
        first = np.array([-12.,0.,3.2])
        for scene in range(7504000,7504020):
            args = SimpleNamespace(base=scene,review=True,center_route=False)
            original,offset = review_start(args,0,first)
            args.center_route = True
            start,shift = review_start(args,0,first)
            end = start+np.array([24.,0.,0.])@rotation(args,0)
            np.testing.assert_allclose((start+end)/2,original-first+[0.,0.,3.2],atol=1e-12)
            np.testing.assert_array_equal(offset,shift)
            self.assertAlmostEqual(np.linalg.norm(start-end),24.)

    def test_preview_advances_commands_only_in_motion(self):
        from research.transport.flight import tracking
        commands = np.random.default_rng(74).normal(size=(240,3,4,3))
        fields = dict(commands=commands.copy(),corners=commands[:,0])
        nominal = tracking(fields,.19)
        advanced = tracking(fields,.19,3)
        np.testing.assert_array_equal(advanced[[0,-1]],nominal[[0,-1]])
        np.testing.assert_allclose(advanced[80:160],nominal[83:163],atol=1e-12)
        np.testing.assert_array_equal(fields['commands'],commands)

    def test_turn_spread_is_differential_and_replayed_per_carrier(self):
        from research.transport.flight import hold_span, spread_turns, tracking
        clock = np.arange(1501)*.008
        plan = dict(shape=np.zeros((36,3)),durations=np.full(24,.5))
        plan['shape'][[0,5,30,35],1] = [.4,.4,-.4,-.4]
        correction = spread_turns(plan,clock,np.zeros((len(clock),3)))
        fields = dict(commands=np.zeros((len(clock),3,4,3)),corners=np.zeros((len(clock),4,3)))
        commands = tracking(fields,.18,3,correction)
        np.testing.assert_allclose(commands[:,2].sum(1),0.,atol=1e-12)
        np.testing.assert_array_equal(commands[[0,-1]],0.)
        self.assertGreater(commands[172,2,0,1],.44)
        self.assertLess(commands[922,2,2,1],-.44)
        plan['shape'][[0,5,30,35],0] = [-.4,.4,-.4,.4]
        common = np.zeros((len(clock),3))
        common[:,2] = .3
        sustained = hold_span(plan,clock,common)
        np.testing.assert_allclose(sustained.mean(1),common)
        np.testing.assert_array_equal(sustained[[0,-1],:,:2],0.)
        np.testing.assert_allclose(sustained[500,0],[-.4,.4,.3])

    def test_rotated_mirrored_flight_preserves_corner_mapping(self):
        from research.transport.flight import flight_tables
        from research.transport.mission import rotation
        random = np.random.default_rng(123)
        plan = dict(commands=random.normal(size=(3,3,4,3)),reference=random.normal(size=(3,3,3)),
                    force=random.normal(size=(3,4,3)))
        config = SimpleNamespace(count=2,base=7302220,review=True)
        data = flight_tables(plan,config,np.arange(628))
        for slot in range(2):
            matrix = rotation(config,slot)
            for values,key in zip(data,('commands','reference','force')):
                expected = plan[key].copy()
                if slot:
                    if key!='reference':
                        expected = expected[...,[2,3,0,1],:]
                    expected[...,1] *= -1
                np.testing.assert_allclose(values[625:,slot]@matrix.T,expected,atol=1e-12)

    def test_shared_clock_mirror_does_not_depend_on_batch(self):
        from research.transport.flight import flight_tables
        random = np.random.default_rng(74)
        plan = dict(commands=random.normal(size=(8,3,4,3)),reference=random.normal(size=(8,3,3)),
                    force=random.normal(size=(8,4,3)))
        clock = np.arange(660)*.008
        whole = flight_tables(plan,SimpleNamespace(count=2,base=7300000),clock)
        single = flight_tables(plan,SimpleNamespace(count=1,base=7300001),clock)
        for first,second in zip(whole,single):
            np.testing.assert_array_equal(first[:,1],second[:,0])
        commands,reference,forces = whole
        np.testing.assert_array_equal(reference[:,0,:,1],-reference[:,1,:,1])
        np.testing.assert_array_equal(commands[:,0,:,0,1],-commands[:,1,:,2,1])
        np.testing.assert_array_equal(forces[:,0,1,2],forces[:,1,3,2])
        np.testing.assert_array_equal(commands[625,0],plan['commands'][0])
        np.testing.assert_array_equal(commands[-1,0],plan['commands'][-1])

    def test_diagnostic_cannot_unlock_loaded(self):
        from research.common.runtime import write, save_csv
        from research.transport.flight import development_pass
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root/'episodes/empty-paper-circle-test'
            folder.mkdir(parents=True)
            config = dict(mode='empty',route='paper-circle',level=1,planner='dynamic-minco',variant='sustained',
                          count=2,ms=2,lead=.19,base=7302000)
            write(folder/'config.json',config)
            write(folder/'audit.json',dict(rejected=[]))
            save_csv(folder/'episodes.csv',[dict(slot=slot,passed=1,rms=.07) for slot in range(2)])
            self.assertIsNone(development_pass(root,'empty','paper-circle',1,'sustained',.19))

    def test_circle_upgrade_requires_matching_scenes_and_joint_success(self):
        from research.common.runtime import write, save_csv
        from research.transport.flight import circle_review_pass
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def eligible():
                return circle_review_pass(root,'empty','wide',.19,'allocated',3,False)
            for base,ms,count in ((7303220,2,10),(7503100,2,10),(7503110,2,10),(7503100,1,5)):
                self.assertFalse(eligible())
                folder = root/'episodes'/f'empty-paper-circle-{base}-{ms}'
                folder.mkdir(parents=True)
                write(folder/'config.json',dict(mode='empty',route='paper-circle',level=2,planner='dynamic-minco',
                      method='allocated',variant='wide',base=base,ms=ms,count=count,lead=.19,preview=3,review=base>=7500000))
                write(folder/'audit.json',dict(rejected=[]))
                write(folder/'predictions.json',{key:dict(cases=count,rejected=[]) for key in ('planned','measured')})
                np.savez(folder/'plan.npz',durations=np.array([1.]))
                scenes = [dict(scene=base+slot) for slot in range(count)]
                write(folder/'scenes.json',scenes)
                records = [dict(slot=slot,passed=1,rms=.12,common_reached=228,**scene) for slot,scene in enumerate(scenes)]
                save_csv(folder/'episodes.csv',records)
            self.assertTrue(eligible())
            self.assertFalse(circle_review_pass(root,'empty','wide',.19,'allocated',3,False,level=3))
            self.assertFalse(circle_review_pass(root,'empty','wide',.19,'allocated',3,False,attachment_profile='D'))
            self.assertFalse(circle_review_pass(root,'empty','wide',.19,'allocated',3,False,shared_nodes=True))
            records[0]['passed'] = records[1]['passed'] = 0
            (folder/'episodes.csv').unlink()
            save_csv(folder/'episodes.csv',records)
            self.assertFalse(eligible())
            records[0]['passed'] = 1
            (folder/'episodes.csv').unlink()
            save_csv(folder/'episodes.csv',records)
            self.assertTrue(eligible())
            scenes[0]['mirror'] = True
            write(folder/'scenes.json',scenes)
            self.assertFalse(eligible())

    def test_payload_trim_uses_only_matched_mirrored_development(self):
        from research.common.runtime import write, save_csv
        from research.transport.flight import development_correction
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root/'episodes/loaded-figure-eight-test'
            folder.mkdir(parents=True)
            config = dict(mode='loaded',variant='smootharc',level=2,method='sharing',ms=2,count=2,
                          review=False,shared_nodes=True,lead=.18,preview=3,preopen=False,attachment_profile='D')
            clock = np.arange(251)*.008
            plan = dict(durations=np.array([2.]))
            np.savez(folder/'plan.npz',correction=np.zeros((len(clock),3)),**plan)
            save_csv(folder/'episodes.csv',[dict(slot=slot,passed=1) for slot in range(2)])
            trace = np.zeros((624+len(clock),2,48))
            trace[624:,:,7] = [.1,-.1]
            trace[624:,:,8] = -.187
            np.savez(folder/'trace.npz',data=trace)
            for base in (7412200,7522200):
                write(folder/'config.json',dict(config,base=base))
                with self.assertRaises(ValueError):
                    development_correction(root,plan,clock,'loaded',True)
            write(folder/'config.json',dict(config,base=7322200))
            correction,source = development_correction(root,plan,clock,'loaded',True)
            self.assertEqual(source,str(folder))
            np.testing.assert_allclose(correction[[0,-1]],0.)
            np.testing.assert_allclose(correction[125],[0.,-.24*5.1*.1,0.])
            with self.assertRaises(AssertionError):
                development_correction(root,dict(durations=np.array([3.])),clock,'loaded',True)
            horizontal,_ = development_correction(root,plan,clock,'loaded',False)
            np.testing.assert_array_equal(horizontal,0.)

    def test_braking_preserves_entry_and_rejects_changed_reference(self):
        from unittest.mock import patch
        from research.transport.braking import braking_correction
        reference = dict(durations=np.full(10,.4))
        plan = dict(reference,correction=np.zeros((501,3)))
        trace = np.zeros((751,6))
        trace[:,1] = .1
        with patch('research.transport.braking.response',return_value=np.ones(125)), \
             patch('research.transport.braking.pair',return_value=(plan,trace)):
            correction = braking_correction(None,reference)
            np.testing.assert_array_equal(correction[:251],0.)
            np.testing.assert_array_equal(correction[-1],0.)
            np.testing.assert_array_equal(correction[:,[0,2]],0.)
            self.assertLess(correction[:,1].min(),0.)
            with self.assertRaises(AssertionError):
                braking_correction(None,dict(durations=np.full(10,.41)))

    def test_arx_rejects_wrong_probe_source(self):
        from research.common.runtime import write
        from research.transport.identify import identify
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for net, mode, route in [('msd','loaded','probe'), ('hybrid','empty','probe'), ('hybrid','loaded','hover')]:
                write(folder/'config.json',dict(net=net, mode=mode, route=route))
                with self.assertRaisesRegex(ValueError,'Expected hybrid loaded probes'):
                    identify(folder,'loaded',folder)

    def test_projected_wrench_preserves_force(self):
        from research.transport.dynamic import project_moment
        random = np.random.default_rng(413)
        arms = random.normal(size=(10,4,3))
        forces = random.normal(size=(10,4,3))
        torque = random.normal(size=(10,3))
        allocated = project_moment(arms,forces,torque)
        np.testing.assert_allclose(allocated.sum(1),forces.sum(1),atol=1e-12)
        np.testing.assert_allclose(np.cross(arms,allocated).sum(1),torque,atol=1e-12)

    def test_redistribution_reduces_peak_without_changing_wrench(self):
        from research.transport.dynamic import redistribute
        arms = np.broadcast_to(ARMS,(90,4,3))
        force = np.zeros_like(arms)
        force[:,:,2] = [1.85,1.35,1.35,1.85]
        torque = np.cross(arms,force).sum(1)
        result = redistribute(arms,force,torque,.016)
        self.assertLess(np.linalg.norm(result,axis=-1).max(),1.8)
        np.testing.assert_allclose(result.sum(1),force.sum(1),atol=1e-12)
        np.testing.assert_allclose(np.cross(arms,result).sum(1),torque,atol=1e-12)

    def test_plan_boundary_excludes_future_measurements(self):
        from research.transport.prediction import inputs
        random = np.random.default_rng(12)
        trace = random.normal(size=(128,394))
        contact = random.normal(size=(128,7))
        initial,command = inputs(trace,np.zeros(3),contact,2,4,False)
        trace[3:,:84] += 3.
        trace[3:,96:] -= 1.
        contact[3:] *= 3.
        second,other = inputs(trace,np.zeros(3),contact,2,4,False)
        np.testing.assert_array_equal(initial[2],second[2])
        np.testing.assert_array_equal(command,other)

    def test_one_second_without_state_updates(self):
        state = np.arange(30,dtype=float)[:,None,None]**2
        inputs = np.full_like(state,2.)
        model = np.array([[2.],[-1.],[0.],[1.]])
        np.testing.assert_array_equal(forecast_errors(state,inputs,model),np.zeros((4,1,1)))
        state[12] += 1.
        state[26] -= 3.
        np.testing.assert_array_equal(forecast_errors(state,inputs,model).ravel(),[3.,0.,0.,0.])
        with self.assertRaises(ValueError):
            forecast_errors(state[:26],inputs[:26],model)


@unittest.skipUnless((CACHE/'lib/include/gcopter/minco.hpp').exists(), 'External MARTS headers required')
class FourCarrierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.binary = Path(cls.directory.name)/'minco'
        build(cls.binary)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    @unittest.skipUnless((CACHE/'export').exists(), 'External MARTS exporter required')
    def test_four_cables(self):
        params = paper_config(.2,525.)
        params.update(DroneNum=4,MinDistance=1.,RelCostTol=1e-5)
        curve = plan([[0,0,2],[3,0,2],[6,0,2]],params)
        self.assertEqual(curve.sample([0.])['force'].shape,(1,4,3))
        self.assertLess(curve.audit()['max_balance_N'],.1)

    def test_author_geometry_and_gradient(self):
        path,times = geometry(self.binary,'paper-circle',3.2)
        self.assertEqual(len(times),14)
        np.testing.assert_allclose(path[2,0],[1.3,-.25,3.2])
        np.testing.assert_allclose(path[2,1],[0.,3.2,0.])
        problem = Problem(self.binary,'paper-circle',3,.6,ARMS*.4,True,True)
        try:
            random = np.random.default_rng(103)
            vector = problem.initial+random.normal(0.,.02,len(problem.initial))
            direction = random.normal(size=len(vector))
            _,gradient = problem.evaluate(vector)
            delta = direction*1e-5
            finite = (problem.evaluate(vector+delta)[0]-problem.evaluate(vector-delta)[0])/2e-5
            np.testing.assert_allclose(gradient@direction,finite,rtol=1e-4,atol=1e-6)
        finally:
            problem.solver.close()

    def test_entry_retiming_retains_knots_and_jerk_continuity(self):
        from research.transport.dynamic import retime_entry
        states,duration = geometry(self.binary,'paper-circle',3.5)
        knots = np.pad(states,((0,0),(0,0),(0,12)))
        plan = retime_entry(self.binary,dict(knots=knots,durations=duration),1.02)
        np.testing.assert_allclose(plan['knots'][:,0],knots[:,0])
        np.testing.assert_allclose(plan['durations'][5:],duration[5:])
        for index,interval in enumerate(plan['durations'][:-1]):
            for order in range(4):
                derivative = np.polynomial.polynomial.polyder(plan['coeff'],order,axis=1)
                left = np.polynomial.polynomial.polyval(interval,derivative[index])
                np.testing.assert_allclose(left,derivative[index+1,0],atol=1e-6)

    def test_local_bend_retiming_keeps_positions_and_chain_rule(self):
        from research.transport.dynamic import retime_bends
        states,duration = geometry(self.binary,'figure-eight',3.5)
        knots = np.pad(states,((0,0),(0,0),(0,12)))
        nominal = dict(knots=knots,durations=duration)
        plan = retime_bends(self.binary,nominal,[3,15],[.08,.08],1.)
        np.testing.assert_array_equal(plan['knots'][:,0],knots[:,0])
        np.testing.assert_allclose(plan['knots'][[3,15],1],knots[[3,15],1]/.92)
        np.testing.assert_allclose(plan['knots'][[0,9,21,-1]],knots[[0,9,21,-1]],atol=1e-12)
        phase = duration[3]
        scale = 1.-.08*np.cos(np.pi*phase/2)**2
        expected = knots[4,2]/scale**2-.04*np.pi*np.sin(np.pi*phase)*knots[4,1]/scale**3
        np.testing.assert_allclose(plan['knots'][4,2],expected)
        time = np.r_[0.,plan['durations'].cumsum()]
        np.testing.assert_allclose(sample(plan['coeff'],plan['durations'],time),plan['knots'],atol=1e-7)
        with self.assertRaisesRegex(ValueError,'time order'):
            retime_bends(self.binary,nominal,[3],[1.],1.)

    def test_weak_bend_commands_keep_endpoints_and_clock(self):
        from research.transport.flight import turn_shift
        plan = dict(durations=np.full(24,.48))
        clock = np.arange(1441)*.008
        for variant,axis,advance,peak in [('heave',2,.16,1.6),('inward',1,.24,2.)]:
            shift = turn_shift(plan,clock,variant)
            np.testing.assert_array_equal(shift[[0,-1]],0.)
            np.testing.assert_array_equal(np.delete(shift,axis,axis=2),0.)
            indices = np.rint((plan['durations'].cumsum()[[2,14]]-advance)/.008).astype(int)
            np.testing.assert_allclose(shift[indices,0,axis],-peak*.16**2)
            np.testing.assert_allclose(shift[indices,2,axis],peak,atol=.006)

    def test_common_corridor_not_fitted_to_speed(self):
        from research.transport.mission import corridor,progress
        for route in ('paper-circle','spatial','figure-eight'):
            points = corridor(self.binary,route,1)
            np.testing.assert_allclose(points,corridor(self.binary,route,2),atol=1e-9)
            self.assertEqual(progress(points,points,False),len(points))
            self.assertLess(progress(points[::2],points,False),len(points))

    def test_force_and_failure_cutoff(self):
        problem = Problem(self.binary,'spatial',2,.4,ARMS*.4,True)
        try:
            coeff = problem.solver.forward(problem.times,problem.states)
            problem.solver.send([0])
        finally:
            problem.solver.close()
        route = dict(coeff=coeff,durations=problem.times)
        knots = np.r_[0.,problem.times.cumsum()]
        np.testing.assert_allclose(sample(coeff,problem.times,knots)[:,:,:3],problem.states[:,:,:3],atol=1e-7)
        args = SimpleNamespace(mode='empty',count=2,method='inverse',lean=1.12,planner='joint-minco',route='spatial',level=2)
        seconds = np.arange(0.,knots[-1]+7.1,.008)
        commands,path,forces = tables(route,args,seconds)
        np.testing.assert_allclose(path[:,0,:,1],-path[:,1,:,1])
        np.testing.assert_allclose(forces.sum(2),.4*(path[:,:,2]+[0.,0.,9.81]),atol=1e-7)
        np.testing.assert_allclose(commands[:,0,:,0,1],-commands[:,1,:,2,1],atol=1e-7)
        trace = np.zeros((len(seconds),48))
        trace[:,39:48] = path[:,0].reshape(len(seconds),9)
        trace[:,:6] = trace[:,39:45]
        trace[:,6:12] = trace[:,:6]
        trace[:,14] = 1.
        trace[700:,30] = 1.
        result = score(trace,route,args)
        self.assertEqual(result['passed'],0)
        self.assertEqual(result['difficulty'],0)
        self.assertLess(result['reached'],result['required'])
        self.assertIsNone(result['rms'])
        self.assertIsNone(result['terminal'])
        self.assertEqual(result['delivered'],1)
        args.mode = 'loaded'
        trace[:,8] -= .187
        self.assertEqual(score(trace,route,args)['delivered'],1)
        trace[701:,37] = 1.
        self.assertEqual(score(trace,route,args)['delivered'],0)
        args.ms = 2
        samples = np.ones((4*len(trace),2))
        samples[2801,0] = .06
        result = score(trace,route,args,support=samples)
        self.assertEqual((result['passed'],result['arrived']), (0,1))
        samples[-2,1] = 0.
        self.assertEqual(score(trace,route,args,support=samples)['arrived'],0)
        args.rate_limited = True
        args.base = 7361000
        route['corridor'] = path[624:700:10,0,0].copy()
        trace = np.pad(trace,((0,0),(0,172)))
        trace[:,30:39] = 0.
        trace[:,17] = 1.962
        trace[700:,216] = .144
        self.assertEqual(score(trace,route,args)['first_slew'],0)
        trace[700:,216] = .19
        result = score(trace,route,args)
        self.assertEqual((result['first_slew'],result['passed'],result['arrived']),(701,0,1))
        self.assertIsNone(result['rms'])
