import unittest
from types import SimpleNamespace
import numpy as np
import torch

from research.capture.autonomous.dynamic import Approach, Tracker, Sensor, initialize, intercept, hover_ticks


class DynamicPickup(unittest.TestCase):
    def test_vertical_change_rejoins_without_jump(self):
        from research.capture.autonomous.dynamic import vertical_retarget
        clock = np.arange(751)*.008
        change = vertical_retarget(clock,2.4,-.8,-.3)
        np.testing.assert_allclose(change[[0,-1]],0.,atol=1.e-10)
        np.testing.assert_allclose(change[300],[-.8,-.3,0.],atol=1.e-10)
        self.assertIsNone(vertical_retarget(clock,1.,-.8,-.3))

    def test_deadline_retains_braking_plan(self):
        from research.capture.autonomous.run import Mission
        mission = Mission(SimpleNamespace(forest=None))
        mission.suffix = object()
        mission.forecasts = [{}]
        plan = dict(forest_entry=100,turns={},reference=np.ones((200,3,3)))
        mission.install_suffix(52,[plan],None,None,None,None)
        self.assertEqual(mission.forecasts[0]['suffix_error'],'deadline')
        np.testing.assert_array_equal(plan['reference'],1.)

    def test_mapped_hover_rounds_up(self):
        from concurrent.futures import Future
        for seconds,steps in ((.8,100),(.801,101)):
            future = Future()
            future.set_result([dict(ready_s=seconds)])
            self.assertEqual(len(list(hover_ticks(future,True))),steps)

    def test_imm_mixing_and_label_isolation(self):
        from research.capture.autonomous.dynamic import IMM
        outputs = []
        for poison in (float('nan'),1.e20):
            case = dict(id=9876,center=[-10.,-11.7,3.2],motion=[1.,0.,0.],label=poison,
                        shape=poison,mass_kg=poison,dimensions=poison,released=poison)
            sensor,tracker = initialize(case)
            self.assertIsInstance(tracker,IMM)
            self.assertLess(tracker.mu[1],.01)
            case.update(center=poison,motion=poison,az=poison,future=poison)
            request = intercept(dict(start=np.array([0.,-23.,2.56]),yaw=0.),tracker)
            for tick in range(1,151):
                stamp = tick*.02
                sensor.sample(stamp,np.array([stamp-10.,-11.7,3.2-.08*stamp**2]))
                sensor.deliver(stamp,tracker)
            self.assertGreater(tracker.mu[1],.95)
            self.assertAlmostEqual(tracker.mu.sum(),1.)
            state,cov = tracker.predict(4.)
            self.assertGreaterEqual(np.linalg.eigvalsh(cov).min(),-1.e-10)
            outputs.append([value.tobytes() for value in (state,cov,tracker.mu,request['target'],request['drift'])])
        self.assertEqual(*outputs)

    def test_ballistic_causality(self):
        request = dict(start=np.array([0.,-23.,2.56]),yaw=0.)
        case = dict(id=9876,center=[-10.,-11.7,5.7],motion=[1.,0.,.545],az=-.15)
        sensor,tracker = initialize(case)
        expected = intercept(request,tracker)
        for key in ('mass_kg','dimensions','shape','released','motion','center','az'):
            case[key] = np.nan
        sensor.sample(.02,np.full(3,np.nan))
        sensor.deliver(.001,tracker)
        self.assertLess(tracker.stamp,-.041)
        self.assertAlmostEqual(expected['accel'],-.15,delta=.01)
        for key,value in intercept(request,tracker).items():
            np.testing.assert_array_equal(value,expected[key])

    def test_physics_ticks_during_planning(self):
        from concurrent.futures import Future
        pending = Future()
        sensor = Sensor(42)
        tracker = Tracker(True)
        for tick in hover_ticks(pending):
            if tick%5==0:
                sensor.sample(tick*.008,np.full(3,tick*.008))
            sensor.deliver(tick*.008,tracker)
            if tick==40:
                pending.set_result(True)
        self.assertEqual(tick,40)
        self.assertLessEqual(tracker.stamp,.32-.042)
        self.assertGreater(tracker.stamp,.15)
        with self.assertRaises(TimeoutError):
            list(hover_ticks(Future()))

    def test_ballistic_correction_keeps_prefix(self):
        tracker = Tracker(True)
        for stamp in np.arange(-200,300)*.02:
            tracker.observe(stamp,np.array([stamp,0.,10.-.07*stamp**2]))
        approach = Approach([(Sensor(1),tracker)])
        observer = SimpleNamespace(target=torch.zeros(1,3),target_vel=torch.zeros(1,3),target_age=torch.zeros(1))
        command = torch.zeros(1600,1,3,4,3)
        path = torch.zeros(1600,1,3,3)
        plan = dict(turns={},mid=7.,entry=1550,frame=np.eye(3),speed=4.9,aim=np.array([10.,0.,3.30]),
                    reference=np.zeros((1600,3,3)))
        approach.step(750,observer,[plan],command,path,command.clone(),torch.zeros(1600,1,4,3))
        self.assertFalse(command[:766].any())
        self.assertAlmostEqual(np.linalg.norm(approach.events[0]['delta']),.15)
        self.assertLessEqual(command[:,:,2].abs().max(),.55)

    def test_only_position_crosses_sensor_boundary(self):
        def run(poison):
            case = dict(id=12345,center=[-10.,-11.7,3.2],motion=[1.,0.,0.],mass_kg=poison,
                        dimensions=[poison]*3,released=poison,shape=poison)
            approach = Approach([initialize(case)])
            case.update(motion=[poison]*3,center=[poison]*3)
            observer = SimpleNamespace(target=torch.zeros(1,3),target_vel=torch.zeros(1,3),target_age=torch.zeros(1))
            command = torch.zeros(1600,1,3,4,3)
            path = torch.zeros(1600,1,3,3)
            force = torch.zeros(1600,1,4,3)
            plan = dict(turns={},mid=7.,entry=1550,frame=np.eye(3),speed=4.9,aim=np.array([0.,-11.7,3.2]),
                        reference=np.zeros((1600,3,3)))
            for tick in range(1,125):
                samples = torch.full((4,1,25),poison)
                samples[:,0,12:15] = torch.tensor([-10.,-11.7,3.2])
                samples[:,0,12] += (tick-1)*.008+torch.arange(4)*.002
                approach.sample(tick,samples[:,:,12:15])
            approach.step(125,observer,[plan],command,path,command.clone(),force)
            self.assertEqual(len(approach.events),1)
            self.assertFalse(command[:141].any())
            self.assertTrue(command[141:].any())
            return [value.numpy().tobytes() for value in (observer.target,observer.target_vel,command,path,force)]
        self.assertEqual(run(float('nan')),run(1.e20))

    def test_delayed_future_truth_isolation(self):
        request = dict(start=np.array([0.,-23.,2.56]),yaw=0.)
        base = dict(id=9876,center=[-10.,-11.7,3.2],motion=[1.,0.,0.])
        sensor,tracker = initialize(base)
        expected = intercept(request,tracker)
        for key in ('mass_kg','dimensions','shape','released','future','velocity','acceleration','motion','center'):
            base[key] = np.nan
        sensor.sample(.02,np.full(3,np.nan))
        sensor.deliver(.001,tracker)
        self.assertLessEqual(tracker.stamp,-.032)
        for key,value in intercept(request,tracker).items():
            np.testing.assert_array_equal(value,expected[key])

    def test_static_and_constant_acceleration(self):
        for accelerated in (False,True):
            tracker = Tracker(accelerated)
            self.assertRaises(ValueError,tracker.predict,0.)
            for stamp in np.arange(100)*.02:
                tracker.observe(stamp,np.ones(3)*(3.-accelerated*.2*stamp**2))
            state,cov = tracker.predict(3.)
            np.testing.assert_allclose(state[0],3.-accelerated*1.8,atol=1e-6)
            np.testing.assert_allclose(state[1],-accelerated*1.2,atol=1e-6)
            self.assertGreater(cov[0,0],0.)
            self.assertFalse(tracker.ready(3.))

    def test_measurement_only(self):
        sensor = Sensor(82)
        tracker = Tracker()
        for stamp in np.arange(100)*.02:
            sensor.sample(stamp,np.array([stamp,0.,3.]))
        sensor.deliver(1.,tracker)
        self.assertLessEqual(tracker.stamp,.958)
        self.assertLess(abs(tracker.predict(1.)[0][1,0]-1.),.02)
