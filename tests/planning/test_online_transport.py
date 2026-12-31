import unittest
from unittest.mock import Mock
from types import SimpleNamespace

import numpy as np
import torch

from research.capture.autonomous.calibrate import arrival
from research.capture.autonomous.forest import BOUNDS,MARGIN
from research.capture.autonomous.online import Dispatcher
from research.capture.autonomous.review import distinct_flight
from research.capture.autonomous.splice import ConfigurationSearch,clearance,replan,valid_goal
from research.capture.autonomous.viewport import intersect
from research.capture.stage7.reference import DT


class OnlineTransportTest(unittest.TestCase):
    def setUp(self):
        self.trees = ((2.,4.,.3,0.,0.),)
        self.check = ConfigurationSearch(self.trees,[[1.52,1.52]],MARGIN,BOUNDS)
        path = np.zeros((1500,3,3))
        path[:,0,0] = (np.arange(len(path))-800)*DT*1.6
        path[:,1,0] = 1.6
        command = np.repeat(path[:,:,None],4,axis=2)
        force = np.zeros_like(command[:,0])
        force[:,:,2] = .15*9.81
        self.ref = path,command,np.ones(len(path),bool),np.zeros(len(path)),force,np.full((len(path),2),1.25)
        self.origin = np.array([0.,0.,3.2,0.])

    def test_goal_and_sweep(self):
        self.assertFalse(valid_goal(self.check,np.array([2.,4.,3.2])))
        self.assertFalse(valid_goal(self.check,np.array([1.,0.,4.51])))
        self.assertFalse(valid_goal(self.check,np.array([20.,0.,3.])))
        self.assertTrue(valid_goal(self.check,np.array([1.,0.,2.8])))
        self.assertLess(clearance(self.check,np.array([[0.,4.],[4.,4.]]),np.zeros(2),np.full((2,2),.93)),0.)

    def test_nonzero_turn(self):
        goal = np.array([-3.,1.,3.55])
        old = tuple(array[800:] for array in self.ref)
        result,event = replan(self.trees,self.origin,old,goal,.18,np.zeros(2))
        self.assertEqual(event['status'],'ready')
        for previous,current in zip(old,result):
            np.testing.assert_allclose(previous[0],current[0])
        np.testing.assert_allclose(result[0][-1,0]+self.origin[:3],goal,atol=1e-6)
        self.assertGreater(event['margin'],0.)
        self.assertLessEqual(np.abs(np.diff(result[5],axis=0)).max(),.2*DT)

    def test_world_frame_retarget_beyond_legacy_bounds(self):
        old = tuple(array[800:] for array in self.ref)
        goal = np.array([3.,26.,3.2])
        origin = self.origin.copy()
        origin[1] = 21.
        result,event = replan(self.trees,origin,old,goal,.18,np.zeros(2),bounds=(20.,29.))
        self.assertEqual(event['status'],'ready')
        np.testing.assert_allclose(result[0][-1,0]+origin[:3],goal,atol=1e-6)

    def test_hold(self):
        old = tuple(array[800:] for array in self.ref)
        result,event = replan(self.trees,self.origin,old,None,.24,np.zeros(2),True)
        self.assertEqual(event['status'],'ready')
        self.assertGreater(result[0][-1,0,0],0.)
        np.testing.assert_allclose(result[0][-1,1:],0.,atol=1e-6)

    def test_request_precedence(self):
        queue = Dispatcher.__new__(Dispatcher)
        queue.pool = Mock()
        queue.capture = False
        queue.pending,queue.waiting,queue.events = {},{},[]
        queue.cases = [dict(start=self.origin[:3],yaw=0.,goal=[1.,0.,3.2])]
        queue.refs,queue.columns,queue.checks = [self.ref],[self.trees],[self.check]
        observer = SimpleNamespace(outage=False,mass=torch.tensor([.2]),offset=torch.zeros(1,2))
        queue.request(700,0,[1.,0.,3.2],observer)
        queue.request(701,0,[2.,4.,3.2],observer)
        self.assertEqual(queue.pending[0][0]['id'],0)
        queue.request(702,0,[4.,1.,3.2],observer)
        self.assertEqual(queue.events[0]['status'],'superseded')
        self.assertEqual(queue.pending[0][0]['id'],2)
        observer.outage = True
        queue.request(703,0,[5.,1.,3.2],observer)
        self.assertEqual(queue.events[-1]['status'],'unavailable')

    def test_shuttle_is_not_distinct(self):
        events = [dict(status='switched',previous_goal=[0.,0.,3.2],goal=[10.*(index%2),0.,3.2],
                       position=[index*2.,index*2.,3.2],kind='global',actual_speed=1.) for index in range(10)]
        self.assertFalse(distinct_flight(events))
        for index,event in enumerate(events):
            event['goal'] = [5.*(index%5),5.*(1+index//5),3.2]
        self.assertTrue(distinct_flight(events))

    def test_lost_measurement_discards_pending_plan(self):
        queue = Dispatcher.__new__(Dispatcher)
        queue.args = SimpleNamespace(interactive=False)
        queue.capture = True
        queue.schedule,queue.waiting = {},{}
        queue.pool = Mock()
        queue.cases = [dict(start=self.origin[:3],yaw=0.)]
        queue.refs,queue.columns,queue.checks = [self.ref],[self.trees],[self.check]
        event = dict(slot=0,tick=700,switch=775,target=[4.,1.,3.2],hold=False,status='pending')
        future = Mock()
        future.result.return_value = (self.ref,dict(wall_s=.04,status='ready'))
        queue.events,queue.pending = [event],{0:(event,future)}
        env = SimpleNamespace(fail=torch.zeros(1,8),net_velocity=torch.zeros(1,3))
        observer = SimpleNamespace(outage=False,lost=[True],ready=[True],center=torch.zeros(1,3),
                                   velocity=torch.zeros(1,3),mass=torch.tensor([.2]),offset=torch.zeros(1,2))
        def step(tick):
            queue.step(tick,env,observer,torch.zeros(800,1,3,3),None,None,None,None)
        step(775)
        self.assertEqual(event['status'],'waiting_measurement')
        self.assertFalse(queue.pending)
        observer.lost,observer.ready = [False],[False]
        step(776)
        queue.pool.submit.assert_not_called()
        observer.ready = [True]
        step(777)
        queue.pool.submit.assert_called_once()
        self.assertEqual(event['switch'],852)
        self.assertEqual(event['discarded'][0]['switch'],775)

    def test_arrival_must_remain_supported(self):
        data = np.zeros((314,26))
        data[:,15],data[:,25] = 1.,-.187
        case = dict(goal=[0.,0.,0.])
        self.assertTrue(arrival(data,case,[])['functional'])
        self.assertFalse(arrival(data,case,['collision'])['functional'])
        data[66,15] = 0.
        self.assertFalse(arrival(data,case,[])['functional'])

    def test_viewport_pick(self):
        point = intersect(np.array([2.,3.,20.]),np.array([2.,3.,10.]),3.2)
        np.testing.assert_allclose(point,[2.,3.,3.2])

    def test_measured_entrance(self):
        from research.capture.autonomous.through import entrance
        scene = dict(portals=[[-4.,-8.],[4.,-8.]],goal=[0.,8.])
        for sign in (-1.,1.):
            request = dict(start=np.array([0.,-25.,2.6]),target=np.array([2.*sign,-13.,3.2]))
            self.assertEqual(entrance(scene,request)[0],4.*sign)

    def test_joint_ready_but_over_wall_budget(self):
        queue = Dispatcher.__new__(Dispatcher)
        queue.args = SimpleNamespace(interactive=False)
        queue.schedule,queue.waiting = {},{}
        future = Mock()
        future.done.return_value = True
        future.result.return_value = (self.ref,dict(kind='joint',wall_s=1.201,status='ready'))
        event = dict(switch=1001)
        queue.events,queue.pending = [event],{0:(event,future)}
        queue.publish = Mock()
        queue.step(1001,None,None,None,None,None,None,None)
        self.assertEqual(event['status'],'expired')
        queue.publish.assert_not_called()
        self.assertFalse(queue.pending)

    def test_expired_worker_never_installs(self):
        queue = Dispatcher.__new__(Dispatcher)
        queue.args = SimpleNamespace(interactive=False)
        queue.schedule,queue.waiting,queue.events = {},{},[]
        future = Mock()
        future.done.return_value = False
        event = dict(switch=1001)
        queue.pending = {0:(event,future)}
        queue.step(1001,None,None,None,None,None,None,None)
        self.assertEqual(event['status'],'expired')
        future.cancel.assert_called_once()
        self.assertFalse(queue.pending)
