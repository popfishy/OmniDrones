import unittest

import numpy as np

from research.transport.payload_cases import SPLITS, payload_batch, physical_config


class PayloadCasesTest(unittest.TestCase):
    def test_balanced_and_paired(self):
        base,count = SPLITS['test']
        cases = payload_batch('test',base,count)
        self.assertEqual(cases[:18],payload_batch('test',base,9)+payload_batch('test',base+9,9))
        self.assertEqual([case for case in cases if case['paired']],cases[:18])
        for group in range(9):
            members = [case for case in cases if case['group']==group]
            self.assertEqual(len(members),10)
            for case in members:
                self.assertLessEqual(np.linalg.norm(case['offset']),.03)
                self.assertTrue(all(.35<=side<=.45 for side in case['dimensions']))
                self.assertTrue(.1<=case['mass_kg']<=.3)
                if case['shape']=='box':
                    self.assertGreaterEqual(np.ptp(case['dimensions']),.05)
                else:
                    self.assertEqual(np.ptp(case['dimensions']),0.)
        self.assertRaises(ValueError,payload_batch,'develop',base,9)
        new_base,new_count = SPLITS['retest']
        self.assertGreaterEqual(new_base,base+count)
        self.assertEqual(new_count,count)
        self.assertEqual([case['group'] for case in payload_batch('retest',new_base,new_count)],
                         [case['group'] for case in cases])

    def test_physics_slot_not_nominal(self):
        config = dict(payload_mass=.2,payload_scenarios=payload_batch('check',7700000,9))
        actual = physical_config(config,8)
        self.assertEqual((actual['shape'],actual['payload_mass']),('sphere',.3))
        self.assertEqual(config['payload_mass'],.2)

    def test_route_assignments_must_be_complete_and_paired(self):
        from research.transport.payload_series import assignments, summarize
        batches = {}
        for key in assignments('test'):
            observer,base,ms,stress = key
            cases = payload_batch('test',base,9)
            records = [dict(passed=1,arrived=1,scene=case['id'],mass_error_g=0.,tip=.09,
                            group=case['group'],rms=.15) for case in cases]
            batches[key] = None,records,cases
        self.assertEqual(len(batches),14)
        result = summarize(batches,'test')
        self.assertTrue(result['accepted'])
        self.assertEqual(result['common'],18)
        self.assertEqual(result['paired_2ms'],18)
        self.assertEqual(result['S4-2-none']['count'],90)
        self.assertEqual(result['S0-2-none']['count'],18)
        first = batches['S4',7720000,1,'none'][1]
        for item in first[:3]:
            item['rms'] = ''
        result = summarize(batches,'test')
        self.assertFalse(result['accepted'])
        self.assertEqual(result['S4-1-none']['rmse_m'],[.15,None])
        for item in first[:3]:
            item.update(rms=.15,mass_error_g=40.)
        self.assertFalse(summarize(batches,'test')['accepted'])
        for item in first[:3]:
            item.update(mass_error_g=0.)
        for base in (7720000,7720009,7720018):
            batches['S4',base,2,'none'][1][0]['passed'] = 0
        self.assertFalse(summarize(batches,'test')['accepted'])
        batches['S4',7720000,1,'none'][2][1]['mass_kg'] = .21
        self.assertRaises(ValueError,summarize,batches,'test')
        batches.pop(('S4',7720000,1,'none'))
        self.assertRaises(ValueError,summarize,batches,'test')

    def test_acceptance_requires_all_routes_and_selected_settings(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from research.transport.payload_series import acceptance, run
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertRaises(ValueError,acceptance,root,root)
            self.assertFalse((root/'diagnostics'/'selected.json').exists())
            self.assertRaises(ValueError,run,root,'paper-circle','marginarc','sharing',root,'test','response')
