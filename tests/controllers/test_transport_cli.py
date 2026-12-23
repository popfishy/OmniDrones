import io
import unittest
from contextlib import redirect_stderr

from research.transport.run import parse_args


class TransportCliTest(unittest.TestCase):
    def test_baseline_matches_explicit_options(self):
        explicit = parse_args('straight --response .65 --relief 75 --net-tracking 1 --feedforward .18'.split())
        for preset in ('straight', 'baseline'):
            parsed = parse_args(['straight', '--config', preset])
            self.assertEqual(vars(parsed), dict(vars(explicit), config=preset))

    def test_route_and_cli_override(self):
        turn = parse_args('turn --relief 70 --config turn'.split())
        self.assertEqual((turn.response, turn.relief, turn.tip_preview, turn.level), (.65, 70, .08, 1))
        self.assertEqual(parse_args(['s', '--config', 's_curve']).level, 0)
        self.assertEqual(parse_args(['turn']).relief, 0.)

    def test_reject_incompatible_options(self):
        for args in ['s --config turn', 'turn --config turn --tip-preview .13',
                     'straight --record-scene 0', 'straight --config straight --independent']:
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                parse_args(args.split())
            self.assertEqual(error.exception.code, 2)
