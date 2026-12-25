import collections
import json
import unittest

from stepfree_audit.report import HERE, KEYS, report


class StepFreeTest(unittest.TestCase):
    def test_distinct_conditions(self):
        rows = json.loads((HERE/'rows.json').read_text('utf8'))
        self.assertEqual(len(rows), 449)
        self.assertEqual(len({tuple(r[k] for k in ['station', *KEYS]) for r in rows}), 449)
        self.assertEqual(len({r['station'] for r in rows}), 27)
        self.assertTrue(all(r['mode'] == '승강기 우선' for r in rows))
        self.assertEqual(report(rows), (HERE/'STATUS.md').read_text('utf8'))

    def test_no_false_promotions(self):
        rows = json.loads((HERE/'rows.json').read_text('utf8'))
        confirmed = [r for r in rows if r['reason'] == 'fixed']
        self.assertEqual(collections.Counter(r['station'] for r in confirmed),
                         {'st-0150': 3, 'st-1821': 20})
        self.assertEqual(len({r['route'] for r in confirmed}), 23)
        self.assertEqual(sum(r.get('replay', False) for r in rows), 13)
        # Moving the normal origin to the foot of the external stairs removed
        # the artificial indoor shortcut. Keep these six cases outstanding.
        door = [r for r in rows if r['station']=='st-1005' and r['exit']=='7']
        self.assertEqual(len(door), 6)
        self.assertTrue(all(r['reason']=='entry' and not r['outside'] and
                            'route' not in r and not r['replay'] for r in door))
        for r in rows:
            if r.get('replay'):
                self.assertEqual(r['reason'], 'potential')
                self.assertNotIn('route', r)
            if r['reason'] == 'separate':
                self.assertTrue(r['outside'] and r['inside'] and not r['compatible'])
