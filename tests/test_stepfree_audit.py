import collections
import json
import unittest

from stepfree_audit.report import HERE, KEYS, report, face_match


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
                         {'st-0150': 3, 'st-1821': 20, 'st-0412': 4})
        self.assertEqual(len({r['route'] for r in confirmed}), 27)
        changdong = [r for r in confirmed if r['station']=='st-0412']
        self.assertTrue(all(r['exit']=='1' for r in changdong))
        self.assertEqual(len({k for row in changdong for k in row['routes']}),6)
        for r in changdong:
            self.assertEqual(len(r['routes']),len(r['trains'].split(' / ')))
            self.assertTrue(any('local' in k for k in r['routes']))
            if r['line']=='1호선':
                self.assertTrue(any('express' in k for k in r['routes']))
        self.assertTrue(face_match('st-0412','1','노원',dict(line='line4',platform='노원')))
        self.assertFalse(face_match('st-0412','2','노원',dict(line='line4',platform='노원')))
        self.assertEqual(sum(r.get('replay', False) for r in rows), 9)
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
