"""Offline regression, no sensor archive, weights, or held-out list required."""
from hashlib import sha256
from pathlib import Path
import json
import unittest

HERE = Path(__file__).resolve().parents[1] / 'map_filter'


def read(name):
    return json.loads((HERE / name).read_text('utf8'))


def fingerprint(f):
    return sha256((HERE / f).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


class TestMapFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = read('metrics.json')
        cls.pc = read('pc.json')
        cls.ref = cls.q['reference']['display']

    def test_frozen(self):
        f = read('freeze.json')
        self.assertEqual(f['training'], read('../progress_lag/freeze.json')['train']['prior']['joint'])
        self.assertEqual(f['model'], read('../pace_transfer/portable.json')['digest'])
        self.assertEqual(self.q['freeze'], fingerprint('freeze.json'))
        for key, digest in f['inputs'].items():
            self.assertEqual(fingerprint(key), digest, key)

    def test_scopes(self):
        self.assertTrue(self.q['reusedDevelopment'])
        self.assertEqual(self.q['stationTracks'], 0)
        self.assertFalse(any(self.q[k] for k in ('fieldVerified', 'testOpened', 'adopted', 'graphPass')))
        self.assertTrue(self.pc['synthetic'])
        self.assertFalse(self.pc['fieldVerified'] or self.pc['accept'])
        self.assertEqual((self.pc['developmentPeople'], self.pc['developmentWalks']), (2, 26))

    def test_same_model_input_and_control(self):
        self.assertEqual(self.q['sensorParity'], dict(maxSpeedMps=0, maxHeadingRad=0))
        self.assertEqual(self.q['reference'], self.q['sameInputReference'])
        self.assertEqual(self.q['reference'], read('../progress_lag/metrics.json')['graph']['joint'])
        self.assertEqual([self.ref[k] for k in ('trips', 'marks', 'hit3', 'hit5', 'ends',
                         'episodes', 'recovered', 'afterHit')], [64, 1034, 886, 1004, 64, 12, 12, 130])
        self.assertEqual(self.pc['model'], read('freeze.json')['model'])
        self.assertEqual(self.pc['files']['particles.mjs'], fingerprint('particles.mjs'))

    def test_recovery_and_variance(self):
        expected = dict(primary=(864, 1005, 62), seed27=(863, 999, 60), seed28=(861, 988, 61),
                        noResample=(761, 933, 53))
        self.assertEqual(set(expected), set(self.q['arms']))
        for key, arm in self.q['arms'].items():
            r, delta = arm['display'], arm['paired']
            self.assertEqual((r['hit3'], r['hit5'], r['ends']), expected[key])
            for k in ('trips', 'marks', 'frames', 'after'):
                self.assertEqual(r[k], self.ref[k])
            self.assertEqual(r['episodes'] - r['recovered'], r['trips'] - r['ends'])
            self.assertEqual(sum(arm['errors'].values()), r['marks'] - r['hit5'])
            self.assertEqual(r['fast'] + r['missingFrames'] + r['missing'], 0)
            self.assertEqual(r['refreshes'] == 0, key == 'noResample')
            self.assertEqual(sum(delta[k] for k in ('improved', 'worse', 'stable')), 64)
            for m in ('3', '5'):
                self.assertEqual(delta[m]['gained'] - delta[m]['lost'], r['hit' + m] - self.ref['hit' + m])
        lo, hi = self.q['arms']['primary']['paired']['walkBootstrapPoints']
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)

    def test_posthoc_coverage(self):
        d = read('stages.json')
        self.assertTrue(d['postHoc'])
        self.assertFalse(d['fieldVerified'])
        for path, digest in d['inputs'].items():
            self.assertEqual(fingerprint(path), digest)
        for m, row in d['stages'].items():
            self.assertEqual(row['displayHit'], self.q['arms']['primary']['display']['hit' + m])
            self.assertEqual(row['targetHit'] - row['display'] + row['rescued'], row['displayHit'])
            self.assertEqual(sum(row[k] for k in ('missing', 'display', 'choice', 'uncovered', 'displayHit')), 1034)
            self.assertEqual(row['bankBefore'] - row['vanished'], row['bankAfter'])

    def test_pc_replay(self):
        pc = self.pc
        self.assertEqual((pc['stations'], pc['menus'], pc['finished'], pc['traceUsed']), (102, 204, 30, 61619))
        self.assertEqual(pc['stationPairs'], dict(better=59, tied=14, worse=29))
        for method, expected in [('baseline', (61619, 52538, 30636, 28899, 29252)),
                                 ('candidate', (50723, 49190, 34320, 32123, 33177))]:
            for k, hit5 in zip(('vector', 'optical', 'joint', 'plus', 'minus'), expected, strict=True):
                r = pc[method][k]
                self.assertEqual(r['hit5'], hit5)
                self.assertEqual(r['hit5'] + r['wrongDeck'] + r['far'] + r['missing'], 61619)
                self.assertEqual(r['missing'] + r['fast'], 0)
            groups = pc[method]['jointGroups']
            for k in ('n', 'wrongDeck', 'far', 'missing', 'hit5', 'hit3', 'last'):
                self.assertEqual(groups['hand'][k] + groups['pocket'][k], pc[method]['joint'][k])
                for kind in ('hand', 'pocket'):
                    self.assertEqual(sum(groups[kind + '-' + p][k] for p in ('slow', 'normal', 'fast')),
                                     groups[kind][k])

    def test_separate_connected_viewer(self):
        d = read('display.json')
        self.assertEqual(d['freeze'], fingerprint('display-lock.json'))
        for p, digest in read('display-lock.json').items():
            self.assertEqual(fingerprint(p), digest, p)
        self.assertTrue(d['postHoc'] and d['reusedDevelopment'])
        self.assertFalse(d['fieldVerified'] or d['graphPass'])
        for k, v in d['control']['display'].items():
            self.assertEqual(v, self.q['arms']['primary']['display'][k])
        s = d['candidate']['display']
        self.assertEqual((s['hit3'], s['hit5'], s['ends'], s['fast'], s['missing']), (721, 944, 55, 0, 0))
        self.assertEqual(d['candidate']['errors']['behind'], 74)

    def test_three_base_stations(self):
        d = read('base.json')
        self.assertTrue(d['synthetic'] and d['trainingReplay'])
        self.assertFalse(d['stationTracks'] or d['fieldVerified'])
        self.assertEqual(d['model'], self.pc['model'])
        for p, digest in d['files'].items():
            self.assertEqual(fingerprint(p), digest, p)
        self.assertEqual(set(d['stations']), {'st-0222', 'st-0205', 'st-0208'})
        for k, r in d['stations'].items():
            prior = read('../phone_motion/report.json')['stations'][k]
            self.assertEqual((r['digest'], r['origins']), (prior['digest'], prior['origins']))
            self.assertEqual(r['origins'], r['moving'])
            self.assertEqual(r['frames'], r['origins'] * 32)
            self.assertEqual(r['frames'], r['commanded'] + r['stopped'])
            self.assertEqual(r['missing'], 0)
        total = lambda key: sum(r[key] for r in d['stations'].values())
        self.assertEqual((total('origins'), total('frames'), total('rawBlocked'), total('blocked')),
                         (40, 1280, 462, 385))

    def test_pc_conflict_policy(self):
        d = read('conflict.json')
        self.assertEqual(d['previous'], fingerprint('pc.json'))
        self.assertTrue(d['synthetic'] and d['postHoc'])
        self.assertFalse(d['accept'] or d['fieldVerified'])
        self.assertEqual(d['stationPairs'], dict(better=44, tied=46, worse=12))
        actions = d['interventions']['all']
        modes = ('vector', 'optical', 'joint', 'plus', 'minus')
        for k, n in zip(modes, (61619, 57142, 34399, 31836, 32556), strict=True):
            a, r = actions[k], d['candidate'][k]
            self.assertEqual(a['n'], r['hit5'] + r['wrongDeck'] + r['far'] + r['missing'])
            self.assertEqual((a['n'], a['menus'], r['hit5'], a['new_hit5']), (61619, 204, n, n))
            self.assertEqual(a['new_over750'] + a['new_over875'] + r['missing'], 0)
            self.assertEqual(a['old_hit5'], self.pc['candidate'][k]['hit5'])
            self.assertEqual(a['baseline5'], self.pc['baseline'][k]['hit5'])
        self.assertEqual(actions['vector']['new_changed'], 0)
        self.assertEqual(actions['optical']['new_changeBeforeFirst'], 3)
        self.assertEqual(actions['optical']['new_changeWhileClosed'], 27)
        self.assertEqual(actions['joint']['new_changed'], 18528)
        self.assertGreater(d['candidate']['joint']['loss'], self.pc['baseline']['joint']['loss'])
        self.assertEqual(d['candidate']['jointGroups']['pocket-fast']['hit5'], 3615)
