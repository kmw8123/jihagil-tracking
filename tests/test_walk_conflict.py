import unittest
from pathlib import Path
import numpy as np
from map_filter.evaluate import stamp,read
from landing_session import locomotion

DIR=Path(__file__).resolve().parents[1]/'landing_session'

class WalkConflict(unittest.TestCase):
    def test_frozen_inputs(self):
        for file in ('walk-lock.json','walk-port.json','matrix.json'):
            row=read(DIR/file)
            for key,value in row.get('sources',row.get('source',{})).items():
                self.assertEqual(stamp(DIR/key),value,key)

    def test_training_and_port(self):
        d=read(DIR/'walk-dev.json')
        lock=read(DIR/'walk-lock.json')
        port=read(DIR/'walk-port.json')
        self.assertEqual((lock['training']['participants'],d['subjects']),(63,21))
        self.assertEqual(d['records'],943)
        self.assertEqual(port['decision'],lock['decision'])
        self.assertEqual(port['windows'],sum(g['windows'] for g in d['events'].values()))
        self.assertEqual(port['records'],sum(g['records'] for g in d['events'].values()))
        self.assertFalse(d['fieldVerified'])
        self.assertEqual(d['events']['lift']['detected'],0)
        self.assertEqual(d['events']['stairs']['detected'],313)

    def test_only_trailing_samples(self):
        x=np.random.default_rng(3).uniform(low=0.,high=2.,size=(128,4))
        x[48]=np.nan
        all_rows=locomotion.design(x)
        for n in range(len(x)+1):
            prefix=locomotion.design(x[:n])
            np.testing.assert_allclose(all_rows[:len(prefix)],prefix,equal_nan=True)
        self.assertFalse(np.isfinite(all_rows[24]).any())
        self.assertTrue(np.isfinite(all_rows[-1]).all())

    def test_display_landing_and_flat_controls(self):
        r=read(DIR.parent/'app_stream'/'renderer.json')
        self.assertFalse(r['realDevice'] or r['fieldVerified'])
        c=r['counts']
        self.assertEqual((c['strict_hit'],c['strict_held'],c['directions']),(152,106,258))
        self.assertEqual(c['gangnam_elevator_strict_hit'],24)
        self.assertEqual((c['deviceLanding'],c['deviceFalse'],c['deviceStill']),(2,0,3))
        self.assertEqual((c['liftTrials'],c['liftHit'],c['liftFlat']),(4,4,4))
        for k in ('liftEarly','liftFalse','liftLost','liftNeverPending'):
            self.assertEqual(c[k],0)

    def test_measured_stair_speed_error_attribution(self):
        home=DIR/'benchmarks'
        r=read(home/'ablate.json')
        self.assertEqual((r['people'],r['walks'],len(r['devices'])),(1,1,4))
        self.assertFalse(r['field_verified'] or r['independent_test'])
        for key,sha in r['source_sha256_lf'].items():
            self.assertEqual(stamp(home/key),sha,key)
        for d in r['devices'].values():
            self.assertTrue(d['baseline_reproduced'])
            self.assertEqual((d['flights'],d['missing_ticks']),(48,0))
            for tag,length in d['length'].items():
                self.assertAlmostEqual(d['signed_error'][tag]['sum_m'],
                    length['sum_m']-d['reference']['sum_m'],delta=.00002)
            self.assertGreater(d['signed_error']['raw']['median_m'],3.7)
            self.assertGreater(d['signed_error']['noFloor']['median_m'],3.)

    def test_matrix(self):
        r=read(DIR/'matrix.json')
        self.assertTrue(r['synthetic'] and r['appMaps'])
        self.assertFalse(r['fieldVerified'] or r['realDevice'])
        for profile,table in r['total'].items():
            for policy,counters in table.items():
                self.assertEqual(counters['trials'],116)
                for key,v in counters.items():
                    self.assertEqual(v,sum(station[profile][policy].get(key,0)
                        for station in r['stations'].values()))
                if profile not in ('nominal','slow','inclined'):
                    self.assertEqual(counters.get('false',0),0)
                    self.assertEqual(counters['held'],116)
        self.assertEqual(sum(v["trials"] for t in r["total"].values() for v in t.values()),2784)
        for name,actual in [('nominal',88),('slow',88),('inclined',53)]:
            counts=r['total'][name]['stride']
            self.assertEqual(counts['hit'],actual)
            self.assertEqual(counts['three'],actual)
            for k in ('early','lostHits','lostVsBothEnds','false'):
                self.assertEqual(counts.get(k,0),0)
        stats=r['total']['nominal']
        self.assertEqual(stats['baseline']['hit'],23)
        self.assertEqual(stats['bothEnds']['hit'],54)
        self.assertEqual(stats['bothEnds'].get('lostHits',0),0)
        self.assertEqual(r['first']['ddp']['baseline']['alerts'],17)
        self.assertEqual(r['first']['ddp']['baseline']['status'],'pending')
        self.assertEqual(r['first']['ddp']['mute']['status'],'hit')
        self.assertEqual(r['first']['ddp']['bothEnds']['status'],'hit')
        self.assertEqual(r['first']['gangnam']['bothEnds']['status'],'unsupported')
