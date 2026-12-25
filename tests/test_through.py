import json
from pathlib import Path
import unittest
from station_system.through import profile

ROOT=Path(__file__).resolve().parents[1]


class OppositeDoors(unittest.TestCase):
    def test_hooks_and_totals(self):
        report=json.loads((ROOT/'station_system/through.json').read_text('utf8'))
        app=json.loads((ROOT/'blocked_motion/audit.json').read_text('utf8'))['app']
        self.assertEqual(report['sources']['physicalWalk.ts'],app['src/domain/physicalWalk.ts'])
        summary=report['animations']
        self.assertEqual((summary['stations'],summary['all'],summary['changedStations'],summary['changed']),(102,445,50,124))
        self.assertEqual((summary['eligible'],report['directRides']),(785,1759))
        self.assertEqual(summary['vertical']+summary['unaffected'],summary['all']*2)
        self.assertEqual(summary['vertical'],summary['changed']*2)
        self.assertLess(summary['max30'],.42)
        self.assertLess(summary['max60'],.42)
        pc=report['desktop']
        self.assertEqual((pc['routes'],pc['rides'],pc['screens']),(8,20,44))
        self.assertEqual(report['conditional']['newAccessible'],0)
        self.assertEqual(report['independentStations'],0)

    def test_do_not_count_mixed_access_or_hide_sliding(self):
        omit=[{'exit':x,'next':n} for x in ['4','5'] for n in ('west','east')]
        rows=[dict(exit=str(i),next=n,key=case,paid=1,priorSteps=3,rides=1,arrived=True,frames=313,
                   height=6.2,maxDelta=.1,drift=1.97) for i in range(14)
              for n in ('east','west') for case in ('wall','riser','upperColumns')]
        old=dict(conditional=True,public=False,usesStairsBeforeB4=True,accessibleRoutes=0,
                 aligned=False,otherApproach=omit,rows=rows)
        new=dict(old,aligned=True,rows=[dict(v,drift=0) for v in rows])
        self.assertEqual(profile(old,new)['stairsThenLift'],28)
        with self.assertRaises(ValueError):profile(old,dict(new,accessibleRoutes=28))
        with self.assertRaises(ValueError):profile(old,dict(new,rows=new['rows'][1:]))
        new['rows'][0]['drift']=1.97
        with self.assertRaises(ValueError):profile(old,new)
