import json
import unittest

import numpy as np

from .model import Reduce, infer, NAMES
from .online import Reserve, permits
from .smoke import simulate,synthetic
from .run import code, HERE, play, read
from .transfer import code as transfer_code, infer as activity


def token(d=1,name='test'):
    return {str(d):json.dumps(['',name])}


class Stream(unittest.TestCase):
    def test_twodirections(self):
        for d in (1,-1):
            packets = synthetic(d)
            live = simulate(packets,[token(d)]*len(packets))
            self.assertEqual([q.start for q in live if q.start],[d])
            self.assertEqual([q.brake for q in live if q.brake],[d])
            for i in range(1,len(live)+1):
                self.assertEqual(simulate(packets[:i],[token(d)]*i),live[:i])
            self.assertTrue(any(q.walk!=q.candidate for q in live))
            confirmed = [q for q in live if q.brake]
            self.assertEqual(confirmed[0].paired_token,token(d)[str(d)])
            self.assertTrue(all(q.walk==q.candidate for q in live[:live.index(confirmed[0])]))

    def test_no_wrong_or_changed_permission(self):
        packets = synthetic(1)
        for hints in ([None]*18,[token(-1)]*18,[token(1)]*7+[None]+[token(1)]*10,
                      [token(1)]*9+[token(1,'else')]*9,[None]*7+[token(1)]*11):
            live = simulate(packets,hints)
            self.assertFalse(any(q.brake for q in live))
            self.assertTrue(all(q.walk==q.candidate for q in live))

    def test_bad_tokens(self):
        for x in ({},[],{'0':'[]'},{'1':'bad'}, {'-1':'{}'}, {'1':'["",null]'},
                  {'1':'["",false]'}, {'1':'["",0]','-1':'["",0]'}):
            self.assertEqual(permits(x),{})
        self.assertEqual(permits({'-1':'["",0]'}),{-1:'["",0]'})

    def test_missing_or_no_brake(self):
        for brake in (True,False):
            packets = synthetic(1,brake)
            if brake:
                packets[9]=((5.,'missing',0.,0.,False,0), packets[9][1])
            live = simulate(packets,[token()]*18)
            self.assertFalse(any(q.brake or q.walk!=q.candidate for q in live))

    def test_pressure_required(self):
        frames = synthetic(-1)
        bins = [b._replace(pressure=np.nan) for _,pair in frames for b in pair]
        a = activity(bins)
        self.assertTrue(np.any(a[:,0]))
        self.assertFalse(np.any(a[:,1:]))
        np.testing.assert_array_equal(activity(bins[:-1]),a[:-1])

    def test_same_prefix(self):
        packets = synthetic(-1)
        rows = [f for f,_ in packets]
        bins = [b for _,pair in packets for b in pair]
        estimates,events,due = infer(rows,bins)
        self.assertEqual(estimates.shape[1],len(NAMES))
        np.testing.assert_equal(estimates[:,0],estimates[:,2])
        self.assertTrue(np.any(due))
        self.assertEqual(events.min(),-1)
        for k in (0,3,7,10,11,18):
            for a,b in zip((estimates,events,due),infer(rows[:k],bins[:k*2]),strict=True):
                np.testing.assert_equal(a[:k],b)

    def test_invalid(self):
        for f in [(1,'moving',.4,0),(.5,'moving',1.,0),(.5,'stopped',.4,0),
                  (.5,'missing',.4,0),(.5,'moving',np.nan,0),(.5,'unknown',0.,0)]:
            with self.assertRaises(ValueError):
                Reserve().step((*f,False,0),[],token())

    def test_reduction(self):
        a = Reduce()
        a.schedule('a',1,3+1j)
        for d,want in ((-.3,-.3),(0,0),(.1j,0),(.2,0),(.2,.2)):
            self.assertAlmostEqual(a.step(d,{1:'a'}),want)
        a.schedule('a',1,2j)
        self.assertEqual(a.step(.4j,{}),.4j)
        self.assertEqual(a.step(.4j,{1:'a'}),.4j)


class Fixed(unittest.TestCase):
    def test_locks(self):
        self.assertEqual(read(HERE/'lock.json')['files'],code())
        self.assertEqual(read(HERE/'transfer_lock.json')['code'],transfer_code())
        self.assertEqual(read(HERE/'report.json')['scoring'],play.digest(HERE/'score.py'))
        for name in ('scan.json','smoke.json'):
            for filename,digest in read(HERE/name)['files'].items():
                self.assertEqual(play.digest(HERE/filename),digest)
        def check(x):
            if isinstance(x,dict):
                for v in x.values():
                    check(v)
            if isinstance(x,list):
                self.assertLessEqual(len(x),100)
                for v in x:
                    check(v)
        for file in HERE.glob('*.json'):
            check(read(file))
        self.assertLess(sum(f.stat().st_size for f in HERE.glob('*.json')),500000)

    def test_results(self):
        report = read(HERE/'report.json')
        self.assertEqual(report['order'],list(NAMES))
        self.assertFalse(report['independentTrial'] or report['deployed'])
        lift = report['result']['lift']
        self.assertEqual(lift['three']['success'],[12,24,12,15,14,14])
        self.assertEqual(lift['five']['success'],[22,24,22,23,22,22])
        self.assertEqual(lift['backwardTicks'],[0,0,0,0,9,0])
        self.assertEqual(lift['events']['brake']['silent'],10)
        for v in report['result'].values():
            self.assertEqual(v['tailsWithoutOutput'],0)
            self.assertEqual(v['changedTicks'][2],0)
            for goal in ('three','five'):
                metric = v[goal]
                self.assertEqual(sum(metric[k] for k in ('both','onlyWalk','onlyVertical','neither')),
                                 v['intervals'])
        self.assertEqual(report['result']['stairs']['events']['start']['falseOutside'],8)
        self.assertEqual(report['result']['adjacent']['changedTicks'][-1],0)
        self.assertEqual(report['result']['stairs']['changedTicks'][-1],0)

    def test_transfer(self):
        q = read(HERE/'transfer.json')
        self.assertEqual(q['lift']['activities'],125)
        self.assertEqual(q['other']['activities'],818)
        self.assertEqual(q['missingSensors']['brake']['activated'],0)
        self.assertEqual(q['other']['brake']['activated'],0)

    def test_geometry(self):
        q = read(HERE/'scan.json')['stations']
        self.assertEqual(sum(s['probes'] for s in q.values()),57)
        self.assertEqual(sum(s['uniqueCompatible'] for s in q.values()),34)
        s = read(HERE/'smoke.json')['results']
        self.assertEqual(s['changed'],55)
        self.assertEqual(s['probes'],57)
        self.assertEqual(s['wrongIdentity']+s['withdrawalChanged']+s['missedBrakeChanged'],0)


if __name__=='__main__':
    unittest.main()
