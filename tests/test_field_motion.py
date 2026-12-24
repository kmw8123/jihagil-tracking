"""Only in-memory ZIP fixtures, fabricated map rows and anonymous ledgers."""
from contextlib import contextmanager,redirect_stderr,redirect_stdout
from io import BytesIO,StringIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase,main
from unittest.mock import patch
import numpy as np

from field_motion import demo, intervals as iv, study, development, Invalid
from field_motion.__main__ import main as cli


class Motion(TestCase):
    def test_boundaries_and_repetitions(self):
        marks = [(j,'1','waypoint') for j in (1,2,4,8)]
        modes = [(0,'hand','walk'),(2,'pocket','run'),(3,'pocket','run'),
                 (5,'hand','walk'),(6,'pocket','run')]
        self.assertEqual(iv.tags(marks,modes),[
            ('hand/walk','other',True),('pocket/run','other',False),('mixed','other',True)])
        for bad in ([],modes[1:],modes+[(6,'hand','walk')],modes+[(7,'hand','bogus')]):
            with self.assertRaises(Invalid):
                iv.tags(marks,bad)
        with self.assertRaises(Invalid):
            iv.tags(marks[:1]+marks,modes)

    def test_facilities_require_matching_pair_and_floor(self):
        for kind in iv.FACILITIES:
            key = 'hand/'+kind
            self.assertEqual(iv.facility(key,'pair','change'),kind)
            self.assertEqual(iv.facility(key,'other','change'),'unpaired')
            self.assertEqual(iv.facility(key,'pair','other_same'),'pair_same_floor')
        self.assertEqual(iv.facility('mixed','pair','change'),'pair_uncertain')
        self.assertEqual(iv.facility('hand/walk','pair','change'),'pair_uncertain')
        self.assertEqual(iv.facility('unknown','unknown','change'),'unknown')

    def test_far_from_prior_close_to_start(self):
        origin = np.zeros(2)
        ref = np.c_[np.arange(6),np.zeros(6),np.array([0,10,0,0,20,30])/111320.,[0,0,0,1,1,1]]
        plan = iv.plan(ref,origin,3)
        self.assertEqual((plan['marks'],plan['adjacent_over5'],plan['origin_over5']), (15,12,9))
        self.assertEqual(plan['arrivals_by_floor'],{'0':6,'1':9})
        self.assertEqual(plan['chord_sum_m'],150)
        # Fourth mark is close only to a future fix. A stale estimate is not a fix.
        t = np.array([1.,2.,3.,4.001,5.])
        path = np.array([[10.,0.,0.],[11.,0.,0.],[0.,0.,0.],[20.,0.,1.],[30.,0.,1.]])
        book = iv.Book()
        book.add(t,path,ref,origin)
        saved = book.finish()
        a = saved['all']
        self.assertEqual((a['pass5'],a['horizontal_miss'],a['wrong_floor'],a['missing']),(2,1,1,1))
        self.assertEqual((a['hold5'],a['gain5'],a['loss5']),(1,2,1))
        self.assertEqual(saved['groups']['context']['next_same']['missing'],1)
        self.assertEqual(saved['groups']['mode']['unknown']['n'],5)
        self.assertEqual(saved['groups']['floor']['1']['n'],3)
        self.assertEqual(saved['chord_sum_m_by_mode']['unknown'],50)
        self.assertIsNone(saved['chord_sum_m_by_mode']['hand/walk'])
        self.assertEqual(saved['groups']['mode']['hand/walk']['n'],0)
        self.assertEqual(iv.band(5.),'over3_to5')
        self.assertEqual(iv.band(3.),'upto3')
        saved['groups']['mode']['unknown']['pass5'] += 1
        with self.assertRaises(Invalid):
            iv.verify(saved)

    def test_back_to_back_changes(self):
        ref = np.c_[np.arange(5),np.zeros((5,2)),[0,1,2,2,2]]
        ctx = iv.geometry(ref,np.zeros(2))[-1]
        self.assertEqual(ctx.tolist(),['change','change','next_same','other_same'])
        with self.assertRaises(Invalid):
            iv.geometry(ref[::-1],np.zeros(2))

    def test_no_estimate(self):
        ref = np.c_[np.arange(4),np.zeros((4,3))]
        book = iv.Book()
        book.add(np.array([0.]),np.full((1,3),np.nan),ref,np.zeros(2))
        row = book.finish()['all']
        self.assertEqual((row['pass5'],row['missing'],row['loss5']),(0,3,3))

    def test_duplicate_under_renamed_export(self):
        first = demo.fixture()
        same = demo.fixture(session='repacked',ids=(1,1,1),delay=500_000_001)
        self.assertEqual(study.signature(first),study.signature(same))
        self.assertNotEqual(study.signature(first),study.signature(demo.fixture(unique=True)))

    @contextmanager
    def setup(self):
        nodes = [study.points.Point(j,j,'1','test') for j in ('a','b')]
        tables = {'a':(0.,0.,1),'b':(0.,10/111320.,1)}
        geo = dict(origin=np.zeros(2),levels=np.array([1]))
        station = SimpleNamespace(geo=geo,node_names=('a','b'),
                     reference=lambda item,t:np.array([t,*tables[item]]),
                     projection=SimpleNamespace(original_xz=lambda x:x))
        fake = {'visits':'station,visit,node_id\ngangnam,1,a\ngangnam,2,b\ngangnam,3,a\n',
                'nodes':json.dumps(dict(station='gangnam',points={'1':'a','2':'b'})),
                'survey':json.dumps(dict(station='gangnam',points={
                    '1':dict(latitude=0.,longitude=0.,level=1),
                    '2':dict(latitude=0.,longitude=1./111320,level=1)}))}
        native = Path.open
        def memory(p,mode='r',*args,**kwargs):
            if str(p) in fake:
                return BytesIO(fake[str(p)].encode()) if 'b' in mode else StringIO(fake[str(p)])
            return native(p,mode,*args,**kwargs)
        def predict(signals,start,g,model):
            self.assertEqual(set(signals),{'ACCE','GYRO','PRES','GNSS'})
            self.assertIs(g,geo)
            self.assertEqual(model,'frozen')
            np.testing.assert_array_equal(start,np.array([1.,0.,0.,1.]))
            return np.array([2.,3.]),np.array([[0.,0.,1.],[0.,0.,1.]])
        with patch.object(Path,'open',memory),patch.object(study,'load_station',return_value=station), \
                patch.object(study.points,'catalog',return_value=(nodes,[])), \
                patch.object(study.score,'load_model',return_value='frozen'), \
                patch.object(study.score,'_predict',side_effect=predict) as callback:
            def run(*files,expected=1,survey=None):
                return study.run('.', 'gangnam','visits','nodes',files,sessions=expected,survey=survey)
            yield run,callback

    def test_batch_and_privacy(self):
        with self.setup() as (run,predict):
            one = demo.fixture(session='private_identifier')
            self.assertEqual(run(expected=3)['plan']['marks'],6)
            self.assertEqual(run(one,expected=2)['state'],'review_plan')
            self.assertIsNone(run(one,demo.fixture(ids=(1,1),session='other'),expected=2)['result'])
            for item in (demo.fixture(session='private_identifier',unique=True),demo.fixture(session='other')):
                with self.assertRaises(Invalid):
                    run(one,item,expected=2)
            predict.assert_not_called()
            view = run(one)
            alt = run(one,survey='survey')
            self.assertEqual(view['result']['all']['pass5'],1)
            self.assertEqual(alt['result']['all']['pass5'],2)
            self.assertEqual((view['reference'],alt['reference']),('map_node','survey_wgs84'))
            self.assertNotIn('private_identifier',json.dumps(view))
            self.assertEqual(view['result']['groups']['mode']['mixed']['n'],1)

    def test_annotations_do_not_change_inference(self):
        with self.setup() as (run,predict):
            a = run(demo.fixture())
            b = run(demo.fixture(modes=[(0,'other','escalator')],kinds=['connector_entry','landing','turn']))
            self.assertEqual(a['result']['all'],b['result']['all'])
            self.assertNotEqual(a['result']['groups']['mode'],b['result']['groups']['mode'])
            for k,x in predict.call_args_list[0].args[0].items():
                np.testing.assert_array_equal(x,predict.call_args_list[1].args[0][k])

    def test_cli_error_omits_paths(self):
        a,b = StringIO(),StringIO()
        with redirect_stdout(a),redirect_stderr(b):
            self.assertEqual(cli(['--app','private_name','--station','bad_station']),2)
        self.assertEqual(a.getvalue(),'')
        self.assertNotIn('private_name',b.getvalue())
        self.assertNotIn('bad_station',b.getvalue())

    def test_ledgers(self):
        development.validate(json.loads(development.OUT.read_text('utf8')))
        doc = json.loads(demo.OUT.read_text('utf8'))
        self.assertEqual(doc['source'],demo.stamp())
        self.assertEqual(doc['totals'],dict(stations=3,planned=12,scored=12,missing_retained=6,
                                           mixed=3,endpoint_disagrees=6,paired=3,blocked=6,duplicates=3))


if __name__=='__main__':
    main()
