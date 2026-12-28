"""Toy streams and aggregate-only regression checks."""
import unittest
from .run import HERE,np,pins,read,sha
from .score import damage
from .display import overlay


def stream(height,offset=1.,levels=(0,1,2)):
    p=1000*np.exp(-np.r_[0.,height]/8434.5)
    committed=np.zeros((len(height),3))
    committed[:,2]=1
    saved=committed.copy()
    current=committed[:,2].copy()
    q=overlay(committed,current,current+offset,p,4.,levels)
    np.testing.assert_array_equal(committed,saved)
    return q


class Separation(unittest.TestCase):
    def test_active_ascent(self):
        paths=stream([0.,.1,.4,.7,1.2])
        self.assertEqual(paths['guarded'][-1,2],2)
        self.assertEqual(paths['guarded'][3,2],1)
        self.assertEqual(paths['split'][3,2],2)

    def test_opposed_or_flat(self):
        for z in ([0.,-.1,-.4,-.7,-1.3],[1.4]*5):
            q=stream(z)
            self.assertEqual(q['guarded'][-1,2],1)

    def test_missing_pressure_and_map(self):
        for name,v in stream([0.,0.,0.,0.,np.nan]).items():
            self.assertEqual(v[-1,2],1)
        for name,v in stream([0.,0.,0.,0.,1.6],levels=(0,1)).items():
            self.assertEqual(v[-1,2],1)

    def test_no_hindsight(self):
        a=stream([0.,-.3,-.6,-.8,-1.4],offset=-1)
        b=stream([0.,-.3,-.6,-.8,-1.4,2.,3.,4.],offset=-1)
        for key in a:np.testing.assert_array_equal(a[key],b[key][:5])
        self.assertEqual(a['guarded'][-1,2],0)

    def test_missing_commit_cannot_be_overridden(self):
        c=np.array([[np.nan,0.,1.]])
        x=overlay(c,np.array([1.]),np.array([2.]),np.array([1000.,1000.]),4.,{1,2})
        for value in x.values():np.testing.assert_array_equal(value,c)

    def test_damage(self):
        a=np.array([[2.,1.]]*5)
        b=np.array([[7.,0.],[2.,0.],[7.,1.],[np.inf,0.],[4.,1.]])
        d=damage(a,b)
        self.assertEqual(d['previous_hit_lost'],4)
        self.assertEqual(d['horizontal_lost_5'],2)
        for k in ('only_xy','only_floor','both','missing'):self.assertEqual(d[k],1)


class Frozen(unittest.TestCase):
    def test_evidence(self):
        for scope,n in [('validation',83),('development',607)]:
            seal=read(HERE/(scope+'_lock.json'))
            doc=read(HERE/(scope+'.json'))
            self.assertEqual(seal['source'],pins())
            self.assertEqual(doc['lock'],sha(HERE/(scope+'_lock.json')))
            self.assertEqual(seal['display_prefix_checks'],54)
            for k,row in doc['scores'].items():
                self.assertEqual(row['metrics']['points'],n)
                if k in ('split','guarded'):
                    self.assertEqual(row['different_xy_ticks'],0)
                    self.assertEqual(row['damage']['horizontal_lost_5'],0)
                    self.assertEqual(row['damage']['only_xy'],0)
        self.assertEqual(doc['scores']['base']['metrics']['hit5'],239)
        self.assertEqual(doc['scores']['coupled']['metrics']['hit5'],218)
        self.assertEqual(doc['scores']['coupled']['damage']['only_xy'],34)
