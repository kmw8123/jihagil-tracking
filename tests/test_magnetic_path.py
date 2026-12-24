"""Synthetic checks of the learning target, timing and the two independent controls."""
from unittest import TestCase
import numpy as np
from magnetic_path import model as m,steady,verify as v,read


def walk(n=50):
    t=np.arange(n)*.5
    base=np.column_stack((t,np.zeros(n),np.ones(n)))
    data=dict(t=t,s=base.copy(),v=np.full(n,.5+0j),z=t[::2,None]+np.arange(8)[None,:]*1j,
              score=np.ones(((n+1)//2,8)))
    return t,base,data


class Learning(TestCase):
    def test_targets_and_weights(self):
        t,base,a=walk()
        k=20
        valid=np.zeros((len(t),4),bool)
        valid[k,:2]=True
        valid[k-2,0]=True
        valid[k-4,0]=True
        valid[k+1:,0]=True
        x=np.arange(valid.sum())[:,None]
        z=t[:,None]+np.array([6,0,0,0])[None,:]
        d=dict(row=np.nonzero(valid)[0],col=np.nonzero(valid)[1],points=z,valid=valid,x=x)
        marks=np.array([[t[k]+.2,0,0,1],[t[k]+2,0,0,2]])
        (rows,y,w),counts=m.targets(d,a,base,marks,np.array([t[k]+6,999]))
        self.assertEqual(counts,dict(marks=2,eligible=1,usable=1,pairs=4))
        self.assertAlmostEqual(w.sum(),1.)
        self.assertEqual(set(rows[:,0]),set(range(4)))
        self.assertEqual(np.count_nonzero(y>.8),3)
        self.assertEqual(np.count_nonzero(y==0.),1)
        base[:k,2]=a['s'][:k,2]=2.
        _,b=m.targets(d,a,base,marks,np.array([t[k]+6,999]))
        self.assertEqual(b['pairs'],2)

    def test_no_magnetic_reference(self):
        t,base,a=walk()
        atlas=m.field.Atlas([dict(z=np.array([],complex),floor=np.array([]))])
        d=m.inputs(atlas,a,base,base,np.zeros((len(t),3)),np.zeros(len(t),bool))
        self.assertEqual(d['x'].shape,(0,m.WIDTH))
        q=m.choose(d,lambda _:self.fail('No candidate to score'))
        np.testing.assert_array_equal(m.display(a,base,q,.02)[0],base)

    def test_consistency_and_hold(self):
        t,base,a=walk()
        y=t+4j
        g=np.full(len(t),.05)
        g[::2]=.02
        q=y,g,np.zeros(len(t),int)
        self.assertEqual(m.display(a,base,q,.02)[1],0)
        g[:]=.06
        np.testing.assert_array_equal(m.display(a,base,q,2.)[0],base)
        path,n=m.display(a,base,q,.02)
        self.assertEqual(n,len(t)-1)
        self.assertGreater(path[3,1],0.)
        self.assertLessEqual(np.max(abs(np.diff(m.old.coord(path)))),1.5)
        y[::2]+=9j
        self.assertEqual(m.display(a,base,q,.02)[1],0)

    def test_speed_limit_and_missing(self):
        t,base,a=walk(40)
        base[7:9]=np.nan
        base[24:,2]=2.
        a['s']=base.copy()
        y=t.astype(complex)+12j
        q=y,np.full(len(t),.7),np.zeros(len(t),int)
        paths=steady.screens(t,base,q,a['v'],.02)
        paths['primary']=m.display(a,base,q,.02)[0]
        for path in paths.values():
            np.testing.assert_array_equal(base[:,2],path[:,2])
            np.testing.assert_array_equal(path[7:9],base[7:9])
            j=np.flatnonzero(np.isfinite(path[:,0]))
            self.assertLessEqual(np.max(abs(np.diff(m.old.coord(path)[j]))/np.diff(j)),1.500001)
        self.assertLessEqual(np.max(abs(np.diff(paths['relative'][11:23,1]))),.200001)

    def test_past_only_display(self):
        t,base,a=walk()
        g=np.full(len(t),.05)
        y=t+3j
        q=y,g,np.zeros(len(t),int)
        orig=steady.screens(t,base,q,a['v'],.02)
        g[20:]=-1
        y[20:]+=100j
        base[20:,:2]+=77
        changed=steady.screens(t,base,q,a['v'],.02)
        for k in orig:
            np.testing.assert_array_equal(changed[k][:20],orig[k][:20])


class Controls(TestCase):
    def test_shuffle_preserves_strata(self):
        from magnetic_path.controls import controls
        r=dict(z=np.arange(20)+0j,depth=np.tile([12,6],10),floor=np.repeat([0,1],10),
               reverse=np.tile([False,False,True,True],5),field=np.arange(20))
        docs,n=controls(r)
        self.assertEqual(n,20)
        self.assertFalse(docs['forward']['reverse'].any())
        order=docs['shuffled']['field']
        np.testing.assert_array_equal(np.sort(order),np.arange(20))
        for k in ('floor','depth','reverse'):
            np.testing.assert_array_equal(r[k],r[k][order])
        np.testing.assert_array_equal(r['z'],docs['shuffled']['z'])
        np.testing.assert_array_equal(order,controls(r)[0]['shuffled']['field'])

    def test_average_does_not_mix_across_gaps(self):
        t,base,a=walk(30)
        base[8:13,2]=2
        base[15]=np.nan
        q=t,np.zeros(len(t)),np.zeros(len(t),int)
        y,start=steady.apply(t,base,q,a['v'],.02)
        z=steady.average(y,start)
        np.testing.assert_array_equal(z[[8,13,16]],base[[8,13,16]])
        self.assertTrue(np.isnan(z[15]).all())
        self.assertAlmostEqual(z[12,0],t[11])

    def test_no_stationary_displacement(self):
        t,base,a=walk(20)
        base[:,0]=0
        q=t*0+12j,np.full(len(t),.7),np.zeros(len(t),int)
        y,_=steady.apply(t,base,q,a['v']*0,.02)
        np.testing.assert_array_equal(y,base)


class Evidence(TestCase):
    def test_results(self):
        v.verify()

    def test_model_corruption(self):
        bank=read('weights-phone')['model']
        bank['trees'][0][0][2]=0
        with self.assertRaisesRegex(ValueError,'Invalid child'):
            v.validate(bank)

    def test_model_dimension(self):
        self.assertEqual(m.WIDTH,read('weights-research')['model']['width'])
