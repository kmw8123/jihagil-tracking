import unittest
import numpy as np
from wall_field import atlas,evidence as e,predict


def region():
    f=np.array([[2.,0.],[0.,-2.],[20.,10.]])
    m=np.ones((23,53),bool)
    m[:,21:25]=False
    return f,m


def layer():
    f,m=region()
    return next(atlas.layers(f,m,[np.array([0j])],[(1,[0])]))[1]


class Tests(unittest.TestCase):
    def test_no_access_to_hidden_places(self):
        f,m=region()
        points=[np.array([0j]),np.array([5+1j])]
        sets=list(atlas.layers(f,m,points,[(0,[1]),(1,[0])]))
        q=np.array([5+1j])
        np.testing.assert_allclose(sets[0][1].at(q)[1],q)
        self.assertGreater(abs((sets[1][1].at(q)[1]-q)[0]),4.)
        np.testing.assert_allclose(sets[1][1].at(q)[0],q)

    def test_border_and_flooraxes(self):
        f,_=region()
        np.testing.assert_equal(atlas.pixel(f,np.array([-2+4j])),[[16,2]])
        z=np.array([[1e5j,-1e5+0j],[3j,8-1j]])
        raw,supported,c,ok=layer().at(z)
        self.assertFalse(ok[0].any())
        self.assertTrue(ok[1].all())
        np.testing.assert_array_equal(c[0],0)
        np.testing.assert_array_equal(raw[0],z[0])
        np.testing.assert_array_equal(supported[0],z[0])

    def test_unseen_room_no_relocation(self):
        x,y,move,inside=e.offsets(layer(),np.array([5+0j]))
        self.assertEqual(x[0],0)
        self.assertGreater(abs(y[0]),4.)
        self.assertTrue(inside[0])
        self.assertEqual(move[0],0j)

    def test_gap_starts_fresh(self):
        s=np.zeros((50,3))
        s[20,:]=np.nan
        s[32:,2]=1
        v=np.ones(len(s),complex)
        h=e.history(s,v,np.arange(len(s)))
        self.assertFalse(h['ok'][[0,20,21,32]].any())
        self.assertTrue(h['ok'][[1,19,22,31,33]].all())
        np.testing.assert_allclose(h['z'][33,1:],1)
        np.testing.assert_equal(h['age'][[21,32]],0)

    def test_prefix_and_causality(self):
        rng=np.random.default_rng(42)
        s=np.c_[rng.normal(size=(120,2)),np.zeros(120)]
        v=np.diff(s[:,0]+1j*s[:,1],prepend=0j)
        t=np.arange(80)
        a=layer()
        for x,y in zip(e.build(a,s,v,t),e.build(a,s[:80],v[:80],t),strict=True):
            np.testing.assert_allclose(x,y,rtol=0,atol=1e-7)

    def test_unknown_floor(self):
        s=np.ones((7,3))
        q=predict.propose({0:layer()},s,np.ones(7,complex),{})
        for out in predict.views(s,q).values():
            np.testing.assert_equal(out,s)

    def test_speed_and_origin(self):
        s=np.c_[np.arange(45)*1.1,np.zeros((45,2))]
        delta=np.r_[np.full(15,12j),np.full(30,-12j)]
        y=predict.render(s,delta,np.ones(45))
        np.testing.assert_equal(y[0],s[0])
        self.assertLessEqual(np.linalg.norm(np.diff(y[:,:2],axis=0),axis=1).max(),1.500001)

    def test_weak_or_no_score(self):
        s=np.c_[np.arange(60)*.5,np.zeros((60,2))]
        for threshold in (-1.,0.,.06):
            y=predict.render(s,np.ones(60,complex),np.full(60,threshold))
            np.testing.assert_allclose(y,s)

    def test_invalid_motion(self):
        s=np.zeros((8,3))
        for t,v in [(np.array([8]),np.ones(8)),(np.array([0]),np.full(8,np.nan))]:
            with self.assertRaises(ValueError):
                e.history(s,v,t)

    def test_same_location(self):
        z=np.array([0j,1j])
        bad=region()[0]
        with self.assertRaises(ValueError):
            next(atlas.layers(bad,np.zeros((20,20),bool),[z],[(1,[0])]))
        self.assertTrue(np.all(np.diff(e.utility(np.linspace(0,13,27)))<=0))


if __name__=='__main__':
    unittest.main()
