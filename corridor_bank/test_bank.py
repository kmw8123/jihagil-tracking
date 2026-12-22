"""Offline trajectory and training invariants. No raw experiments required."""
import json
import unittest
import numpy as np
from . import model,prepare,validate,crossfit,hypotheses,network,train,predict,factor


def read(name):
    return json.loads((prepare.HERE/(name+'.json')).read_text('utf8'))


def synthetic(n=120):
    rng=np.random.default_rng(83)
    centers=np.c_[rng.uniform(-5.,5.,size=(17,2)),np.arange(17)%2]
    v=rng.normal(size=n)+1j*rng.normal(size=n)
    p=rng.random((n,len(centers)))
    p/=p.sum(1,keepdims=True)
    p[70:76]=0.
    a=np.c_[rng.uniform(-4.,4.,size=(n,2)),np.arange(n)>=54]
    return dict(pts=centers,p=p,v=v,delta=v,active=v,prior=a,take=np.zeros(n,bool),
                z=a[:,0]+1j*a[:,1])


class TestBank(unittest.TestCase):
    def test_bounds(self):
        d=synthetic()
        bank=model.Bank(d['pts'],None)
        for i in range(len(d['p'])):
            bank.advance(d['prior'][i],d['v'][i],d['p'][i],d['z'][i])
            self.assertLessEqual(len(bank.loc),10)
            if len(bank.loc)>1:
                m,n=np.triu_indices(len(bank.loc),1)
                self.assertTrue(np.all(abs(bank.loc[m]-bank.loc[n])>=2.8))
            self.assertTrue((bank.cost>=0.).all())
        with self.assertRaises(ValueError):bank.advance([0,0,0],1.,-d['p'][0],0j)
        with self.assertRaises(ValueError):model.Bank(d['pts'],None,size=0)

    def test_new_floor_and_missing(self):
        d=synthetic()
        result=model.run(d,None)
        subset={k:v if k=='pts' else v[54:] for k,v in d.items()}
        compare=model.run(subset,None)
        for a,b in zip(result,compare,strict=True):np.testing.assert_allclose(a[54:],b)
        bank=model.Bank(d['pts'],None)
        bank.advance(d['prior'][0],1.,d['p'][0],0j)
        z=bank.advance([np.nan,0.,0.],1.,d['p'][1],0j)
        self.assertTrue(np.isnan(z[0]))
        self.assertFalse(len(bank.loc))

    def test_old_packets_and_backup(self):
        d=synthetic()
        d['p'][1:30]=d['p'][0]
        d['take'][35:41]=True
        z,trust,age=model.run(d,None)
        np.testing.assert_allclose(z[9:16],d['z'][9:16])
        np.testing.assert_allclose(z[35:41],d['z'][35:41])
        self.assertEqual(age[41],1)
        self.assertFalse(trust[35:41].any())

    def test_single_compared_to_multiple(self):
        centers=np.array([[0.,0.,0.],[10.,0.,0.],[20.,0.,0.],[30.,0.,0.]])
        models=[model.Bank(centers,None,size=k) for k in (1,10)]
        for b in models:
            b.advance([0.,0.,0.],0.,np.array([.55,0.,.45,0.]),0j)
        self.assertEqual(len(models[0].loc),1)
        self.assertGreaterEqual(len(models[1].loc),2)
        self.assertGreater(abs(models[1].loc[-1]-models[1].loc[0]),15.)

    def test_bank_prefix(self):
        d=synthetic()
        z=model.run(d,None)
        for end in (1,15,50,80):
            cut={k:v if k=='pts' else v[:end] for k,v in d.items()}
            for a,b in zip(z,model.run(cut,None),strict=True):np.testing.assert_allclose(a[:end],b)

    def test_no_trial(self):
        with self.assertRaises(ValueError):prepare.local(('2018','test',0))
        with self.assertRaises(ValueError):crossfit.destination('2017',0)
        with self.assertRaises(ValueError):prepare.local(('2019','validation',-1))

    def test_grouping(self):
        marks=[]
        for j in range(8):
            x=np.array([[0.,1.,2.,0.],[1.,float(j),3.,0.]])
            marks.extend([x,x[::-1]])
        for _,learn,held in crossfit.split_indices(marks):
            self.assertFalse(set(learn//2)&set(held//2))


class TestLearnedWeights(unittest.TestCase):
    def test_feature_prefix_and_positional_independence(self):
        d=synthetic()
        net=prepare.load(prepare.HERE/'model.npz')
        y=predict.proposal(d,net)
        for end in (1,50,55,70,100,120):
            cut={k:v if k=='pts' else v[max(0,end-61):end] for k,v in d.items()}
            for a,b in zip(y,predict.proposal(cut,net),strict=True):
                np.testing.assert_allclose(a[end-1],b[-1],atol=1.e-5)
        idx=np.array([0,53,54,60,95,119])
        def rows(d):
            return next(hypotheses.collect(d,d['pts'],d['p'],idx))[1]
        a,m,x=rows(d)
        d['prior'][:,:2]+=200.
        d['pts'][:,:2]+=300.
        b,n,f=rows(d)
        np.testing.assert_array_equal(m,n)
        np.testing.assert_allclose(x,f,atol=1.e-5)
        np.testing.assert_allclose(b-a,300.+300.j)
        self.assertFalse(m[2,4:].any())

    def test_null_rows(self):
        d=synthetic()
        d['p'][:]=0.
        net=prepare.load(prepare.HERE/'model.npz')
        a,b,c=predict.proposal(d,net)
        np.testing.assert_allclose(a,d['z'])
        np.testing.assert_allclose(b,d['z'])
        self.assertFalse(c.any())
        empty=network.softmax(np.ones((1,4)),np.zeros((1,4),bool))
        self.assertTrue(np.isfinite(empty).all())
        self.assertFalse(empty.any())

    def test_gradient(self):
        rng=np.random.default_rng(828)
        x=rng.normal(size=(3,4,5))
        mask=rng.random((3,4))>.3
        target=rng.random((3,4))
        net={'kernel':rng.normal(size=(5,3)),'bias':rng.random(3),'weight':rng.random(3)}
        _,grads=network.cost_and_gradient(x,mask,target,net)
        for name,p in net.items():
            for index in np.ndindex(p.shape):
                v=p[index]
                p[index]=v+1.e-5
                plus=network.cost_and_gradient(x,mask,target,net)[0]
                p[index]=v-1.e-5
                minus=network.cost_and_gradient(x,mask,target,net)[0]
                p[index]=v
                self.assertAlmostEqual((plus-minus)/2.e-5,grads[name][index],places=7)

    def test_synthetic_learning(self):
        rng=np.random.default_rng(683)
        x=rng.normal(size=(160,8,3)).astype('f4')
        err=12.-12.*(x[:,:,0]==x[:,:,0].max(1,keepdims=True))
        mask=np.ones_like(err,bool)
        net,loss=network.train(x,mask,err,epochs=20)
        self.assertLess(loss[-1],loss[0])
        w=network.infer(x,mask,net)
        self.assertGreater((w.argmax(1)==err.argmin(1)).mean(),.8)

    def test_locks(self):
        checks={'prepare':prepare.signature,'crossfit':crossfit.lock,'train':train.lock,
                'validation':validate.lock,'factor':factor.lock,'predict':predict.lock}
        for name,fn in checks.items():self.assertEqual(read(name+'_lock'),fn())
        self.assertEqual(prepare.checksum(prepare.HERE/'model.npz'),read('training')['hash'])
        for yr,rows in read('crossfit').items():
            self.assertEqual(sum(a['held'] for a in rows),crossfit.N[yr])
            for a in rows:self.assertEqual(a['held']+a['train'],crossfit.N[yr])
        for report in ('validation','prediction','factor'):
            for key,v in read(report)['scores']['all'].items():
                self.assertEqual(v['pass5']+v['loss']-v['gain'],595)
                self.assertEqual(v['floor_count'],675)
                self.assertEqual(v['references'],691)
                self.assertEqual(v['jumps_over_3m'],0)
