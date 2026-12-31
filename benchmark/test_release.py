"""Test release boundaries without compilation or personal input files."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from lab import paired
from .replay import fingerprint, check_key
from .stations import stations
from .refit import generate
from map_core import FOLDS
from field_pilot import benchmark as pilot


class Release(unittest.TestCase):
    def test_no_test_donor_during_fit(self):
        for held_out in stations:
            cfg=FOLDS[held_out]
            self.assertEqual({held_out,cfg["train"],cfg["valid"]},set(stations))
            with self.assertRaises(ValueError):
                next(generate(held_out,'test'))

    def test_reject_mutated_inputs(self):
        r=dict(id='walk')
        z=np.array([1.+1j,1.+2j])
        packet=(np.array([0.,.5]),z,dict(index=np.array([1]),z=z[1:],acc=np.array([6.])),
                np.array([1000.,999.]),-1.,np.array([0.,1.]))
        keys=np.asarray([fingerprint(r,0,packet)])
        check_key(keys,0,r,0,packet)
        for altered in [(*packet[:4],-2.,packet[5]),(*packet[:5],packet[5]*2),
                        (packet[0],z+.02,*packet[2:])]:
            with self.assertRaises(ValueError):
                check_key(keys,0,r,0,altered)

    def test_pilot_train_cannot_read_test(self):
        with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            folder=Path(tmp)
            for role in ('train','val'):
                shutil.copyfile(pilot.PACK/f'{role}.npz',folder/f'{role}.npz')
            fit=pilot.run(folder/'fit',folder,validation_only=True)
            self.assertEqual(fit['selected'],'ridge_1.0_1.0')
            report=pilot.run(folder/'score',model=folder/'fit/fit.json')
            self.assertEqual(report['metrics'][fit['selected']]['hits'],96)

    def test_paired_zero_and_mismatched_rows(self):
        base=dict(ticks=4,walks=1,known=3,hit=1,hit_pct=25.)
        row=dict(before=base,after=dict(base,gains=0,losses=0))
        self.assertEqual(paired(row)['delta_pp'],0.)
        row['after']['ticks']=3
        with self.assertRaises(ValueError):paired(row)
