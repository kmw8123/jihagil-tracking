"""Synthetic clock regression tests. No local dataset required."""
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT=Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which('node'),'Node required')
class ClockTests(unittest.TestCase):
    def runjs(self,body):
        script="""import assert from 'node:assert/strict'
import { SensorClock } from './timing_guard/clock.mjs'
const c=new SensorClock(0)
const acc=[0,0,9.8], gyro=[0,0,0]
"""+body
        subprocess.run(['node','--input-type=module','-e',script],cwd=ROOT,
                       timeout=20,check=True)

    def test_start_and_late_drop(self):
        self.runjs("""
c.android('PRES',0,0,[100000])
const first=c.close(0)
assert.equal(first.pressure,1000)
assert.equal(first.imu.length,75)
assert.equal(c.accept('GYRO',0,.05,gyro),false)
assert.equal(c.late,1)
c.accept('ACCE',.2,.4,acc)
const row=c.close(.5)
assert.equal(row.imu[8][0],null)
assert.deepEqual(row.imu[10][0],acc)
assert.equal(row.valid,false)
assert.equal(c.accept('GNSS',.45,.6,[1,2,3]),false)
assert.equal(c.close(1).gps,null)
""")

    def test_gap_expiry(self):
        self.runjs("""
c.close(0)
for(let i=1;i<=25;i++){
 for(const [k,x] of [['ACCE',acc],['GYRO',gyro],['MAGN',[5,6,7]],['AHRS',gyro]])
   c.accept(k,i/50,i/50,x)
}
c.accept('PRES',.5,.5,[999])
const live=c.close(.5)
assert.equal(live.valid,true)
assert.ok(live.mag)
assert.equal(live.pressure,999)
const gap=c.close(1)
assert.equal(gap.valid,false)
assert.equal(gap.mag,null)
assert.equal(gap.ahrs.at(-1),null)
while(c.next<4) c.close(4)
assert.equal(c.close(4).pressure,null)
""")

    def test_fixes_only_once_choose_best_then_newest(self):
        self.runjs("""
c.close(0)
c.accept('GNSS',.2,.2,[2,3,5])
c.accept('GNSS',.4,.4,[4,5,5])
c.accept('GNSS',.3,.4,[3,4,5])
c.accept('GNSS',.5,.5,[9,9,6])
assert.deepEqual(c.close(.5).gps,[4,5,5])
assert.equal(c.close(1).gps,null)
""")

    def test_invalid_data_and_unsealed_ticks(self):
        self.runjs("""
assert.throws(()=>c.accept('GYRO',0,.5,gyro))
c.close(0)
assert.throws(()=>c.close(.4))
assert.throws(()=>c.accept('PRES',.2,.2,[-2]))
assert.throws(()=>c.accept('GYRO',.3,.2,gyro))
assert.throws(()=>c.accept('GYRO',.2,.2,[0,NaN,0]))
assert.throws(()=>c.accept('POSI',.2,.2,[1,2,3]))
c.accept('GYRO',.2,.3,gyro)
assert.throws(()=>c.accept('GYRO',.1,.2,gyro))
assert.throws(()=>c.android('GYRO',.01,30,gyro))
""")
