"""Aggregate reproducibility checks independent of private sensor caches."""
import unittest
import json
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DOOR=ROOT/'door_pressure'
CONTEXT=ROOT/'lift_context'

def read(folder,name):
    return json.loads((folder/(name+'.json')).read_text(encoding='utf8'))

def stamp(filename):
    return hashlib.sha256(filename.read_bytes().replace(b'\r\n',b'\n')).hexdigest()

class LiftEvidence(unittest.TestCase):
    def test_combined_counts_and_inputs(self):
        e=read(CONTEXT,'events')
        src=read(DOOR,'filtered')['results']
        self.assertEqual(e['inputs'],src['short']['input'])
        self.assertEqual([src[k]['counts']['lift']['consistent'] for k in ('previous','median','short')],
                         [13,19,28])
        groups=e['groups']
        for group,total in [('lift',125),('other',818)]:
            values=groups[group]
            self.assertEqual(values['total'],total)
            for key in ('combined','inertial','pressure'):
                self.assertEqual(sum(values[key].values()),total)
                for kind in values[key]:
                    self.assertEqual(values[key][kind],sum(groups[group+'_'+presence][key][kind]
                        for presence in ['none','some']))
        self.assertEqual(groups['lift']['combined'],dict(consistent=81,contradiction=2,held=42))
        self.assertEqual(groups['other']['combined']['held'],818)
        self.assertEqual(groups['lift_none']['total'],66)
        self.assertEqual(sum(read(DOOR,'reasons')['counts']['ride'].values()),125)

    def test_no_station_claims(self):
        a=read(DOOR,'joined')
        g=read(CONTEXT,'geometry')
        self.assertEqual(a['engine'],g['engine'])
        self.assertEqual(set(g['byStation']),set(a['byStation']))
        self.assertEqual(len(g['byStation']),105)
        self.assertEqual(sum(r['links']>0 for r in g['byStation'].values()),99)
        for sid,r in g['byStation'].items():
            self.assertEqual(r['links'],r['one']+r['onlyAfterSign']+r['ambiguous'])
            self.assertEqual(r['links'],a['byStation'][sid]['links'])
        self.assertEqual(g['totals']['ambiguous'],12)
        self.assertEqual(g['totals']['onlyAfterSign'],8)
        self.assertEqual(g['count'],514)
        self.assertEqual(len(a['totals']),10)
        self.assertEqual(set(a['totals'].values()),{514})
        self.assertTrue(g['synthetic'] and a['synthetic'])
        for d in (g,a,read(CONTEXT,'events'),read(DOOR,'actual')):
            self.assertFalse(d['fieldVerified'])
            self.assertEqual(d.get('actualStationTracks',0),0)

    def test_frozen_dependencies(self):
        for folder,names in ((DOOR,['actual','filtered','whole','faster']),(CONTEXT,['events','raw','precision'])):
            for name in names:
                doc=read(folder,name)
                for path,expected in doc['source'].items():
                    self.assertEqual(expected,stamp(folder/path),path)

    def test_last_pc_revision(self):
        from lift_context.verify_plus import check
        check()

    def test_distance_limit(self):
        a,b=[read(CONTEXT,k) for k in ['offsets','round']]
        self.assertEqual(a['engine'],b['engine'])
        self.assertFalse(a['fieldVerified'] or b['fieldVerified'])
        for radius,row in b['radii'].items():
            old=a['radii'][radius]
            self.assertEqual(row['attempts'],514*8)
            self.assertEqual(row['attempts'],sum(row[key] for key in [
                'partial','changed','exact','wrongFloor','wrongDoor','unknown']))
            self.assertEqual(row['lost']+row['wrongDoor']+row['wrongFloor'],0)
            self.assertLessEqual(row['maxExcessMetres'],1e-9)
            self.assertEqual(row['exact']-old['exact'],row['restored'])
            self.assertEqual(row['restored'],768 if radius=='1.2' else 0)
        self.assertEqual(b['radii']['1.5']['exact'],0)
        self.assertEqual(read(CONTEXT,'precision')['outputs'],read(CONTEXT,'events')['outputs'])

    def test_raw_packets(self):
        before=read(DOOR,'whole')
        fast=read(DOOR,'faster')
        combo=read(CONTEXT,'raw')
        for d in (before,fast,combo):
            self.assertEqual(d['testedOn'],'development')
            self.assertFalse(d['fieldVerified'])
            self.assertEqual(d['actualStationTracks'],0)
            self.assertTrue(d['matchesCachedCounts'])
            self.assertEqual(d['subjects'],21)
            self.assertEqual(d['rawActivityCount'],943)
            self.assertEqual(d['frames'],158827)
            self.assertEqual(d['alerts'],before['alerts'])
        self.assertEqual(before['digest'],fast['digest'])
        self.assertEqual(before['candidate'],fast['candidate'])
        self.assertEqual(fast['scored'],12944)
        self.assertEqual(fast['scored'],combo['scored'])
        self.assertEqual(combo['candidate']['lift']['consistent'],81)
        self.assertEqual(combo['candidate']['lift']['contradiction'],2)
        self.assertEqual(combo['candidate']['other']['held'],818)

if __name__=='__main__':
    unittest.main()
