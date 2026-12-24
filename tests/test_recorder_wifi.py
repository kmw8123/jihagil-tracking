"""Local generated events only. No Android device, installed app or real sensor files."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import unittest
from xml.etree import ElementTree
from zipfile import ZipFile

from recorder import recording,wifi_reader

ROOT=Path(__file__).resolve().parents[1]
APP=ROOT/'recorder'
JAVA=APP/'src/kr/jihagil/recorder'
SESSION='a'*16
CLOCK='elapsedRealtimeNanos_relative'


def zipdata(files):
    buf=BytesIO()
    with ZipFile(buf,'w') as z:
        for name,value in files.items():
            z.writestr(name,value)
    buf.seek(0)
    return buf


def sensors(complete=True):
    m=dict(session=SESSION,schema='jihagil.recorder.v1',complete=complete,clock=CLOCK,
           duration_ns=9_000_000_000,channels={k:{} for k in recording.HEADERS})
    return zipdata({'meta.json':json.dumps(m)}|{
        k+'.csv':','.join(header)+'\n' for k,header in recording.HEADERS.items()})


def wifi(rows,**updates):
    m=dict(session=SESSION,schema='jihagil.wifi.v1',clock=CLOCK,state='ON',
           duration_ns=8_000_000_000,requests=2,refused=1,results=1,accepted=len(rows),rejected=0)
    m.update(updates)
    return zipdata({'wifi-meta.json':json.dumps(m),
                    'wifi.csv':wifi_reader.HEADER+''.join(rows).encode('ascii')})


def row(t=123,recv=400,tag='a'*32,db=-62,hz=2412):
    return f'{t},{recv},{tag},{db},{hz}\n'


class WifiReaderTests(unittest.TestCase):
    def test_receipt_order_and_private_training_table(self):
        channels={}
        rows=[row(),row(112,400,'b'*32)]
        survey=list(wifi_reader.packets(sensors(),wifi(rows),channels,survey=True))
        self.assertEqual([p['source'] for p in survey],[0,1])
        self.assertEqual(survey[0]['time'],400/1e9)
        self.assertEqual(survey[0]['age'],277/1e9)
        data=list(wifi_reader.packets(sensors(),wifi(rows+[row(tag='c'*32)]),channels))
        self.assertEqual(data,survey)
        self.assertEqual(len(channels),2)
        stats=wifi_reader.summary(sensors(),wifi(rows))
        self.assertEqual(stats['receipts'],1)
        self.assertNotIn('a'*16,str(stats))
        self.assertNotIn('a'*16,str(data))

    def test_invalid_or_stale_observations(self):
        for rows in ([row(),row()],[row(),row(122,450)],[row(400,100)],
                     [row(recv=5_000_000_124)],[row(),row(200,300)],
                     [row(tag='raw address')],[row(db=0)],[row(hz=0)]):
            with self.assertRaises(ValueError):
                wifi_reader.summary(sensors(),wifi(rows))
        self.assertEqual(wifi_reader.summary(sensors(),wifi([row(recv=5_000_000_123)]))
                         ['max_delay_ms'],5000.)

    def test_mismatches_and_empty_sidecar(self):
        for kw in (dict(session='b'*16),dict(clock='wall'),dict(duration_ns=11_000_000_000),
                   dict(accepted=2),dict(refused=4),dict(extra=True),dict(schema='other')):
            with self.assertRaises(ValueError):
                wifi_reader.summary(sensors(),wifi([row()],**kw))
        with self.assertRaises(ValueError):
            wifi_reader.summary(sensors(False),wifi([row()]))
        self.assertEqual(wifi_reader.summary(sensors(),wifi([],state='WAIT',results=0))['receipts'],0)
        with self.assertRaises(ValueError):
            list(wifi_reader.packets(sensors(),wifi([],state='FAILED'),{}))


class WifiBuildTests(unittest.TestCase):
    def test_permissions_and_default_off(self):
        root=ElementTree.parse(APP/'wifi/AndroidManifest.xml').getroot()
        name='{http://schemas.android.com/apk/res/android}'
        permissions={x.attrib[name+'name'].split('.')[-1] for x in root.findall('uses-permission')}
        self.assertEqual(permissions,{'ACCESS_WIFI_STATE','CHANGE_WIFI_STATE',
                                     'ACCESS_FINE_LOCATION','ACCESS_COARSE_LOCATION'})
        self.assertEqual(root.find('application').attrib[name+'allowBackup'],'false')
        self.assertEqual(root.attrib[name+'versionName'],'1.3.0')
        activity=(JAVA/'RecorderActivity.java').read_text('utf8')
        for text in ('wifi.setSaveEnabled(false)','wifi.setChecked(false)',
                     'pendingWifi=false','ASK_WIFI','Intent.EXTRA_LOCAL_ONLY','stop(true)'):
            self.assertIn(text,activity)
        receiver=(JAVA/'WifiCapture.java').read_text('utf8')
        for text in ('AndroidKeyStore','EXTRA_RESULTS_UPDATED','unregisterReceiver','35000L'):
            self.assertIn(text,receiver)
        self.assertNotIn('.SSID',receiver)
        self.assertNotIn('android.util.Log',receiver)

    def test_pinned_recorder_sources_unchanged(self):
        checked=0
        for name in ('field_ready/synthetic','field_motion/synthetic',
                     'field_motion/development','field_integrity/synthetic'):
            doc=json.loads((ROOT/(name+'.json')).read_text('utf8'))
            for path,value in doc['source'].items():
                if '/recorder/' in path:
                    f=APP/Path(path).name
                    self.assertEqual(sha256(f.read_bytes().replace(b'\r\n',b'\n')).hexdigest(),value)
                    checked+=1
        self.assertGreaterEqual(checked,3)


if __name__=='__main__':
    unittest.main()
