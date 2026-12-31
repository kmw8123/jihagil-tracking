"""Fast checks for the browser server. No model, GPU or browser needed."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .__main__ import Resources, STATIC


class Sample:
    @staticmethod
    def routes(site):
        return [dict(id=name, n=10, repeats=4) for name in ('X', 'Y')]

    @staticmethod
    def predictions(site, run):
        return ([('Y', '3', 'hash', '10')],)

    @staticmethod
    def scene(site, index, repeat, run):
        return [site, index, repeat, run is not None]


class ViewerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.server = Resources('gangnam', None, self.home, Sample)

    def test_static_bundle(self):
        for url in STATIC:
            data, mime = self.server.request(url)
            self.assertTrue(data)
            self.assertTrue(mime.startswith('text/'))

    def test_allowlist_and_invalid_walk(self):
        for url in ('/../notes.md', '/api/map?site=..', '/api/scene?site=ddp&route=-1&rep=0',
                    '/api/scene?site=ddp&route=0&rep=4', '//elsewhere/app.js'):
            with self.assertRaises((ValueError, FileNotFoundError)):
                self.server.request(url)

    def test_map_with_and_without_outline(self):
        folder = self.home / 'ddp'
        folder.mkdir()
        (folder/'map.json.gz').write_bytes(gzip.compress(b'{"levels":[[0,0]]}'))
        for expected in ({}, {'G': []}):
            if expected:
                (folder/'outline.json').write_text(json.dumps(expected), encoding='utf8')
            body, mime = self.server.request('/api/map?site=ddp')
            self.assertEqual(mime, 'application/json')
            self.assertEqual(json.loads(body), dict(levels=[[0, 0]], outline=expected))

    def test_partial_custom_run(self):
        (self.home / 'wangsimni.npz').touch()
        api = Resources('gangnam', self.home, self.home, Sample)
        def get(path):
            return json.loads(api.request('/api/' + path)[0])
        self.assertEqual(get('config'), dict(site='wangsimni', sites=['wangsimni'], custom=True))
        self.assertEqual(get('routes?site=wangsimni')[0]['available'], [3])
        self.assertEqual(get('scene?site=wangsimni&route=1&rep=3'), ['wangsimni', 1, 3, True])
        with self.assertRaises(ValueError):
            get('scene?site=wangsimni&route=0&rep=3')
