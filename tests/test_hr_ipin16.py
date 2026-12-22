"""Synthetic metadata, arbitrary payload bytes. No live requests or dataset access."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from history_rank import ipin16_source as source


PAYLOAD = b'synthetic\nbytes\r\nfor digest checks'


def record():
    return dict(id=2791530, doi=source.DOI, metadata=dict(doi=source.DOI, version='1.0',
                access_right='open', license=dict(id='cc-by-4.0')), files=[dict(
                    key=source.NAME, size=source.SIZE, checksum='md5:' + source.MD5,
                    links=dict(self=source.URL))])


class Reply(BytesIO):
    status = 200

    def __init__(self, url, body):
        super().__init__(body)
        self.url = url

    def geturl(self):
        return self.url


class StageTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name).resolve() / 'stage'
        self.enterContext(patch.multiple(source, OUT=self.out, SIZE=len(PAYLOAD),
                          MD5=hashlib.md5(PAYLOAD, usedforsecurity=False).hexdigest(),
                          SHA256=hashlib.sha256(PAYLOAD).hexdigest()))
        self.meta = json.dumps(record()).encode()
        self.payload = PAYLOAD
        self.calls = []
        self.enterContext(patch.object(source.urllib.request, 'build_opener', return_value=self))

    def open(self, url, timeout):
        self.calls.append(url)
        if url not in (source.RECORD, source.URL):
            self.fail('Unexpected URL')
        return Reply(url, self.meta if url == source.RECORD else self.payload)

    def test_fetch_verify_and_no_overwrite(self):
        with self.assertRaises(FileNotFoundError):
            source.stage()
        self.assertFalse(self.out.exists())
        self.assertEqual(source.stage(fetch=True), source.SHA256)
        self.assertEqual(source.stage(), source.SHA256)
        self.assertEqual(source.stage(fetch=True), source.SHA256)
        self.assertEqual(self.calls, [source.RECORD, source.URL])
        self.assertEqual({f.name for f in self.out.iterdir()}, {source.NAME, source.META})
        path = self.out / source.NAME
        path.write_bytes(b'preserve me')
        with self.assertRaises(ValueError):
            source.stage(fetch=True)
        self.assertEqual(path.read_bytes(), b'preserve me')
        self.assertEqual(len(self.calls), 2)

    def test_metadata_before_archive(self):
        for edit in ('license', 'size', 'url', 'checksum', 'duplicate'):
            doc = record()
            entry = doc['files'][0]
            if edit == 'license':
                doc['metadata']['license']['id'] = 'unknown'
            elif edit == 'url':
                entry['links']['self'] = 'http://invalid.invalid/'
            elif edit == 'duplicate':
                doc['files'].append(entry)
            else:
                entry[edit] = 0
            self.meta = json.dumps(doc).encode()
            with self.assertRaises(ValueError):
                source.stage(fetch=True)
            self.assertFalse(list(self.out.iterdir()))
        self.assertEqual(set(self.calls), {source.RECORD})
        with self.assertRaises(ValueError):
            source.check_record(b'{"id":1,"id":2}')

    def test_bad_body_never_published(self):
        for self.payload in (PAYLOAD[:-1], PAYLOAD + b'!', b'?' + PAYLOAD[1:]):
            with self.assertRaises(ValueError):
                source.stage(fetch=True)
            self.assertEqual([p.name for p in self.out.iterdir()], [source.META])
        self.payload = PAYLOAD
        with patch.object(source, 'SHA256', '0' * 64), self.assertRaises(ValueError):
            source.stage(fetch=True)
        self.assertFalse((self.out / source.NAME).exists())

    def test_destination_and_redirect(self):
        with patch.object(source, 'OUT', source.ROOT), self.assertRaises(ValueError):
            source.stage(fetch=True)
        with self.assertRaises(ValueError):
            source._path('../other')
        with self.assertRaises(ValueError):
            source._NoRedirect().redirect_request(None, None, 302, '', {}, 'http://invalid.invalid/')
        self.assertFalse(self.calls)


if __name__ == '__main__':
    unittest.main()
