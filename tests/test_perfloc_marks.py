"""Synthetic DotReading and marker-alignment tests. No archive required."""
from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np

from perfloc_track import marks as m


def varint(n):
    result = bytearray()
    while n > 127:
        result.append(128 | (n & 127))
        n >>= 7
    result.append(n)
    return bytes(result)


def dot(index, time, reverse=False):
    fields = [b'\x08' + varint(index), b'\x10' + varint(time)]
    raw = b''.join(fields[::-1] if reverse else fields)
    return varint(len(raw)) + raw


def description(rows):
    body = ','.join(m._HEADER) + '\n'
    for i, (note, x) in enumerate(rows):
        body += f'{i},1,1,"{note}",{x},200.75,3.25\n'
    return body.encode('ascii')


class Marks(unittest.TestCase):
    def test_launch_never_consumes_later_rows(self):
        first = description([('Walk, north', 10.)])
        packet = dot(0, 1511991229996, reverse=True)
        survey = BytesIO(first + b'bad survey row\n')
        dots = BytesIO(packet + b'\x80')
        point = m._read(survey, dots, True)
        np.testing.assert_array_equal(point, [1511991229.996, 10., 200.75, 3.25])
        self.assertEqual(survey.tell(), len(first))
        self.assertEqual(dots.tell(), len(packet))

    def test_index_alignment_duplicates_and_absolute_seconds(self):
        epoch = 1511991229996
        body = description([('', i//2) for i in range(130)])
        packets = b''.join(dot(i, epoch+1001*i) for i in range(130))
        actual = m._read(BytesIO(body), BytesIO(packets), False)
        self.assertEqual(actual.shape, (130, 4))
        np.testing.assert_array_equal(actual[:, 0], (epoch + 1001*np.arange(130))/1000.)
        np.testing.assert_array_equal(actual[:, 1], np.arange(130)//2)

    def test_no_repair_of_inconsistent_markers(self):
        body = description([('', 2.), ('', 3.)])
        first = dot(0, 1000)
        for tail in [b'', dot(1, 999), dot(1, 1000), dot(2, 1111), dot(0, 2222),
                     dot(1, 1111)[:-1], dot(1, 1111) + dot(2, 2222), b'\x80'*10,
                     b'\x04\x08\x01\x08\x02']:
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                m._read(BytesIO(body), BytesIO(first+tail), False)
        bad_index = body.replace(b'\n1,', b'\n2,')
        with self.assertRaisesRegex(ValueError, 'survey index'):
            m._read(BytesIO(bad_index), BytesIO(first + dot(1, 1111)), False)

    def test_normal_requires_explicit_transitions(self):
        for task, (start, stop) in m._CHANGES.items():
            body = description([('Walk', 0), ('', 1), (start, 2), ('', 2),
                                ('', 3), (stop, 4), ('', 4), ('End', 5)])
            rows = list(m._survey(BytesIO(body)))
            np.testing.assert_array_equal(np.flatnonzero(m._normal(task, rows)), [1, 7])
            with self.assertRaises(ValueError):
                m._normal(task, rows[:5])
            for other in ('AS4', 'AS5', 'AS6'):
                self.assertFalse(m._normal(other, rows).any())

    def test_only_known_development_names_before_archive_access(self):
        with patch.object(m, '_source') as source:
            for task, device in [(0, 'LG'), (7, 'LG'), (True, 'LG'), ('AS7', 'Nexus'),
                                 ('AS1', 'lg'), (3, 'Other')]:
                with self.subTest(task=task, device=device), self.assertRaises(ValueError):
                    m.start(task, device)
            source.assert_not_called()
        self.assertEqual(m._task(6), 'AS6')


if __name__ == '__main__':
    unittest.main()
