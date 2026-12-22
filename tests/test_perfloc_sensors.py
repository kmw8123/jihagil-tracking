"""Synthetic sensor_data.proto wire records only. No archive or model access."""
from io import BytesIO
from struct import pack
import unittest

from perfloc_source.sensors import Event, InvalidRecord, iter_events


def num(value):
    parts = bytearray()
    value %= 1 << 64
    while value >= 128:
        parts.append(value & 127 | 128)
        value >>= 7
    parts.append(value)
    return bytes(parts)


def sized(raw):
    return num(len(raw)) + raw


def packed(*values):
    return b'\x0a' + sized(pack(f'<{len(values)}f', *values))


def frame(kind=1, data=packed(1, -2, 3), receipt=123, event=456, seq=7, dot=13,
          accuracy=2, extra=b'', nested=b''):
    inner = (b'\x08' + num(kind) + b'\x10' + num(event) + b'\x18' + num(accuracy)
             + b'\x22' + sized(data) + nested)
    # Deliberately put checkpoint metadata after the nested message.
    return sized(b'\x08' + num(seq) + b'\x22' + sized(inner) + b'\x10' + num(receipt)
                 + b'\x18' + num(dot) + extra)


class PerfLocSensorTest(unittest.TestCase):
    def test_independent_pressure_frame(self):
        wire = bytes.fromhex('14 08 01 10 09 18 02 22 0c 08 06 10 0f 22 06 0a 04 00 00 7a 44')
        self.assertEqual(list(iter_events(wire)), [Event(9, 15, 6, (1000.,))])

    def test_zero_padded_pressure_is_still_one_scalar(self):
        self.assertEqual(list(iter_events(frame(6, packed(1000., 0., -0.)))),
                         list(iter_events(frame(6, packed(1000.)))))
        for padding in [(0.,), (0., 1.), (-1., 0.), (0., 0., 0.)]:
            with self.assertRaises(InvalidRecord):
                list(iter_events(frame(6, packed(1000., *padding))))

    def test_no_sequence_or_last_dot_leakage(self):
        expected = [Event(123, 456, 1, (1., -2., 3.))]
        for seq, dot, accuracy in [(0, 0, 0), (2**47, 9876543, 3), (7, -1, -1)]:
            self.assertEqual(list(iter_events(frame(seq=seq, dot=dot, accuracy=accuracy))), expected)
        self.assertEqual(Event._fields, ('receipt_ms', 'event_ns', 'sensor_type', 'values'))
        self.assertEqual(list(iter_events(frame() + frame(dot=14))), expected * 2)

    def test_unknown_channels_never_forwarded(self):
        raw = b''.join(frame(k) for k in (3, 5, 8, 12, 17, 18, 19, 21, 1000, 65536))
        self.assertEqual(list(iter_events(raw)), [])
        self.assertEqual(list(iter_events(frame() + raw)), list(iter_events(frame())))

    def test_native_clocks_streaming_and_order(self):
        x = frame(receipt=1700000000001, event=2**55 + 3)
        stream = BytesIO(x + frame(receipt=12, event=11))
        rows = iter_events(stream)
        first = next(rows)
        self.assertEqual(stream.tell(), len(x))
        self.assertEqual(first[:2], (1700000000001, 2**55 + 3))
        self.assertEqual(next(rows)[:2], (12, 11))
        self.assertEqual(list(rows), [])
        self.assertFalse(stream.closed)

    def test_channel_dimensions_and_repeated_encoding(self):
        for kind in (1, 2, 4, 9, 10, 11, 15, 20):
            data = packed(1) + b'\x0d' + pack('<f', -2.) + packed(3)
            self.assertEqual(next(iter_events(frame(kind, data))).values, (1., -2., 3.))
        for kind in (11, 15, 20):
            for n in (4, 5):
                row = next(iter_events(frame(kind, packed(*range(n)))))
                self.assertEqual(row.values, tuple(range(n)))
        for kind in (14, 16, 35):
            row = next(iter_events(frame(kind, packed(*range(6)))))
            self.assertEqual(row.values, tuple(range(6)))

    def test_truncated_damaged_or_ambiguous(self):
        for n in range(1, len(frame())):
            with self.assertRaises(InvalidRecord):
                list(iter_events(frame()[:n]))
        for raw in [b'\x00', b'\x80', b'\x80\x00', b'\xff' * 11, num(4097),
                    sized(b'\x10\x01'), sized(b'\x22\x00'), frame(receipt=-1), frame(event=-1),
                    frame(extra=b'\x10\x00'), frame(extra=b'\x18\x04'), frame(extra=b'\x00'),
                    frame(nested=b'\x08\x02'), frame(data=b'\x0a\x04\xff'), frame(data=b'\x0a\x03abc'),
                    frame(data=b'\x08\x01'), frame(data=packed(float('nan'), 1, 2)),
                    frame(data=packed(1, 2, float('inf'))), frame(6), frame(14), frame(data=b'')]:
            with self.subTest(raw=raw), self.assertRaises(InvalidRecord):
                list(iter_events(raw))
        self.assertEqual(list(iter_events(b'')), [])

    def test_does_not_skip_to_next_frame_after_error(self):
        it = iter_events(frame() + b'\x00' + frame())
        next(it)
        with self.assertRaises(InvalidRecord):
            next(it)
        self.assertEqual(list(it), [])


if __name__ == '__main__':
    unittest.main()
