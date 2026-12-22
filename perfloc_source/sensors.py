"""NIST PerfLoc sensor_data.proto, length-delimited SensorReading frames.

Only measurement fields cross this boundary. Keep app receipt (ms) distinct
from SensorEvent time (ns since boot). No alignment, buffering by future time,
or sorting here. For causal replay release events on the receipt clock.

Schema: https://data.nist.gov/od/ds/mds2-3145/Protocol_Buffers.zip
Types: https://developer.android.com/reference/android/hardware/Sensor
Values: https://developer.android.com/reference/android/hardware/SensorEvent
"""
from io import BytesIO
from math import isfinite
from struct import iter_unpack
from typing import BinaryIO, Iterator, NamedTuple


class InvalidRecord(ValueError):
    """Broken framing or incompatible measurement. No raw bytes in errors."""


class Event(NamedTuple):
    receipt_ms: int
    event_ns: int
    sensor_type: int
    values: tuple[float, ...]


# Android type IDs. Keep raw and bias components of uncalibrated vectors
# together, never silently substitute them for calibrated measurements.
_WIDTHS = {
    1: (3,), 2: (3,), 4: (3,),    # acceleration, magnetic field, angular velocity
    6: (1, 3), 9: (3,), 10: (3,),  # pressure, gravity, linear acceleration
    11: (3, 4, 5), 15: (3, 4, 5), 20: (3, 4, 5),  # rotation, game, geomagnetic
    14: (6,), 16: (6,), 35: (6,),  # uncalibrated magnetic, gyro, acceleration
}
_MAX_FRAME = 4096


def _varint(stream, first):
    value = 0
    for shift in range(0, 70, 7):
        byte = first if not shift else stream.read(1)
        if not byte:
            raise InvalidRecord('Incomplete varint')
        n = byte[0]
        if (shift and not n) or (shift == 63 and n > 1):
            raise InvalidRecord('Invalid varint')
        value |= (n & 127) << shift
        if n < 128:
            return value
    raise InvalidRecord('Oversized varint')


def _read(stream, n):
    if n > _MAX_FRAME:
        raise InvalidRecord('Oversized message')
    data = stream.read(n)
    if len(data) != n:
        raise InvalidRecord('Incomplete message')
    return data


def _message(raw, *, sensor=False):
    # SensorReading and its SensorEvent share this wire layout: three
    # optional varints and one length-delimited nested message. Reject
    # duplicate fields rather than merge a second event into the first.
    stream = BytesIO(raw)
    seen = set()
    fields = {}
    while first := stream.read(1):
        tag = _varint(stream, first)
        if tag not in (8, 16, 24, 34) or tag in seen:
            raise InvalidRecord('Unexpected or duplicate field')
        seen.add(tag)
        value = _varint(stream, stream.read(1))
        if tag == 34:
            fields[4] = _read(stream, value)
        elif tag == 16:
            if value >= 1 << 63:
                raise InvalidRecord('Invalid clock')
            fields[2] = value
        elif tag == 8 and sensor:
            fields[1] = value
        # Discard the outer sequence number and both field 3s (last_dot_nr
        # and accuracy). They are never retained, used to filter, or logged.
    if 2 not in fields or 4 not in fields:
        raise InvalidRecord('Missing timestamp or payload')
    return fields


def _values(raw, widths):
    stream = BytesIO(raw)
    values = []
    while first := stream.read(1):
        tag = _varint(stream, first)
        if tag == 10:  # Packed repeated float, possibly multiple chunks.
            size = _varint(stream, stream.read(1))
        elif tag == 13:  # Protobuf also permits unpacked repeated fixed32.
            size = 4
        else:
            raise InvalidRecord('Unexpected sensor value field')
        if size % 4 or len(values) + size // 4 > max(widths):
            raise InvalidRecord('Invalid sensor value size')
        values.extend(x for x, in iter_unpack('<f', _read(stream, size)))
    if len(values) not in widths or not all(map(isfinite, values)):
        raise InvalidRecord('Invalid measurement')
    return tuple(values)


def iter_events(source: bytes | BinaryIO) -> Iterator[Event]:
    """Read one Sensors.pbs stream in recorder order, without closing it.

    Non-allowlisted sensor IDs are omitted. A broken frame raises InvalidRecord
    without resynchronizing. The caller must discard an incomplete replay.
    """
    stream = BytesIO(source) if isinstance(source, bytes) else source
    while first := stream.read(1):
        size = _varint(stream, first)
        frame = _message(_read(stream, size))
        receipt_ms = frame[2]
        sensor = _message(frame[4], sensor=True)
        if 1 not in sensor:
            raise InvalidRecord('Missing sensor type')
        kind = sensor[1]
        if kind in _WIDTHS:
            values = _values(sensor[4], _WIDTHS[kind])
            # Android exposes a scalar pressure in values[0]. In the NIST
            # four-phone survey the pressure array has two zero padding slots.
            if kind == 6 and len(values) == 3:
                if any(values[1:]):
                    raise InvalidRecord('Unexpected pressure padding')
                values = values[:1]
            yield Event(receipt_ms, sensor[2], kind, values)
