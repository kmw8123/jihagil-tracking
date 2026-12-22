"""IPIN 2016 UAH byte-stream adapter for the 2017 sensor readers.

2016 Track 3, Jimenez Ruiz et al., doi:10.5281/zenodo.2791530, CC BY 4.0.
App receipt times and units already agree: seconds, m/s², rad/s, µT, mbar,
GNSS degrees and Wi-Fi dBm. Keep the AHRS rotation-vector slots unchanged.
Only the Wi-Fi sensor clock may need alignment. Strip log headers and SSIDs.
"""
from hashlib import blake2s
from math import isfinite
import re


_WIDTH = {b'ACCE': 7, b'GYRO': 7, b'MAGN': 7, b'AHRS': 10, b'PRES': 5,
          b'GNSS': 11, b'POSI': 7}
_NUMERIC = re.compile(rb'[0-9+eE;.\- \t]+')
_ADDRESS = re.compile(rb'(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}')


def _convert(blob, keep_positions):
    if not isinstance(blob, bytes):
        raise TypeError('Expected log bytes')
    output = bytearray()
    magnet = None
    phase = float('-inf')
    for row in blob.splitlines():
        tag = row[:4]
        if row[4:5] != b';' or (tag == b'POSI' and not keep_positions):
            continue
        if tag in _WIDTH:
            # The magnetometer header has a stray delimiter. The measurements
            # themselves contain exactly three consecutive field components.
            if (row.rstrip(b';').count(b';') != _WIDTH[tag]-1 or
                    _NUMERIC.fullmatch(row, 5) is None):
                raise ValueError('Unexpected numeric sensor layout')
            if tag == b'MAGN':
                _, receipt, device, _ = row.split(b';', 3)
                magnet = float(receipt), float(device)
        elif tag == b'WIFI':
            fields = row.rstrip(b';').split(b';')
            if len(fields) < 6 or not _ADDRESS.fullmatch(fields[-2]):
                raise ValueError('Unexpected Wi-Fi sensor layout')
            # SSIDs can contain semicolons. The final two fields are the AP
            # and RSS. An ephemeral training dictionary can use the same token
            # on later walks without passing network names to the decoder.
            _, receipt, scan = fields[:3]
            strength = fields[-1]
            app, raw, db = float(receipt), float(scan), float(strength)
            if not all(map(isfinite, (app, raw, db))):
                raise ValueError('Nonfinite Wi-Fi reading')
            token = blake2s(fields[-2].lower(), digest_size=12, person=b'UAH16')
            if raw > 0.:
                phase = max(phase, raw-app)
            if raw <= 0. or magnet is None or not 0. <= app-magnet[0] <= 1.:
                # The downstream reader uses zero for unknown scan age.
                scan = b'0'
            elif abs(magnet[1]-raw) > 1.e8:
                # Epoch vs boot time. The fastest receipt seen so far gives
                # a lower bound on latency, not an absolute synchronization.
                # Express this age against the same magnetometer clock used
                # by slot_signal.extract.compress. Never retime a receipt.
                age = phase-(raw-app)
                scan = format(magnet[1]-age, '.17g').encode('ascii')
            row = b';'.join((tag, receipt, scan, b'', token.hexdigest().encode('ascii'), strength))
        else:
            continue
        output.extend(row)
        output.append(10)
    return bytes(output)


def training(blob: bytes) -> bytes:
    """Keep every original training POSI, including same-tick markers."""
    return _convert(blob, True)


def query(blob: bytes) -> bytes:
    """Only sensor rows. Any explicitly permitted launch is supplied separately."""
    return _convert(blob, False)
