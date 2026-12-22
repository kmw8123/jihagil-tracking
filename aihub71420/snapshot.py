"""Use one already-authorized local scan. No networking, logging, or temporal state."""
import hashlib

import numpy as np
from scipy.sparse import csr_matrix

from .model import Signals, predict


class SnapshotLocator:
    """Local trained bundle supplied by caller. This class does not load arbitrary pickle files."""
    def __init__(self, bundle):
        self.model = bundle['model']
        self.atlas = bundle['atlas']
        self.chosen = bundle['chosen']
        radio = bundle['radio']
        self.salt = radio['salt']
        self.slots = {h.tobytes():int(k) for h,k in zip(radio['hashes'], radio['index'])}
        self.width = max(self.slots.values())+1

    def _index(self, ap):
        name = str(ap or '').strip().lower()
        if not name:
            return None
        return self.slots.get(hashlib.blake2b(name.encode(),key=self.salt,digest_size=16).digest())

    def locate(self, rssi_dbm, geomag_ut=None, rtt_m=None):
        """BSSID -> dBm, optional XYZ in µT, optional BSSID -> (distance, stddev) metres."""
        power = np.zeros((1,self.width),'f4')
        rtt = np.zeros_like(power)
        for ap,v in rssi_dbm.items():
            j = self._index(ap)
            if j is not None and v is not None and -120<=v<0:
                power[0,j] = max(power[0,j],v+104.)
        for ap,(v,sd) in (rtt_m or {}).items():
            j = self._index(ap)
            if j is not None and 0<v<=100 and 0<=sd<=5:
                rtt[0,j] = v
        mag = np.asarray(geomag_ut, dtype='f4')
        magnitude = np.linalg.norm(mag,axis=0) if mag.shape==(3,) and np.isfinite(mag).all() else 0.
        s = Signals(csr_matrix(power),csr_matrix(rtt),np.array([magnitude],'f4'))
        loc = predict(self.model,self.atlas,s)[self.chosen][0]
        if not np.isfinite(loc).all():
            return None
        return dict(zone_index=int(loc[0]),grid_xy=loc[1:].tolist(),floor=None)
