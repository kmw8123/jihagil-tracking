"""AI Hub 71420의 독립 Wi-Fi 관측에 기존 passage_match 신경망을 적용한다.

xy와 seed는 동일한 평면 좌표계의 미터 단위여야 한다. 단위나 좌표계가
확인되지 않은 도면 좌표, 픽셀, 위경도를 그대로 사용할 수 없다. 후보는 훈련
지점의 대표 신호로 검색하고 seed는 별도 Wi-Fi 추정에서 얻는다. 질의의 실제
위치, 층, 지점 코드 및 앞뒤 관측은 받지 않는다. 정적 수평 위치 비교용이며
보행, 층 전환 또는 실제 단말 추적의 정확도를 측정하지 않는다.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from corridor_bank.network import infer


_TOP = 24
_BATCH = 512


@lru_cache(maxsize=1)
def _weights():
    path = Path(__file__).resolve().parents[1] / 'passage_match' / 'dense.npz'
    with np.load(path, allow_pickle=False) as data:
        net = dict(data)
    if net['kernel'].shape != (29, 24):
        raise ValueError('Expected the passage_match 29-feature model')
    for value in net.values():
        value.setflags(write=False)
    return net


def _features(cos, xy, seed, d2):
    """First observation of passage_match.fingerprint.features, without motion."""
    x = np.zeros((*cos.shape, 29), dtype=np.float32)
    # No magnetic or walking similarity. Coordinates come from measured train
    # points, so survey reliability is 1 as for an unextended training marker.
    x[..., 3] = cos
    x[..., 4] = 4 * cos
    x[..., 5] = 1
    x[..., 6:12] = x[..., :6] - x[:, :1, :6]
    x[..., 12] = np.log1p(np.linalg.norm(xy - seed[:, None, :], axis=-1))
    raw = np.exp(6 * (x[..., 4] - x[:, :1, 4]))
    raw /= raw.sum(axis=1, keepdims=True)
    # Lag 0 only. The other three lags have no support. The original mean
    # includes 24 slots even when the survey has fewer than 24 valid points.
    for col, radius in ((13, 2.5), (21, 6.0)):
        kernel = np.exp(-0.5 * d2 / radius**2)
        x[..., col] = (kernel * raw[:, None, :]).sum(axis=-1)
        x[..., col + 4] = kernel.sum(axis=-1) / _TOP
    return x


def _estimate(cos, xy, seed):
    delta = xy[:, :, None, :] - xy[:, None, :, :]
    d2 = np.einsum('bijk,bijk->bij', delta, delta)
    x = _features(cos, xy, seed, d2)
    weight = infer(x, np.ones(cos.shape, bool), _weights())
    # The 3 m local peak decoder from passage_match.distant.investigate.
    kernel = np.exp(-0.5 * d2 / 3.0**2)
    density = (kernel * weight[:, None, :]).sum(axis=-1)
    peak = density.argmax(axis=1)
    local = kernel[np.arange(len(peak)), peak] * weight
    local /= local.sum(axis=1, keepdims=True)
    return np.einsum('bk,bkd->bd', local, xy)


def rerank(cos, xy, seed) -> np.ndarray:
    """Return B independent horizontal estimates in metres, shape (B, 2).

    cos is a descending (B, K) array of nonnegative Wi-Fi cosine scores.
    Supply 1 to 24 valid candidates per row, without padding. xy has shape
    (B, K, 2) and seed has shape (B, 2). No AP overlap yields two NaNs.
    The caller must verify metric coordinates and separate survey/query data.
    """
    cos = np.asarray(cos, dtype=np.float32)
    xy = np.asarray(xy, dtype=np.float64)
    seed = np.asarray(seed, dtype=np.float64)
    if (cos.ndim != 2 or not 1 <= cos.shape[1] <= _TOP
            or xy.shape != (*cos.shape, 2) or seed.shape != (len(cos), 2)):
        raise ValueError('Expected cos (B,K), xy (B,K,2), seed (B,2), 1 <= K <= 24')
    out = np.full((len(cos), 2), np.nan)
    for start in range(0, len(cos), _BATCH):
        block = slice(start, start + _BATCH)
        a, p, s = cos[block], xy[block], seed[block]
        if (not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 1.00001)
                or np.any(a[:, 1:] > a[:, :-1])):
            raise ValueError('Expected descending Wi-Fi cosine similarities in [0,1]')
        if not np.isfinite(p).all() or not np.isfinite(s).all():
            raise ValueError('Expected finite metric coordinates')
        active = a[:, 0] > 0
        if active.any():
            out[block][active] = _estimate(a[active], p[active], s[active])
    return out
