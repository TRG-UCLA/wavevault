# SPDX-License-Identifier: GPL-3.0-only
# Adapted from the Hercules GPU WaveVault postprocessor for MP2, 2026-12-25.
"""Spectral codec for 45,000 displacement frames at 2 ms, three channels per node."""

import hashlib
import io
import json
import struct
import zlib

import numpy as np
from scipy import fft

from .spatial import plan, pred

N = 45000
dt = 0.002
p = 300
M = N + 2 * p
K = M // 20
f = fft.rfftfreq(M, dt)


def check(ticks):
    return hashlib.sha256(ticks.astype("<i8").tobytes()).hexdigest()


def coordinates(ticks):
    ticks = np.asarray(ticks)
    if ticks.ndim != 2 or ticks.shape[1] != 3 or not len(ticks) or ticks.dtype.kind not in "iu":
        raise ValueError("expected nonempty integer tick coordinates (nodes, 3)")
    return ticks


def transform(x):
    # Detrend for nonzero final displacement and continue at both endpoints.
    w = np.linspace(0.0, 1.0, N)
    pars = x[:, [0, -1]].copy()
    pad = np.empty((len(x), M), float)
    center = pad[:, p : p + N]
    np.subtract(x, pars[:, 0, None], out=center)
    center -= (pars[:, 1] - pars[:, 0])[:, None] * w
    ramp = np.sin(np.linspace(0, np.pi / 2, p)) ** 4
    pad[:, :p] = -center[:, p:0:-1] * ramp
    pad[:, -p:] = -center[:, -2 : -p - 2 : -1] * ramp[::-1]
    return pars, fft.rfft(pad, axis=1, overwrite_x=True, norm="forward")


def filt(q):
    assert M % q == 0
    return np.cos(np.pi / 2 * np.clip((f * 2 * q * dt - 0.8) / 0.18, 0, 1)) ** 2 * (
        f * 2 * q * dt < 0.98
    )


def synth(params, z):
    z[:, -1] = 0.0
    y = fft.irfft(z, n=M, axis=1, norm="forward")[:, p : p + N]
    y += params[:, 0, None]
    y += (params[:, 1] - params[:, 0])[:, None] * np.linspace(0, 1, N)
    return y


def write_block(b, data):
    b.write(struct.pack("<II", len(data), zlib.crc32(data)))
    b.write(data)


def _pack(x, ticks, q, space, tol, chunk=216):
    nw = len(ticks)
    m = M // q
    nf = m // 2 + 1

    h = f[:nf] ** 2 + 0.15**2
    multiplier = filt(q)[:nf] * h
    z = np.empty((nw * 3, nf), np.complex128)
    params = np.empty((nw * 3, 3), dtype="<f8")
    for start in range(0, len(x), chunk):
        s = slice(start, start + chunk)
        pa, c = transform(x[s])
        z[s] = c[:, :nf] * multiplier
        params[s, :2] = pa
        params[s, 2] = tol * np.sqrt((abs(z[s]) ** 2).mean(axis=1))
    params[params[:, 2] == 0, 2] = 1.0
    sig = params[:, 2].reshape(nw, 3, 1)
    z = z.view("f8").reshape(nw, 3, 2 * nf)
    hd = dict(
        fmt="gp05-p3",
        space=space,
        frames=N,
        pad=p,
        dt=dt,
        q=q,
        tol=tol,
        nw=nw,
        mesh=check(ticks),
    )
    b = io.BytesIO()
    write_block(b, json.dumps(hd, sort_keys=True).encode())
    write_block(b, params.tobytes())

    for r in plan(ticks):

        ix = r[:, 0]
        estimate = pred(z, r)
        a = np.rint((z[ix] - estimate) / sig[ix])
        if not np.isfinite(a).all() or abs(a).max() >= 2**31:
            raise ValueError("overflow encoding spatial residuals")
        # Donors carry exactly the same errors the decoder will see.
        z[ix] = estimate + a * sig[ix]
        v = a.astype("<i4")
        zig = ((v << 1) ^ (v >> 31)).astype("<u4")
        blob = np.ascontiguousarray(zig.view("u1").reshape(-1, 4).T).tobytes()
        write_block(b, zlib.compress(blob, 2))
    return b.getvalue()


def pack(x, ticks):
    """Encode float64 rows ordered node-major, then X/Y/Z. x has shape (3*nw, N)."""
    ticks = coordinates(ticks)
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (len(ticks) * 3, N):
        raise ValueError("expected 45000 samples per displacement channel")
    # Preserve the study's on-disk format tags for both rupture realizations.
    out = io.BytesIO()
    header = dict(fmt="gp05-q1", mesh=check(ticks), nw=len(ticks), space=5)
    write_block(out, json.dumps(header, sort_keys=True).encode())
    active = abs(x[:, :1024]) > 1e-10
    lengths = np.where(active.any(axis=1), active.argmax(axis=1), 1024)
    lengths[lengths < 128] = 0
    write_block(out, lengths.astype("<u2").tobytes())
    out.write(_pack(x, ticks, 20, 5, 0.0025))
    return out.getvalue()


def read_block(b, limit):
    head = b.read(8)
    if len(head) != 8:
        raise ValueError("missing block")
    sz, c = struct.unpack("<II", head)
    if sz > limit:
        raise ValueError("oversized block")
    x = b.read(sz)
    if len(x) != sz or zlib.crc32(x) != c:
        raise ValueError("bad checksum")
    return x


def coefficients(blob, ticks):
    """Recover real/imaginary pairs for direct GPU synthesis, plus trends and quiet lengths."""
    ticks = coordinates(ticks)
    nw = len(ticks)
    b = io.BytesIO(blob)
    outer = json.loads(read_block(b, 4096))
    size = 3 * nw
    tag = check(ticks)
    if outer != dict(fmt="gp05-q1", space=5, mesh=tag, nw=nw):
        raise ValueError("expected an MP2 tile for this mesh")
    lengths = np.frombuffer(read_block(b, size * 2), "<u2")
    if len(lengths) != size or np.any((lengths > 1024) | ((lengths != 0) & (lengths < 128))):
        raise ValueError("invalid quiet interval")
    hdr = json.loads(read_block(b, 4096))
    if hdr != dict(
        fmt="gp05-p3",
        space=5,
        frames=N,
        pad=p,
        dt=dt,
        q=20,
        tol=0.0025,
        nw=nw,
        mesh=tag,
    ):
        raise ValueError("incompatible spectral parameters")
    pars = np.frombuffer(read_block(b, size * 24), "<f8").reshape(size, 3)
    if not np.isfinite(pars).all() or not np.all(pars[:, 2] > 0):
        raise ValueError("bad quantization")
    sig = pars[:, 2].reshape(nw, 3, 1)
    z = np.empty((nw, 3, K + 2), float)
    for r in plan(ticks):
        length = 4 * len(r) * 3 * (K + 2)
        de = zlib.decompressobj()
        data = de.decompress(read_block(b, length + 65536), length + 1)
        if len(data) != length or not de.eof or de.unused_data:
            raise ValueError("invalid compressed spectrum")
        ids = r[:, 0]
        a = np.frombuffer(data, "u1").reshape(4, -1).T.copy().view("<u4").reshape(len(r), 3, K + 2)
        code = (a >> 1).astype("i4") ^ -((a & 1).astype("i4"))
        z[ids] = pred(z, r) + code * sig[ids]
    if b.read(1):
        raise ValueError("extra data")
    # Positive frequency components only, omitting the forced zero Nyquist term.
    spec = z.reshape(size, K + 2)[:, :K].view("complex128")
    spec /= f[: K // 2] ** 2 + 0.15**2
    spec = np.ascontiguousarray(spec.view("f8"))
    trend = np.column_stack((pars[:, :2], lengths))
    if not np.isfinite(spec).all():
        raise ValueError("bad spectrum")
    return spec, trend


def unpack(blob, ticks):
    """Return channel-major displacement in metres. Decode in batches to bound FFT workspace."""
    spec, trend = coefficients(blob, ticks)
    output = np.empty((len(spec), N))
    for start in range(0, len(spec), 216):
        rows = slice(start, start + 216)
        # The dropped Nyquist bin is always zero. Keep the last positive frequency.
        z = np.pad(spec[rows].view(np.complex128), ((0, 0), (0, 1)))
        output[rows] = synth(trend[rows, :2], z)
        lengths = trend[rows, 2:3]
        u = np.clip(2 * np.arange(1024) / np.maximum(lengths - 1, 1) - 1, 0.0, 1.0)
        u[lengths[:, 0] == 0] = 1.0
        output[rows, :1024] *= u * u * u * (10 + u * (-15 + 6 * u))
        if not np.isfinite(output[rows]).all():
            raise ValueError("nonfinite decoded history")
    return output
