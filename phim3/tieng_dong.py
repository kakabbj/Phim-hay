"""Tiếng động tổng hợp cho Phim Hay (dòng TIẾNG: trong kịch bản).

Không cần file âm thanh ngoài: mọi tiếng đều sinh bằng numpy.
Trả về mảng float32 mono, biên độ <= 0.9, tần số lấy mẫu F.
"""
import numpy as np

F = 48000


def _noise(n, rng):
    return rng.standard_normal(n).astype(np.float32)


def _env(x, attack=0.01, decay=None):
    n = len(x)
    a = min(n, int(attack * F))
    if a:
        x[:a] *= np.linspace(0, 1, a, dtype=np.float32)
    d = n if decay is None else min(n, int(decay * F))
    if d:
        x[-d:] *= np.linspace(1, 0, d, dtype=np.float32) ** 1.5
    return x


def _tone(freq, dur, vol=0.5, slide=0.0):
    t = np.arange(int(dur * F), dtype=np.float32) / F
    f = freq * (1 + slide * t / max(dur, 0.01))
    return (np.sin(2 * np.pi * np.cumsum(f) / F) * vol).astype(np.float32)


def _crowd(dur, vol, rng, bright=0.25):
    n = int(dur * F)
    x = _noise(n, rng)
    # lọc thấp đơn giản: trung bình trượt
    k = max(2, int(1 / max(bright, 0.02)))
    x = np.convolve(x, np.ones(k, dtype=np.float32) / k, mode="same")
    swell = 0.4 + 0.6 * np.sin(np.pi * np.arange(n, dtype=np.float32) / n) ** 2
    return _env(x * swell * vol * 3, 0.15, 0.3)


def tao(ten, seed=7):
    """ten: mô tả tiếng, vd 'cả sảnh ồ lên'. Trả (samples, giây)."""
    s = str(ten).lower()
    rng = np.random.default_rng(seed + len(s))
    if any(w in s for w in ("ồ lên", "o len", "ngạc nhiên", "sốc")):
        x = _crowd(1.6, 0.5, rng) + np.pad(_tone(520, 0.5, 0.12, 0.5), (int(0.1 * F), int(1.0 * F)))
    elif any(w in s for w in ("xôn xao", "bàn tán", "đám đông", "reo")):
        x = _crowd(2.0, 0.4, rng)
    elif "vỗ tay" in s or "vo tay" in s:
        x = np.zeros(int(1.8 * F), dtype=np.float32)
        for i in range(28):
            at = int(rng.uniform(0, 1.5) * F)
            clap = _env(_noise(int(0.05 * F), rng) * 0.5, 0.002, 0.05)
            x[at:at + len(clap)] += clap
    elif "chuông điện thoại" in s or "điện thoại reo" in s:
        x = np.concatenate([_tone(1050, 0.18, 0.3), np.zeros(int(0.12 * F), np.float32)] * 4)
    elif "chuông cửa" in s:
        x = np.concatenate([_tone(880, 0.35, 0.35), _tone(660, 0.5, 0.35)])
    elif "chuông chùa" in s or "chuông" in s:
        x = _env(_tone(392, 2.2, 0.5) + _tone(784, 2.2, 0.18), 0.005, 2.0)
    elif "sập cửa" in s or "đóng cửa" in s:
        x = _env(_noise(int(0.25 * F), rng) * 0.8 + _tone(70, 0.25, 0.7), 0.002, 0.22)
    elif "mưa" in s:
        x = _crowd(2.5, 0.35, rng, bright=0.6)
    elif "khóc" in s:
        x = np.concatenate([_tone(620, 0.28, 0.3, -0.25), np.zeros(int(0.15 * F), np.float32)] * 3)
    elif "vỡ" in s:
        x = _env(_noise(int(0.7 * F), rng) * 0.7, 0.001, 0.6)
        for f in (2400, 3100, 1900):
            x[:int(0.3 * F)] += _env(_tone(f, 0.3, 0.15), 0.001, 0.28)
    elif "còi xe" in s:
        x = np.concatenate([_tone(440, 0.35, 0.4), np.zeros(int(0.1 * F), np.float32), _tone(440, 0.5, 0.4)])
    elif "xe" in s:
        x = _crowd(1.8, 0.45, rng, bright=0.12)
    elif "tát" in s:
        x = _env(_noise(int(0.12 * F), rng) * 0.9, 0.001, 0.1)
    elif "trống" in s:
        x = np.concatenate([_env(_tone(90, 0.3, 0.8), 0.002, 0.28), np.zeros(int(0.15 * F), np.float32)] * 4)
    elif "ngựa" in s:
        x = _tone(900, 0.7, 0.35, -0.4)
    elif "cười" in s:
        x = np.concatenate([_tone(700 + 80 * i, 0.12, 0.25) for i in range(5)])
    elif "bước chân" in s:
        x = np.zeros(int(1.6 * F), dtype=np.float32)
        for i in range(4):
            at = int((0.1 + i * 0.38) * F)
            step = _env(_noise(int(0.08 * F), rng) * 0.4, 0.002, 0.07)
            x[at:at + len(step)] += step
    else:
        x = _crowd(1.2, 0.3, rng)
    x = np.clip(x, -0.9, 0.9).astype(np.float32)
    return x, len(x) / F
