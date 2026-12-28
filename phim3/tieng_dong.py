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


def _lowpass(x, cutoff):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / F)
    return np.fft.irfft(X / (1 + (f / cutoff) ** 4), len(x))


def _crowd(dur, vol, rng, bright=0.25):
    # nhiễu lọc thấp thật (trước đây trung bình trượt 4 mẫu = gần như xì trắng, chói tai)
    n = int(dur * F)
    x = _lowpass(_noise(n, rng).astype(np.float64), 400 + bright * 1600)
    swell = 0.4 + 0.6 * np.sin(np.pi * np.arange(n) / n) ** 2
    x = _env((x * swell).astype(np.float32), 0.15, 0.3).astype(np.float64)
    x *= (vol * 0.09) / (np.sqrt((x ** 2).mean()) + 1e-9)  # RMS thấp, dưới thoại
    return (np.tanh(x / 0.16) * 0.16).astype(np.float32)


def _gasp(dur=1.5, rms_target=0.035, peak_cap=0.15, seed=7, kind="o"):
    """Cả sảnh ồ lên: nhiều giọng trầm 'ồ' chồng nhau, hơi thở mềm.

    Cao độ thấp (nam 100-155Hz, nữ 165-235Hz), nhích nhẹ rồi trầm xuống
    như tiếng ồ thật; formant nguyên âm ô (450/850Hz); lọc thấp 1800Hz;
    RMS khoảng -30dBFS, đỉnh nén mềm <= 0.15 — nhỏ hơn thoại rõ rệt.
    """
    rng = np.random.default_rng(seed)
    y = np.zeros(int(dur * F))
    for _ in range(34 if kind == "o" else 22):
        f0 = rng.uniform(165, 235) if rng.random() < 0.45 else rng.uniform(100, 155)
        vd = rng.uniform(0.65, 1.05) if kind == "o" else rng.uniform(0.35, 0.65)
        t = np.arange(int(vd * F)) / F
        contour = 1 + 0.07 * np.exp(-(((t / vd) - 0.12) / 0.10) ** 2) - 0.18 * (t / vd) ** 1.5
        ph = 2 * np.pi * np.cumsum(f0 * contour) / F
        x = np.zeros_like(t)
        for k in range(1, 9):
            fk = k * f0
            form = np.exp(-(((fk - 450) / 330) ** 2)) + 0.55 * np.exp(-(((fk - 850) / 300) ** 2))
            x += form / k ** 1.6 * np.sin(k * ph + rng.uniform(0, 6.28))
        br = _lowpass(rng.standard_normal(len(t)), 800)
        x = x / (np.abs(x).max() + 1e-9) + br / (np.abs(br).max() + 1e-9) * 0.18
        x *= np.sin(np.pi * np.linspace(0, 1, len(t))) ** 2.2  # vào mềm
        at = rng.uniform(0, 0.32) if kind == "o" else rng.uniform(0, max(0.01, dur - vd))
        j = int(at * F); e = min(len(y), j + len(x))
        y[j:e] += x[:e - j] * rng.uniform(0.5, 1)
    y = _lowpass(y, 1800)
    y *= rms_target / (np.sqrt((y ** 2).mean()) + 1e-9)
    return (np.tanh(y / peak_cap) * peak_cap).astype(np.float32)


def _that(ten, du_phong):
    """Tiếng đám đông giọng thật (VieNeu nhiều người chồng nhau)."""
    try:
        import tieng_that
        x = tieng_that.lay(ten, F)
    except Exception:
        x = None
    return x if x is not None else du_phong()


def tao(ten, seed=7):
    """ten: mô tả tiếng, vd 'cả sảnh ồ lên'. Trả (samples, giây)."""
    s = str(ten).lower()
    rng = np.random.default_rng(seed + len(s))
    if any(w in s for w in ("ồ lên", "o len", "ngạc nhiên", "sốc")):
        x = _that("o_len", lambda: _gasp(1.5, seed=seed + len(s)))
    elif any(w in s for w in ("cười ồ", "cười", "cuoi")):
        x = _that("cuoi_o", lambda: _gasp(1.9, seed=seed + len(s), kind="xao"))
    elif any(w in s for w in ("xôn xao", "bàn tán", "đám đông", "reo")):
        x = _that("xon_xao", lambda: _gasp(2.0, rms_target=0.028, seed=seed + len(s), kind="xao"))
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
