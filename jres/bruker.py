"""Read Bruker/TopSpin 2D JRES directories into hybrid complex (t1, F2) matrices."""

from dataclasses import dataclass, replace
from pathlib import Path
import re

import numpy as np
from scipy.interpolate import CubicSpline

from .config import Config, Grid


@dataclass(frozen=True)
class BrukerHybrid:
    """Complex hybrid (t1, F2) JRES matrix after F2-only FFT and group-delay removal."""

    signal: np.ndarray  # [T, F] complex128, ascending f2_hz
    t1_s: np.ndarray  # [T] float64
    f2_hz: np.ndarray  # [F] float64, ascending
    ppm: np.ndarray  # [F] float64, ascending
    sf_mhz: float
    sw_hz: float
    df_hz: float
    dt_s: float
    first_s: float
    grpdly: float
    pulprog: str
    title: str
    td2_complex: int


def parse_jcamp(path: Path) -> dict[str, str | list[str]]:
    """Parse Bruker JCAMP-DX parameter files (acqus, acqu2s, procs, proc2s)."""
    params: dict[str, str | list[str]] = {}
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    i = 0
    while i < len(lines):
        match = re.match(r"^##\$([^=]+)=\s*(.*)$", lines[i])
        if match:
            key = match.group(1).strip()
            val = match.group(2).strip()
            if val.startswith("("):
                values: list[str] = []
                i += 1
                while i < len(lines) and not lines[i].startswith("##"):
                    values.extend(lines[i].split())
                    i += 1
                params[key] = values
                continue
            params[key] = val
        i += 1
    return params


def load_bruker_hybrid(exp_dir: str | Path, *, si_f2: int = 32768) -> BrukerHybrid:
    """Load a Bruker 2D JRES experiment into complex (t1, F2) without F1 FFT or windowing."""
    exp_dir = Path(exp_dir)
    acqus = parse_jcamp(exp_dir / "acqus")
    acqu2s = parse_jcamp(exp_dir / "acqu2s")
    procs_path = exp_dir / "pdata" / "1" / "procs"
    procs = parse_jcamp(procs_path) if procs_path.is_file() else {}
    title_path = exp_dir / "pdata" / "1" / "title"
    title = title_path.read_text(encoding="latin-1").strip() if title_path.is_file() else ""

    td2 = int(acqus["TD"])
    td1 = int(acqu2s["TD"])
    bytorda = int(acqus.get("BYTORDA", 0))
    dtypa = int(acqus.get("DTYPA", 0))
    dtype = ("<" if bytorda == 0 else ">") + ("f8" if dtypa == 2 else "i4")
    itemsize = np.dtype(dtype).itemsize

    ser_bytes = (exp_dir / "ser").stat().st_size
    row_bytes_raw = td2 * itemsize
    if ser_bytes == td1 * row_bytes_raw:
        row_elems = td2
    else:
        # Bruker pads each FID row to a multiple of 256 bytes when TD*itemsize isn't aligned.
        padded_bytes = ((row_bytes_raw + 255) // 256) * 256
        if ser_bytes != td1 * padded_bytes:
            raise ValueError(
                f"{exp_dir}/ser: unexpected size {ser_bytes} for TD1={td1}, TD2={td2}."
            )
        row_elems = padded_bytes // itemsize

    raw = np.fromfile(exp_dir / "ser", dtype=dtype).reshape(td1, row_elems)[:, :td2]
    fid = raw[:, 0::2].astype(np.float64) + 1j * raw[:, 1::2].astype(np.float64)
    n_complex = fid.shape[1]

    if si_f2 < n_complex:
        raise ValueError(f"si_f2 ({si_f2}) must be >= TD2/2 ({n_complex}).")

    grpdly = float(acqus.get("GRPDLY", 0.0))
    n_shift = int(np.floor(grpdly)) if grpdly > 0 else 0
    frac = grpdly - n_shift if grpdly > 0 else 0.0

    fid_zf = np.zeros((td1, si_f2), dtype=np.complex128)
    valid = n_complex - n_shift
    fid_zf[:, :valid] = fid[:, n_shift:]

    # Bruker digital quadrature uses ifft for descending ppm; flipping to ascending Hz
    # preserves complex phase and matches jres.physics Lorentzian 1/(gamma + i*(f - nu)).
    spec_desc = np.fft.fftshift(np.fft.ifft(fid_zf, axis=1) * si_f2, axes=1)
    if frac != 0.0:
        bins = np.fft.fftshift(np.fft.fftfreq(si_f2)) * si_f2
        spec_desc *= np.exp(-2j * np.pi * bins * frac / si_f2)[None, :]

    sw_hz = float(acqus["SW_h"])
    sf_mhz = float(procs.get("SF", acqus["BF1"]))
    if "OFFSET" in procs:
        offset_ppm = float(procs["OFFSET"])
    else:
        o1_hz = float(acqus.get("O1", 0.0))
        offset_ppm = (o1_hz + 0.5 * sw_hz) / sf_mhz

    df_hz = sw_hz / si_f2
    ppm_desc = offset_ppm - np.arange(si_f2) * (df_hz / sf_mhz)
    ppm = np.ascontiguousarray(ppm_desc[::-1])
    f2_hz = ppm * sf_mhz
    signal = np.ascontiguousarray(spec_desc[:, ::-1])

    inf_arr = acqus.get("INF", [])
    if isinstance(inf_arr, list) and len(inf_arr) > 1 and float(inf_arr[1]) > 0:
        dt_s = float(inf_arr[1]) * 1e-6
    else:
        dt_s = 1.0 / float(acqu2s["SW_h"])

    d_arr = acqus.get("D", [])
    p_arr = acqus.get("P", [])
    d0 = float(d_arr[0]) if isinstance(d_arr, list) and len(d_arr) > 0 else 0.0
    d16 = float(d_arr[16]) if isinstance(d_arr, list) and len(d_arr) > 16 else 0.0
    p16 = float(p_arr[16]) * 1e-6 if isinstance(p_arr, list) and len(p_arr) > 16 else 0.0
    pulprog = str(acqus.get("PULPROG", "")).strip("<>")
    # For jresgpprqf, total spin-echo delay at increment 0 is 2*(4us + d0 + p16 + d16).
    first_s = 2.0 * (d0 + p16 + d16 + (4e-6 if "jresgpprqf" in pulprog else 0.0))
    t1_s = first_s + np.arange(td1, dtype=np.float64) * dt_s

    return BrukerHybrid(
        signal=signal,
        t1_s=t1_s,
        f2_hz=f2_hz,
        ppm=ppm,
        sf_mhz=sf_mhz,
        sw_hz=sw_hz,
        df_hz=df_hz,
        dt_s=dt_s,
        first_s=first_s,
        grpdly=grpdly,
        pulprog=pulprog,
        title=title,
        td2_complex=n_complex,
    )


def extract_native_roi(
    hybrid: BrukerHybrid,
    base_cfg: Config,
    *,
    center_ppm: float = 7.935,
    points: int = 800,
    sign: int = 1,
) -> tuple[np.ndarray, Config, float]:
    """Crop a native-grid (t1, F2) ROI centered near center_ppm and build a matching Config."""
    target_hz = center_ppm * hybrid.sf_mhz
    mid = int(np.argmin(np.abs(hybrid.f2_hz - target_hz)))
    half = points // 2
    lo = mid - half
    hi = lo + points
    if lo < 0 or hi > hybrid.signal.shape[1]:
        raise ValueError("Requested ROI extends beyond the F2 spectral window.")
    roi = np.ascontiguousarray(hybrid.signal[:, lo:hi])
    origin_hz = float(hybrid.f2_hz[mid])
    grid = Grid(
        echoes=int(hybrid.signal.shape[0]),
        dt_s=float(hybrid.dt_s),
        first_s=float(hybrid.first_s),
        points=int(points),
        df_hz=float(hybrid.df_hz),
        sign=int(sign),
    )
    max_center = min(
        base_cfg.model.center_limit,
        float(grid.axes()[1][-1] - base_cfg.model.j_max - grid.df_hz),
    )
    cfg = replace(
        base_cfg,
        grid=grid,
        model=replace(base_cfg.model, center_limit=max_center),
        simulation=replace(
            base_cfg.simulation,
            field_mhz=float(hybrid.sf_mhz),
            reference_ppm=float(origin_hz / hybrid.sf_mhz),
        ),
    )
    cfg.check()
    return roi, cfg, origin_hz


def resample_roi_to_config(
    hybrid: BrukerHybrid, cfg: Config, *, center_ppm: float = 7.935
) -> tuple[np.ndarray, float]:
    """Resample a Bruker hybrid spectrum onto an existing checkpoint's (t1, F2) grid."""
    t_dst, f_rel_dst = cfg.grid.axes()
    origin_hz = float(center_ppm * hybrid.sf_mhz)
    f_dst = origin_hz + f_rel_dst

    # Restrict to a padded F2 neighborhood for fast, exact cubic interpolation in F2 then t1.
    pad_hz = 20.0
    mask = (hybrid.f2_hz >= f_dst[0] - pad_hz) & (hybrid.f2_hz <= f_dst[-1] + pad_hz)
    f_src = hybrid.f2_hz[mask]
    y_src = hybrid.signal[:, mask]

    cs_f_re = CubicSpline(f_src, y_src.real, axis=1)
    cs_f_im = CubicSpline(f_src, y_src.imag, axis=1)
    y_f = cs_f_re(f_dst) + 1j * cs_f_im(f_dst)

    cs_t_re = CubicSpline(hybrid.t1_s, y_f.real, axis=0, extrapolate=True)
    cs_t_im = CubicSpline(hybrid.t1_s, y_f.imag, axis=0, extrapolate=True)
    y_resampled = np.ascontiguousarray(cs_t_re(t_dst) + 1j * cs_t_im(t_dst))
    return y_resampled, origin_hz


def subtract_edge_baseline(
    roi: np.ndarray, f_rel_hz: np.ndarray, *, edge_hz: tuple[float, float] = (-98.0, 88.0), degree: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract a smooth complex polynomial baseline per echo fitted only on ROI edge bands."""
    f = np.asarray(f_rel_hz, dtype=float)
    edge_mask = (f < edge_hz[0]) | (f > edge_hz[1])
    if edge_mask.sum() <= degree + 1:
        raise ValueError("Not enough edge points to fit the baseline polynomial.")
    fn = f / max(float(np.max(np.abs(f))), 1.0)
    design_all = np.column_stack([fn**p for p in range(degree + 1)])
    coef = np.linalg.lstsq(design_all[edge_mask], roi[:, edge_mask].T, rcond=None)[0]
    background = (design_all @ coef).T
    return np.ascontiguousarray(roi - background), np.ascontiguousarray(background)


def main():
    import argparse
    from .data import Sample, write_sample

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exp_dir", type=Path, help="Bruker experiment folder containing ser/acqus.")
    parser.add_argument("--out", type=Path, required=True, help="Output hybrid .npz path.")
    parser.add_argument("--config", default="config_ivdr600.toml")
    parser.add_argument("--si-f2", type=int, default=32768)
    parser.add_argument("--center-ppm", type=float, default=7.935)
    parser.add_argument("--no-baseline", action="store_true", help="Keep raw water-tail baseline.")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    hybrid = load_bruker_hybrid(args.exp_dir, si_f2=args.si_f2)
    roi, cfg_native, origin_hz = extract_native_roi(
        hybrid, cfg, center_ppm=args.center_ppm, points=cfg.grid.points, sign=cfg.grid.sign
    )
    if not args.no_baseline:
        roi, bg = subtract_edge_baseline(roi, cfg_native.grid.axes()[1])
        bg_frac = float(np.linalg.norm(bg) / max(np.linalg.norm(roi + bg), 1e-12))
    else:
        bg_frac = 0.0
    sample = Sample(
        signal=roi,
        labels=np.empty((0, 4), dtype=float),
        singlets=np.empty((0, 3), dtype=float),
        origin=origin_hz,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_sample(args.out, sample, cfg)
    print(
        f"Exported {args.exp_dir.name} -> {args.out} | shape={roi.shape} | "
        f"origin={origin_hz:.2f} Hz ({origin_hz / hybrid.sf_mhz:.4f} ppm) | "
        f"bg_removed={bg_frac:.3f}"
    )


if __name__ == "__main__":
    main()
