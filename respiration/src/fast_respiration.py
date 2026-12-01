"""영상 한 개에서 호흡수를 추정하는 고속 분석 모듈.

저해상도·저fps로 Optical Flow를 계산하고, 움직임이 적은 구간을 창 단위로
분석한 뒤 창들의 합의가 있을 때만 호흡수를 보고한다.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt
from ultralytics import YOLO

COCO_CAT = 15
COCO_DOG = 16


@dataclass(frozen=True)
class RespirationConfig:
    # 추출
    target_fps: float = 10.0
    frame_width: int = 640
    cell_size: int = 16
    segment_interval_sec: float = 1.0
    target_class_ids: tuple[int, ...] = (COCO_CAT, COCO_DOG)
    confidence: float = 0.25

    # 호흡 주파수 범위
    min_bpm: float = 12.0
    max_bpm: float = 75.0

    # 창 분석
    window_sec: float = 20.0
    hop_sec: float = 5.0
    min_cell_coverage: float = 0.9
    min_cells: int = 6
    top_fraction: float = 0.25
    peak_band_bpm: float = 1.5
    min_window_confidence: float = 0.25
    harmonic_ratio: float = 0.6

    # 큰 움직임 제외
    motion_k: float = 6.0
    motion_floor: float = 0.6
    motion_pad_sec: float = 0.5
    max_bad_fraction: float = 0.15

    # 창 간 합의
    cluster_bpm: float = 3.0
    min_windows: int = 2
    min_support: float = 0.5


def _select_mask(result, previous_box, size):
    """연속성이 가장 높은 대상의 마스크와 박스를 고른다."""

    if result.masks is None or not len(result.boxes):
        return None, previous_box

    boxes = result.boxes.xyxy.cpu().numpy()

    if previous_box is None:
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        scores = areas * result.boxes.conf.cpu().numpy()
    else:
        dx = (boxes[:, 0] + boxes[:, 2] - previous_box[0] - previous_box[2]) / 2
        dy = (boxes[:, 1] + boxes[:, 3] - previous_box[1] - previous_box[3]) / 2
        scores = -np.hypot(dx, dy)

    index = int(np.argmax(scores))
    mask = result.masks.data[index].cpu().numpy()
    mask = cv2.resize(
        (mask > 0.5).astype(np.uint8),
        size,
        interpolation=cv2.INTER_NEAREST,
    )

    return mask, boxes[index]


def extract_motion(
    video_path: Path,
    model_path: Path,
    device: str,
    config: RespirationConfig,
) -> dict | None:
    """격자 셀별 배경 보정 Optical Flow를 추출한다."""

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or source_width <= 0 or source_height <= 0:
        capture.release()
        raise RuntimeError("Invalid video properties")

    step = max(1, round(fps / config.target_fps))
    effective_fps = fps / step
    segment_every = max(1, round(config.segment_interval_sec * effective_fps))

    width = config.frame_width
    height = int(round(source_height * width / source_width / 2) * 2)
    rows, cols = height // config.cell_size, width // config.cell_size

    model = YOLO(str(model_path))
    kernel = np.ones((15, 15), np.uint8)

    previous_gray = None
    mask = None
    previous_box = None
    flow_x, flow_y = [], []
    frame_index = sample_index = 0

    try:
        while capture.grab():
            if frame_index % step:
                frame_index += 1
                continue

            ok, frame = capture.retrieve()

            if not ok:
                break

            small = cv2.resize(
                frame,
                (width, height),
                interpolation=cv2.INTER_AREA,
            )
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            if sample_index % segment_every == 0:
                result = model.predict(
                    small,
                    classes=list(config.target_class_ids),
                    conf=config.confidence,
                    imgsz=640,
                    device=device,
                    verbose=False,
                )[0]
                mask, previous_box = _select_mask(
                    result,
                    previous_box,
                    (width, height),
                )

            if previous_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    previous_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                current = (
                    mask
                    if mask is not None
                    else np.zeros((height, width), np.uint8)
                )

                background = cv2.dilate(current, kernel) == 0
                vectors = flow[::2, ::2][background[::2, ::2]]
                global_motion = (
                    np.median(vectors, axis=0)
                    if len(vectors) >= 100
                    else np.zeros(2)
                )
                compensated = flow - global_motion

                weight = current.astype(np.float32)
                cell_size = (cols, rows)
                area = cv2.resize(weight, cell_size, interpolation=cv2.INTER_AREA)
                sum_x = cv2.resize(
                    compensated[..., 0] * weight,
                    cell_size,
                    interpolation=cv2.INTER_AREA,
                )
                sum_y = cv2.resize(
                    compensated[..., 1] * weight,
                    cell_size,
                    interpolation=cv2.INTER_AREA,
                )

                with np.errstate(invalid="ignore", divide="ignore"):
                    flow_x.append(
                        np.where(area > 0.5, sum_x / area, np.nan).astype(np.float32)
                    )
                    flow_y.append(
                        np.where(area > 0.5, sum_y / area, np.nan).astype(np.float32)
                    )

            previous_gray = gray
            sample_index += 1
            frame_index += 1

    finally:
        capture.release()

    if not flow_y:
        return None

    return {
        "fx": np.stack(flow_x),
        "fy": np.stack(flow_y),
        "eff": effective_fps,
    }


def _motion_mask(fx, fy, fps, config):
    """몸 전체가 크게 움직인 샘플을 표시한다."""

    magnitude = np.sqrt(fx ** 2 + fy ** 2)
    valid = np.isfinite(magnitude).any(axis=(1, 2))
    level = np.full(len(magnitude), np.inf)

    if valid.any():
        level[valid] = np.nanmedian(magnitude[valid], axis=(1, 2))

    finite = level[np.isfinite(level)]

    if not len(finite):
        return np.ones(len(magnitude), dtype=bool)

    median = np.median(finite)
    mad = 1.4826 * np.median(np.abs(finite - median)) + 1e-6
    bad = level > max(median + config.motion_k * mad, config.motion_floor)

    pad = int(round(config.motion_pad_sec * fps))

    if pad and bad.any():
        bad = np.convolve(bad, np.ones(2 * pad + 1), "same") > 0

    return bad


def _fill_missing(signal):
    index = np.arange(len(signal))
    valid = np.isfinite(signal)
    return np.interp(index, index[valid], signal[valid])


def _spectrum(signal, fps, config):
    n_fft = max(4096, 4 * len(signal))
    power = np.abs(
        np.fft.rfft((signal - signal.mean()) * np.hanning(len(signal)), n_fft)
    ) ** 2
    bpm = np.fft.rfftfreq(n_fft, 1 / fps) * 60
    band = (bpm >= config.min_bpm) & (bpm <= config.max_bpm)
    return bpm[band], power[band]


def _peak_confidence(bpm, power, frequency, config):
    near = np.abs(bpm - frequency) <= config.peak_band_bpm
    return power[near].sum() / (power.sum() + 1e-12)


def _estimate_window(fx, fy, fps, sos, config):
    coverage = np.isfinite(fy).mean(axis=0)
    rows, cols = np.where(coverage >= config.min_cell_coverage)

    if len(rows) < config.min_cells:
        return None

    signals, scores = [], []

    for row, col in zip(rows, cols):
        for values in (fy, fx):
            filtered = sosfiltfilt(
                sos,
                detrend(_fill_missing(values[:, row, col])),
            )
            deviation = filtered.std()

            if deviation < 1e-6:
                continue

            bpm, power = _spectrum(filtered, fps, config)
            peak = bpm[int(np.argmax(power))]
            signals.append(filtered / deviation)
            scores.append(_peak_confidence(bpm, power, peak, config))

    if len(signals) < config.min_cells:
        return None

    signals = np.asarray(signals)
    scores = np.asarray(scores)
    keep_count = max(config.min_cells, int(len(scores) * config.top_fraction))
    keep = np.argsort(scores)[-keep_count:]

    # 신호가 가장 뚜렷한 셀들의 공통 주기 성분을 사용한다.
    components, _, _ = np.linalg.svd(signals[keep].T, full_matrices=False)
    bpm, power = _spectrum(components[:, 0], fps, config)

    peak_index = int(np.argmax(power))
    frequency = float(bpm[peak_index])

    # 고조파를 호흡수로 오인하지 않도록 기본 주파수를 우선한다.
    half = frequency / 2

    if half >= config.min_bpm:
        center = int(np.argmin(np.abs(bpm - half)))
        left, right = max(0, center - 8), min(len(power), center + 9)
        candidate = left + int(np.argmax(power[left:right]))

        if power[candidate] >= config.harmonic_ratio * power[peak_index]:
            frequency = float(bpm[candidate])

    return frequency, float(_peak_confidence(bpm, power, frequency, config))


def estimate_rate(motion: dict, config: RespirationConfig) -> dict:
    """창별 추정값의 가중 합의로 호흡수를 계산한다."""

    fx, fy, fps = motion["fx"], motion["fy"], float(motion["eff"])
    bad = _motion_mask(fx, fy, fps, config)
    window = int(round(config.window_sec * fps))
    hop = int(round(config.hop_sec * fps))
    sos = butter(
        3,
        [config.min_bpm / 60, config.max_bpm / 60],
        "bandpass",
        fs=fps,
        output="sos",
    )

    estimates = []

    for start in range(0, max(1, len(fy) - window + 1), hop):
        end = start + window

        if end > len(fy) or bad[start:end].mean() > config.max_bad_fraction:
            continue

        window_x = fx[start:end].copy()
        window_y = fy[start:end].copy()
        window_x[bad[start:end]] = np.nan
        window_y[bad[start:end]] = np.nan

        estimate = _estimate_window(window_x, window_y, fps, sos, config)

        if estimate and estimate[1] >= config.min_window_confidence:
            estimates.append(estimate)

    if len(estimates) < config.min_windows:
        return {
            "bpm": None,
            "reason": "INSUFFICIENT_WINDOWS",
            "windows": len(estimates),
            "support": 0.0,
        }

    rates = np.array([item[0] for item in estimates])
    weights = np.array([item[1] for item in estimates])

    best_members = None
    best_weight = -1.0

    for rate in rates:
        members = np.abs(rates - rate) <= config.cluster_bpm / 2
        weight = weights[members].sum()

        if weight > best_weight:
            best_members, best_weight = members, weight

    support = float(best_weight / weights.sum())

    if best_members.sum() < config.min_windows or support < config.min_support:
        return {
            "bpm": None,
            "reason": "NO_CONSENSUS",
            "windows": len(estimates),
            "support": support,
        }

    order = np.argsort(rates[best_members])
    cumulative = np.cumsum(weights[best_members][order])
    median_index = np.searchsorted(cumulative, cumulative[-1] / 2)

    return {
        "bpm": float(rates[best_members][order][median_index]),
        "reason": None,
        "windows": len(estimates),
        "support": support,
    }


def analyze_video(
    video_path: Path,
    model_path: Path,
    output_dir: Path,
    device: str = "0",
    config: RespirationConfig = RespirationConfig(),
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    motion = extract_motion(video_path, model_path, device, config)

    if motion is None:
        estimate = {
            "bpm": None,
            "reason": "NO_MOTION_DATA",
            "windows": 0,
            "support": 0.0,
        }
    else:
        estimate = estimate_rate(motion, config)

    if estimate["bpm"] is None:
        result = {
            "status": "measurement_failed",
            "respiratory_rate": None,
            "reason_code": estimate["reason"],
        }
    else:
        result = {
            "status": "success",
            "respiratory_rate": int(round(estimate["bpm"])),
            "reason_code": None,
        }

    (output_dir / "measurement_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "analysis_metadata.json").write_text(
        json.dumps(
            {"config": asdict(config), "estimate": estimate},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    result = analyze_video(
        video_path=args.video,
        model_path=args.model,
        output_dir=args.output_dir,
        device=args.device,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
