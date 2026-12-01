
# respiratory_pipeline.py

import json
import logging
import subprocess
import sys

from pathlib import Path


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
RESPIRATION_ROOT = PROJECT_ROOT / "respiration"

ANALYSIS_MODULE = "src.fast_respiration"


class RespiratoryPipelineError(Exception):
    """AI 파이프라인 실행 오류."""


class RespiratoryMeasurementError(Exception):
    """신뢰할 수 있는 호흡수 측정 결과가 없는 경우."""


def _run_command(
    stage_name: str,
    command: list[str],
    log_dir: Path,
    timeout: int,
) -> None:
    """분석 단계를 실행하고 로그를 파일로 저장한다."""

    log_path = log_dir / f"{stage_name}.log"

    logger.info("Starting stage: %s", stage_name)

    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            subprocess.run(
                command,
                cwd=str(RESPIRATION_ROOT),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=timeout,
                text=True,
            )

    except subprocess.TimeoutExpired as exc:
        raise RespiratoryPipelineError(
            f"{stage_name} stage timed out"
        ) from exc

    except subprocess.CalledProcessError as exc:
        raise RespiratoryPipelineError(
            f"{stage_name} stage failed. Log: {log_path}"
        ) from exc

    logger.info("Completed stage: %s", stage_name)


def _validate_result(result_path: Path) -> int:
    """최종 분석 결과를 확인하고 BPM을 반환한다."""

    if not result_path.is_file():
        raise RespiratoryPipelineError(
            f"Result file not found: {result_path}"
        )

    try:
        with result_path.open("r", encoding="utf-8") as file:
            result = json.load(file)

    except (OSError, json.JSONDecodeError) as exc:
        raise RespiratoryPipelineError(
            "Cannot read measurement_result.json"
        ) from exc

    if result.get("status") != "success":
        reason_code = (
            result.get("reason_code")
            or "MEASUREMENT_FAILED"
        )
        raise RespiratoryMeasurementError(reason_code)

    respiratory_rate = result.get("respiratory_rate")

    if (
        not isinstance(respiratory_rate, int)
        or isinstance(respiratory_rate, bool)
        or respiratory_rate <= 0
    ):
        raise RespiratoryPipelineError(
            "Invalid respiratory_rate"
        )

    return respiratory_rate


def run_respiratory_pipeline(
    video_path: str | Path,
    work_dir: str | Path,
    model_path: str | Path,
    device: str = "0",
    stage_timeout: int = 900,
) -> dict:
    """
    영상에서 호흡수를 추정한다.

    Returns:
        {
            "status": "success",
            "respiratory_rate": 25,
            "reason_code": None
        }
    """

    video_path = Path(video_path).resolve()
    work_dir = Path(work_dir).resolve()
    model_path = Path(model_path).resolve()

    if not video_path.is_file():
        raise RespiratoryPipelineError(
            f"Video not found: {video_path}"
        )

    if not RESPIRATION_ROOT.is_dir():
        raise RespiratoryPipelineError(
            f"Respiration directory not found: {RESPIRATION_ROOT}"
        )

    if not model_path.is_file():
        raise RespiratoryPipelineError(
            f"YOLO model not found: {model_path}"
        )

    work_dir.mkdir(parents=True, exist_ok=True)

    log_dir = work_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    analysis_dir = work_dir / "respiratory_analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    python = sys.executable

    # ----------------------------------------------
    # 1. Respiratory Analysis
    # ----------------------------------------------

    analysis_command = [
        python,
        "-m",
        ANALYSIS_MODULE,
        "--video", str(video_path),
        "--model", str(model_path),
        "--device", str(device),
        "--output-dir", str(analysis_dir),
    ]

    _run_command(
        "respiratory_analysis",
        analysis_command,
        log_dir,
        stage_timeout,
    )

    # ----------------------------------------------
    # 2. Final Result
    # ----------------------------------------------

    result_path = analysis_dir / "measurement_result.json"

    respiratory_rate = _validate_result(result_path)

    logger.info(
        "Respiratory analysis completed: %d BPM",
        respiratory_rate,
    )

    return {
        "status": "success",
        "respiratory_rate": respiratory_rate,
        "reason_code": None,
    }
