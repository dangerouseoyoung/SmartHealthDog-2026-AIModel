"""Strict offline tests: issue date split over OCR paragraph fragments."""
from ocr.health_check_parser import HealthCheckParser


def block(text, cx, cy):
    return {
        "text": text, "confidence": 0.91,
        "x1": cx - 14, "x2": cx + 14,
        "y1": cy - 8, "y2": cy + 8,
        "center_x": cx, "center_y": cy, "bbox": [],
    }


def test_legal_footer_issue_date_split_into_five_blocks():
    blocks = [
        block("진단 연월일", 80, 660), block("2026 년 11 월 12 일", 300, 660),
        block("「 수의 사법 」 제 12 조 및 같은 법 시행 규칙 제 9 조에 따라 위와 같이 증명 합니다 .", 389, 876),
        block("2026 년", 660, 913),
        block("11", 768, 913), block("월", 791, 915),
        block("12", 852, 913), block("일", 896, 914),
        block("동물 병원 명칭 :", 307, 958),
    ]
    result = HealthCheckParser().parse({"blocks": blocks})
    assert result["diagnosis_date"] == "2026-11-12"
    assert result["document_date"] == "2026-11-12"


def test_legal_footer_without_explicit_date_must_not_borrow_diagnosis_date():
    blocks = [
        block("진단 연월일", 80, 660), block("2026 년 11 월 12 일", 300, 660),
        block("「 수의 사법 」 제 12 조에 따라 위와 같이 증명 합니다 .", 389, 876),
        block("동물 병원 명칭 :", 307, 958),
    ]
    result = HealthCheckParser().parse({"blocks": blocks})
    assert result["diagnosis_date"] == "2026-11-12"
    assert result["document_date"] is None


def test_no_footer_marker_does_not_use_diagnosis_date_as_issue_date():
    blocks = [
        block("진단 연월일", 80, 660), block("2026 년 11 월 12 일", 300, 660),
        block("동물 병원 명칭 :", 307, 958),
    ]
    result = HealthCheckParser().parse({"blocks": blocks})
    assert result["diagnosis_date"] == "2026-11-12"
    assert result["document_date"] is None
