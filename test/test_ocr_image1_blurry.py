"""Snapshot-style regression of OCR text and block centres shared by the user.

Synthetic coordinates width are approximations; field extraction must not hallucinate
information absent in the Vision output. No external calls.
"""
from ocr.health_check_parser import HealthCheckParser


def block(text, cx, cy):
    width = max(18, len(text) * 5)
    return {
        'text': text, 'confidence': 0.83,
        'x1': cx - width // 2, 'x2': cx + (width + 1) // 2,
        'y1': cy - 7, 'y2': cy + 7,
        'center_x': cx, 'center_y': cy, 'bbox': [],
    }


IMAGE1 = [
    ('진단서',237,16), ('성명',88,54), ('동물 소유자',38,63),
    ('( 관리인 )',39,82), ('주소',91,86), ('사육 장소',42,116),
    ('Pug',305,140), ('품중',265,141), ('종류',94,144),
    ('Canine',129,145), ('Castrated Male',327,168), ('정벌',264,170),
    ('동물 명',96,175), ('동물 의',47,184), ('표시',48,195),
    ('모색',265,198), ('연령 16 년 3 개월',123,201), ('특징',98,230),
    ('심장 비대 , 폐 침윤',113,258), ('별명',54,259),
    ('별명 ( 일산 )',54,282), ('2020 10.28',104,286),
    ('연월일',55,293), ('진단 연일 20201028',79,316),
    ('루소 엑스레이 검사 상 폐 침윤 이 확인 되며 폐수종 , 폐렴 , 폐출 을 의심 됩니다 . 소견',192,345),
    ('1028 일 진료 에 대한 진단서 발급 원하실',157,366),
    ('그림 사',55,391), ('수의 사법 제 12 조 및 같은 특 이하',276,437),
]


def test_image1_real_28_ocr_blocks_restored_without_guessing():
    parser = HealthCheckParser()
    result = parser.parse({'blocks': [block(*row) for row in IMAGE1]})
    assert len(result) == 17
    assert result['species'] == 'Canine'
    assert result['breed'] == 'Pug'
    assert result['gender'] == 'Castrated Male'
    assert result['age'] == '16 년 3 개월'
    assert result['animal_name'] is None
    assert result['features'] is None
    assert result['disease_name'] == '심장 비대 , 폐 침윤'
    assert result['onset_date'] == '2020-10-28'
    assert result['diagnosis_date'] == '2020-10-28'
    assert '엑스레이' in (result['prognosis'] or '')
    assert result['document_date'] is None
    assert result['notes'] is None


def test_ocr_date_with_separator_lost_after_year():
    parser = HealthCheckParser()
    assert parser.normalize_date('2020 10.28') == '2020-10-28'
    assert parser.normalize_date('2020 13.40') is None
    assert parser.normalize_date('22020 10.28') is None


def test_no_label_recovery_without_template_context():
    blocks = [block('별명', 54, 100), block('심장 비대 , 폐 침윤', 160, 100),
              block('연월일', 55, 120), block('2020 10.28', 150, 120)]
    result = HealthCheckParser().parse({'blocks': blocks})
    assert result['disease_name'] is None
    assert result['onset_date'] is None
