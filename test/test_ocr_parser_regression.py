"""Regression tests for joined OCR paragraphs seen in a synthetic vet certificate.

All inputs are explicitly synthetic Vision-like text/position blocks.
No Google Vision, Redis, backend network, or actual pet data is required.
"""
from ocr.health_check_parser import HealthCheckParser


def block(text, x=20, y=10, width=240):
    return dict(
        text=text, x1=x, x2=x + width, y1=y, y2=y + 20,
        center_x=x + width // 2, center_y=y + 10,
        confidence=0.94, bbox=[],
    )


def baseline_blocks():
    data = [
        ("종류", "개"),
        ("품종", "말티즈"),
        ("동물명", "초코"),
        ("병명", "알레르기 성 피부염 ( 예시 )"),
        ("발병일", "2026-11-02"),
        ("진단일", "2026-11-12"),
    ]
    blocks = []
    for i, (label, value) in enumerate(data):
        y = 30 + i * 70
        blocks += [block(label, 20, y, 95), block(value, 220, y, 260)]
    return blocks


def test_joined_treatment_notes_and_legal_footer_are_separated():
    blocks = baseline_blocks()
    blocks.append(block(
        "치료 내용 : 외용제 도포 , 피부 상태 관찰 "
        "입원 · 퇴원 일 : 해당 없음 / 비고 : 7 일 후 재검 권장 "
        "「 수의 사법 」 제 12 조 및 같은 법 시행 규칙 제 9 조에 따라 위와 같이 증명 합니다 . "
        "2026 년 11 월 12 일 샘플 동물 병원 ( 가상 )",
        20, 550, 1100,
    ))
    data = HealthCheckParser().parse({"blocks": blocks})
    assert len(data) == 17
    assert data["treatment"] == "외용제 도포 , 피부 상태 관찰"
    assert data["notes"] == "7 일 후 재검 권장"
    assert data["hospitalization_discharge_date"] is None
    # The issue date can equal the diagnosis date if separately evidenced in footer.
    assert data["document_date"] == "2026-11-12"
    assert data["diagnosis_date"] == "2026-11-12"
    assert data["disease_name"] == "알레르기 성 피부염 ( 예시 )"
    assert data["animal_name"] == "초코"


def test_standalone_treatment_field_drops_prefix_artifact():
    blocks = baseline_blocks() + [block("치료 내용 : 외용제 도포", 20, 550, 280)]
    data = HealthCheckParser().parse({"blocks": blocks})
    assert data["treatment"] == "외용제 도포"
    assert data["notes"] is None
    assert data["document_date"] is None


def test_law_footer_does_not_leak_even_without_next_field_label():
    blocks = baseline_blocks() + [block(
        "치료 내용 : 약 처방 「수의사법」 제12조 및 같은 법 시행규칙 제9조에 따라 증명합니다.",
        20, 550, 700,
    )]
    data = HealthCheckParser().parse({"blocks": blocks})
    assert data["treatment"] == "약 처방"
    assert data["document_date"] is None


def test_explicit_registration_number_in_ocr_is_used_but_not_guessed():
    blocks = baseline_blocks()
    assert HealthCheckParser().parse({"blocks": blocks})["registration_number"] is None
    blocks.append(block("동물 등록 번호 : 123456789012345", 20, 495, 600))
    assert HealthCheckParser().parse({"blocks": blocks})["registration_number"] == "123456789012345"


def test_inline_multiple_fields_supports_real_dated_hospitalization():
    blocks = baseline_blocks() + [block(
        "치료내용: 약 처방 / 입퇴원일: 2026.11.12 ~ 2026.11.14 / 비고: 재검 권장",
        20, 550, 850,
    )]
    data = HealthCheckParser().parse({"blocks": blocks})
    assert data["treatment"] == "약 처방"
    assert data["hospitalization_discharge_date"] == "2026-11-12 ~ 2026-11-14"
    assert data["notes"] == "재검 권장"
    assert data["document_date"] is None


def test_no_false_section_split_without_colon():
    parser = HealthCheckParser()
    data = parser._inline_sections("치료 후 비고 사항에 따라 피부 치료 계획을 수립함")
    assert data == {}


def test_later_treatment_label_does_not_overwrite_first_value():
    for label, later in (("치료 내용 : 첫번째 처방", "치료 : 두번째 언급"),
                         ("치료 내용 : 첫번째 처방", "치료 : 두번째 언급 / 비고 : 재검 권장")):
        blocks = baseline_blocks() + [block(label, 20, 550, 280), block(later, 20, 700, 400)]
        data = HealthCheckParser().parse({"blocks": blocks})
        assert data["treatment"] == "첫번째 처방"


def test_treatment_from_table_cells_is_not_overwritten():
    blocks = baseline_blocks() + [
        block("치료 내용", 20, 480, 95), block("첫번째 처방", 220, 480, 260),
        block("치료 : 두번째 언급", 20, 700, 280),
    ]
    assert HealthCheckParser().parse({"blocks": blocks})["treatment"] == "첫번째 처방"


def test_header_legal_text_is_not_used_as_issue_date():
    for header in ("「수의사법」 제12조 서식 <개정 2022. 7. 5.>",
                   "「수의사법」 제12조 서식 2022. 7. 5."):
        blocks = [block(header, 20, 0, 500)] + baseline_blocks()
        assert HealthCheckParser().parse({"blocks": blocks})["document_date"] is None


def test_header_legal_text_does_not_hide_real_footer_date():
    blocks = [block("「수의사법」 제12조 서식 <개정 2022. 7. 5.>", 20, 0, 500)] + baseline_blocks() + [
        block("「수의사법」 제12조에 따라 위와 같이 증명합니다.", 20, 600, 500),
        block("2026 년 11 월 12 일", 400, 640),
    ]
    assert HealthCheckParser().parse({"blocks": blocks})["document_date"] == "2026-11-12"


def test_revision_date_in_footer_is_not_issue_date():
    for footer in ("「수의사법」 제12조에 따라 증명합니다. <개정 2022. 7. 5.>",
                   "「수의사법」 제12조에 따라 증명합니다. <개정 2022. 7. 5.> 2026년 11월 12일"):
        blocks = baseline_blocks() + [block(footer, 20, 600, 700)]
        expected = "2026-11-12" if "2026" in footer else None
        assert HealthCheckParser().parse({"blocks": blocks})["document_date"] == expected


def test_revision_date_without_legal_marker_is_not_issue_date():
    blocks = baseline_blocks() + [block("별지 서식 <개정 2022. 7. 5.>", 20, 700, 400)]
    assert HealthCheckParser().parse({"blocks": blocks})["document_date"] is None


# ---------------------------------------------------------------
# 여러 줄 값
# ---------------------------------------------------------------

def parse(*extra):
    return HealthCheckParser().parse({"blocks": baseline_blocks() + list(extra)})


def test_multiline_treatment_is_kept():
    for label in ("치료 내용 : 외용제 도포", "치료 내용 외용제 도포", "치료내용: 외용제 도포"):
        data = parse(
            block(label, 20, 550), block("항생제 7일 처방", 20, 572, 150),
            block("치료 후 재진 예정", 20, 594, 160),
        )
        assert data["treatment"] == "외용제 도포 항생제 7일 처방 치료 후 재진 예정"


def test_multiline_table_cell_with_label_like_line():
    data = parse(
        block("치료내용", 20, 550, 95), block("외용제 도포", 220, 550),
        block("항생제 처방", 220, 572), block("치료 후 재진", 220, 594),
        block("예후", 20, 650, 95), block("양호", 220, 650),
    )
    assert data["treatment"] == "외용제 도포 항생제 처방 치료 후 재진"
    assert data["prognosis"] == "양호"


def test_treatment_line_split_into_fragments():
    data = parse(block("치료 내용 : 외용제", 20, 550, 200), block("하루 2회", 225, 550, 90))
    assert data["treatment"] == "외용제 하루 2회"


def test_vertically_centred_label_keeps_lines_above():
    data = parse(
        block("주요 증상", 20, 502, 95), block("발적", 220, 480),
        block("소양감", 220, 502), block("탈모", 220, 524),
        block("치료내용", 20, 602, 95), block("외용제 도포", 220, 580),
        block("항생제 처방", 220, 602), block("7일 후 재진", 220, 624),
    )
    assert data["symptoms"] == "발적 소양감 탈모"
    assert data["treatment"] == "외용제 도포 항생제 처방 7일 후 재진"


def test_two_line_cell_is_read_top_to_bottom():
    data = parse(
        block("치료내용", 20, 561, 95), block("외용제를 하루 두 번 도포", 220, 550, 300),
        block("재진", 220, 572, 50),
    )
    assert data["treatment"] == "외용제를 하루 두 번 도포 재진"


def test_top_aligned_rows_do_not_steal_previous_row_lines():
    data = parse(
        block("주요 증상", 20, 550, 95), block("발적", 220, 550), block("소양감", 220, 574),
        block("치료내용", 20, 598, 95), block("외용제", 220, 598), block("항생제", 220, 622),
    )
    assert data["symptoms"] == "발적 소양감"
    assert data["treatment"] == "외용제 항생제"


def test_continuation_stops_at_unrelated_lines():
    for text, x, y in (
        ("동물병원 명칭 : 가상", 20, 572), ("예후 양호", 20, 572),
        ("비고 : 재검", 20, 572), ("2026년 11월 12일", 20, 572),
        ("「수의사법」 제12조에 따라 증명합니다.", 20, 572),
        ("간격이 먼 문장", 20, 680), ("오른쪽 칸 문장", 400, 572),
    ):
        data = parse(block("치료 내용 : 연고", 20, 550, 200), block(text, x, y, 180))
        assert data["treatment"] == "연고", text


def test_merged_paragraph_continuation_belongs_to_last_field():
    data = parse(
        block("치료: 약 처방 / 비고: 재검 권장", 20, 550, 500),
        block("1주 후 내원", 20, 572, 120),
    )
    assert data["treatment"] == "약 처방"
    assert data["notes"] == "재검 권장 1주 후 내원"


# ---------------------------------------------------------------
# 합쳐진 동물 정보
# ---------------------------------------------------------------

def parse_animal(*extra):
    return HealthCheckParser().parse({"blocks": list(extra) + baseline_blocks()[6:]})


def test_merged_animal_fields_are_separated():
    for text in ("종류: 개 품종: 말티즈 성별: 수컷 연령: 3세",
                 "종류 개 품종 말티즈 성별 수컷 연령 3세",
                 "종 류 : 개 / 품 종 : 말티즈 / 성 별 : 수컷 / 연 령 : 3세"):
        data = parse_animal(block(text, 20, 30, 700))
        assert (data["species"], data["breed"], data["gender"], data["age"]) == (
            "개", "말티즈", "수컷", "3세"), text


def test_merged_animal_value_cell_is_separated():
    for text in ("개 품종: 말티즈 성별: 수컷", "개 품종 말티즈 성별 수컷"):
        data = parse_animal(block("종류", 20, 30, 95), block(text, 220, 30, 400))
        assert (data["species"], data["breed"], data["gender"]) == ("개", "말티즈", "수컷")


def test_animal_name_and_registration_number_are_separated():
    data = parse_animal(block("동물명 : 초코 동물등록번호 : 123456789012345", 20, 30, 600))
    assert data["animal_name"] == "초코"
    assert data["registration_number"] == "123456789012345"


def test_animal_values_are_not_guessed_or_over_split():
    data = parse_animal(block("종류 품종 개 말티즈", 20, 30, 400))
    assert data["species"] is None and data["breed"] is None
    data = parse_animal(block("특징 좌측 귀 모색 다름", 20, 30, 400))
    assert data["features"] == "좌측 귀 모색 다름"
    assert data["coat_color"] is None


# ---------------------------------------------------------------
# 고해상도 이미지
# ---------------------------------------------------------------

def scaled(blocks, factor):
    keys = ("x1", "y1", "x2", "y2", "center_x", "center_y")
    return [{**b, **{k: b[k] * factor for k in keys}} for b in blocks]


def test_high_resolution_gives_same_result():
    document = baseline_blocks() + [
        block("치료 내용 : 외용제 도포", 20, 480), block("항생제 처방", 20, 502, 150),
        block("「수의사법」 제12조에 따라 위와 같이 증명합니다.", 20, 600, 500),
        block("2026 년", 400, 640, 80), block("11 월", 500, 646, 50),
        block("12 일", 570, 640, 50),
    ]
    expected = HealthCheckParser().parse({"blocks": document})
    assert expected["document_date"] == "2026-11-12"
    for factor in (1.5, 2, 3, 4, 6):
        big = scaled(document, factor)
        before = [dict(b) for b in big]
        assert HealthCheckParser().parse({"blocks": big}) == expected, factor
        assert big == before  # 입력 블록은 수정하지 않는다


def test_high_resolution_real_layouts():
    from test_ocr_image1_blurry import IMAGE1, block as blurry_block
    from test_ocr_real_layout_offline import fixture_blocks
    for document in ([blurry_block(*row) for row in IMAGE1], fixture_blocks()):
        expected = HealthCheckParser().parse({"blocks": document})
        for factor in (2, 3, 4):
            assert HealthCheckParser().parse({"blocks": scaled(document, factor)}) == expected


def test_empty_blocks():
    assert set(HealthCheckParser().parse({"blocks": []}).values()) == {None}


# ---------------------------------------------------------------
# 입원·퇴원일 / 등록번호 오타
# ---------------------------------------------------------------

FOOTER = "「수의사법」 제12조 및 같은 법 시행규칙 제9조에 따라 위와 같이 증명합니다."


def test_no_hospitalization_does_not_borrow_issue_date():
    for label in ("입원·퇴원일: 해당 없음 / 비고: 7일 후 재검 권장",
                  "입원 · 퇴원 일 : 해당 없음", "입퇴원일 없음", "입원·퇴원일: -", "입원·퇴원일:"):
        for footer in (
            [block(FOOTER, 20, 600, 600), block("2026년 11월 12일", 400, 640)],
            [block(FOOTER + " 2026년 11월 12일", 20, 600, 800)],
        ):
            data = parse(block(label, 20, 550, 400), *footer)
            assert data["hospitalization_discharge_date"] is None, label
            assert data["document_date"] == "2026-11-12", label


def test_no_hospitalization_in_table_cell():
    data = parse(
        block("입퇴원일", 20, 550, 95), block("해당 없음", 220, 550),
        block("2026년 11월 20일", 400, 600),
    )
    assert data["hospitalization_discharge_date"] is None


def test_explicit_hospitalization_dates_are_kept():
    expected = "2026-11-12 ~ 2026-11-14"
    for blocks in (
        [block("입원·퇴원일: 2026.11.12 ~ 2026.11.14", 20, 550, 400)],
        [block("입퇴원일", 20, 550, 95), block("2026년 11월 12일", 220, 550, 150),
         block("~ 2026년 11월 14일", 380, 550, 150)],
        [block("입원 및 퇴원일", 20, 550, 120), block("2026.11.12 ~ 2026.11.14", 160, 572)],
    ):
        data = parse(*blocks, block(FOOTER, 20, 700, 600), block("2026년 11월 20일", 400, 740))
        assert data["hospitalization_discharge_date"] == expected
        assert data["document_date"] == "2026-11-20"


def test_hospitalization_does_not_use_later_field_date_in_same_paragraph():
    data = parse(block("입퇴원일: 해당 없음 / 작성일: 2026.11.20", 20, 550, 500))
    assert data["hospitalization_discharge_date"] is None
    assert data["document_date"] == "2026-11-20"


def test_empty_diagnosis_date_does_not_borrow_issue_date():
    data = HealthCheckParser().parse({"blocks": [
        block("병명", 20, 30, 95), block("피부염", 220, 30),
        block("진단일", 20, 550, 95),
        block(FOOTER, 20, 590, 600), block("2026년 11월 12일", 400, 630),
    ]})
    assert data["diagnosis_date"] is None
    assert data["document_date"] == "2026-11-12"


def test_misspelled_registration_label():
    for text in ("동물동록번호: 123456789012345", "동물 동록 번호 : 123456789012345",
                 "동물동록번호 123456789012345"):
        data = parse(block("특징", 20, 480, 60), block("왼쪽 귀 끝 갈색 반점", 220, 480),
                     block(text, 220, 510, 300))
        assert data["registration_number"] == "123456789012345", text
        assert data["features"] == "왼쪽 귀 끝 갈색 반점"


def test_misspelled_registration_label_merged_into_features():
    data = parse(block("특징", 20, 480, 60),
                 block("왼쪽 귀 끝 갈색 반점 동물동록번호 : 123456789012345", 220, 480, 500))
    assert data["registration_number"] == "123456789012345"
    assert data["features"] == "왼쪽 귀 끝 갈색 반점"
