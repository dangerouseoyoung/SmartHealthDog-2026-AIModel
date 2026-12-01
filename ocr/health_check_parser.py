import re
from datetime import date
from difflib import SequenceMatcher
from statistics import median

from ocr.health_check_fields import (
    FIELD_ALIASES,
    MULTILINE_FIELDS,
    DATE_FIELDS
)


# 파서의 픽셀 기준값이 전제하는 글자 높이
REFERENCE_LINE_HEIGHT = 18
MAX_LINE_HEIGHT = 24

ANIMAL_FIELDS = (
    "species", "breed", "animal_name", "registration_number",
    "gender", "age", "coat_color", "features",
)

# 진단서 하단의 발급자 정보 (항목 값이 아님)
FOOTER_INFO_PATTERN = re.compile(
    r"동\s*물\s*병\s*원\s*(?:명\s*칭|주\s*소|전\s*화|[:：])|병\s*원\s*명"
    r"|면\s*허\s*번\s*호|수\s*의\s*사\s*(?:성\s*명|[:：])|위\s*와\s*같이\s*증\s*명"
    r"|(?:전\s*화|주\s*소)\s*(?:번\s*호)?\s*[:：]"
)
DATE_ONLY_PATTERN = re.compile(
    r"\s*20\d{2}\s*[년./\-]\s*\d{1,2}\s*[월./\-]\s*\d{1,2}\s*[일.]?\s*"
)


class HealthCheckParser:

    def __init__(self):
        self.aliases = FIELD_ALIASES

        # 병명 자체가 아니라 병명의 상태/구분을 나타내는 표현
        # 특정 질병명과는 무관함
        self.disease_meta_labels = [
            "임상적 추정",
            "임상적추정",
            "최종 진단",
            "최종진단"
        ]

    # =========================================================
    # 기본 텍스트 처리
    # =========================================================

    @staticmethod
    def normalize(text):

        if not text:
            return ""

        text = text.lower().strip()

        text = re.sub(
            r"[\s:：|·ㆍ_\-\[\]{}<>]",
            "",
            text
        )

        return text

    @staticmethod
    def clean_value(value):

        if value is None:
            return None

        value = re.sub(
            r"\s+",
            " ",
            value
        ).strip()

        value = value.strip(
            "|:："
        ).strip()

        if not value:
            return None

        return value

    # =========================================================
    # Alias 목록
    # =========================================================

    def alias_candidates(self):

        candidates = []

        for field, aliases in self.aliases.items():

            for alias in aliases:

                candidates.append(
                    (
                        field,
                        alias,
                        self.normalize(alias)
                    )
                )

        # 긴 라벨부터 검사
        candidates.sort(
            key=lambda x: len(x[2]),
            reverse=True
        )

        return candidates

    # =========================================================
    # 라벨 탐지
    # =========================================================

    def detect_label(self, text):

        normalized_text = self.normalize(
            text
        )

        if not normalized_text:
            return None, None

        # -----------------------------------------------------
        # 1. 정확 일치 또는 "라벨 + 값"
        # -----------------------------------------------------

        for (
            field,
            alias,
            normalized_alias
        ) in self.alias_candidates():

            if normalized_text == normalized_alias:
                return field, alias

            if (
                len(normalized_alias) >= 2
                and
                normalized_text.startswith(
                    normalized_alias
                )
            ):
                return field, alias

        # -----------------------------------------------------
        # 2. OCR이 긴 라벨을 조금 틀린 경우
        # -----------------------------------------------------

        best_match = None
        best_score = 0

        for (
            field,
            alias,
            normalized_alias
        ) in self.alias_candidates():

            # 짧은 단어 fuzzy matching 금지
            if len(normalized_alias) < 4:
                continue

            # 너무 긴 문장을 라벨로 오인하지 않도록 제한
            if (
                len(normalized_text)
                > len(normalized_alias) + 3
            ):
                continue

            score = SequenceMatcher(
                None,
                normalized_text,
                normalized_alias
            ).ratio()

            if score > best_score:

                best_score = score

                best_match = (
                    field,
                    alias
                )

        if (
            best_match is not None
            and best_score >= 0.82
        ):
            return best_match

        return None, None

    # =========================================================
    # OCR 블록 크기
    # =========================================================

    @staticmethod
    def width(block):

        return max(
            block["x2"]
            - block["x1"],
            1
        )

    @staticmethod
    def height(block):

        return max(
            block["y2"]
            - block["y1"],
            1
        )

    # =========================================================
    # 같은 행인지 판단
    # =========================================================

    def same_row(
        self,
        a,
        b
    ):

        tolerance = max(
            max(
                self.height(a),
                self.height(b)
            ) * 0.65,
            12
        )

        return (
            abs(
                a["center_y"]
                - b["center_y"]
            )
            <= tolerance
        )

    # =========================================================
    # Inline 값 추출
    # =========================================================

    def extract_inline_value(
        self,
        text,
        alias
    ):

        # alias 내부의 공백 차이 허용
        compact_alias = r"\s*".join(re.escape(char) for char in alias if not char.isspace())

        match = re.search(
            compact_alias,
            text,
            flags=re.IGNORECASE
        )

        if match:

            value = text[
                match.end():
            ].strip(
                " :：|-"
            )

            if value:

                # 예:
                # 동물명(동물등록번호)
                # 여기서 (동물등록번호)를 동물명으로
                # 잘못 처리하는 것을 방지
                if (
                    value.startswith("(")
                    and
                    value.endswith(")")
                ):
                    return None

                return value

        # -----------------------------------------------------
        # 단일 단어 라벨
        # -----------------------------------------------------

        normalized_text = (
            self.normalize(text)
        )

        normalized_alias = (
            self.normalize(alias)
        )

        # "동물 명"처럼 OCR이 라벨 안에 공백을 넣은 경우에는
        # 라벨의 마지막 단어("명")를 값으로 착각하면 안 된다.
        if normalized_text == normalized_alias:
            return None

        if (
            normalized_text.startswith(
                normalized_alias
            )
            and
            len(alias.split()) == 1
        ):

            parts = text.split(
                maxsplit=1
            )

            if len(parts) == 2:

                value = (
                    parts[1]
                    .strip()
                )

                if value:
                    return value

        return None

    # =========================================================
    # 분리된 라벨 결합
    # =========================================================

    def merge_split_labels(
        self,
        blocks
    ):

        result = list(
            blocks
        )

        for i in range(
            len(blocks)
        ):

            a = blocks[i]

            for j in range(
                i + 1,
                min(
                    i + 3,
                    len(blocks)
                )
            ):

                b = blocks[j]

                # 완성된 라벨과 다른 행의 텍스트를 붙이면
                # "특징 별명" 같은 가짜 inline 값이 만들어진다.
                if self.detect_label(a["text"])[0] is not None:
                    continue
                if self.detect_label(b["text"])[0] is not None:
                    continue

                # 다른 표 행 간 결합 금지. 분리된 글자 라벨만 결합한다.
                if not self.same_row(a, b):
                    continue

                vertical_distance = abs(
                    a["center_y"]
                    - b["center_y"]
                )

                if vertical_distance > 45:
                    continue

                horizontal_gap = (
                    b["x1"]
                    - a["x2"]
                )

                if horizontal_gap > 100:
                    continue

                combined = (
                    a["text"]
                    + " "
                    + b["text"]
                )

                field, _ = (
                    self.detect_label(
                        combined
                    )
                )

                if field is None:
                    continue

                x1 = min(
                    a["x1"],
                    b["x1"]
                )

                y1 = min(
                    a["y1"],
                    b["y1"]
                )

                x2 = max(
                    a["x2"],
                    b["x2"]
                )

                y2 = max(
                    a["y2"],
                    b["y2"]
                )

                result.append({
                    "text": combined,

                    "confidence": min(
                        a["confidence"],
                        b["confidence"]
                    ),

                    "bbox": [],

                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,

                    "center_x": int(
                        (x1 + x2) / 2
                    ),

                    "center_y": int(
                        (y1 + y2) / 2
                    )
                })

        result.sort(
            key=lambda block: (
                block["center_y"],
                block["center_x"]
            )
        )

        return result

    # =========================================================
    # 라벨 목록
    # =========================================================

    def find_labels(
        self,
        blocks
    ):

        labels = []

        for index, block in enumerate(
            blocks
        ):

            field, alias = (
                self.detect_label(
                    block["text"]
                )
            )

            if field is None:
                continue

            labels.append({
                "index": index,
                "field": field,
                "alias": alias,
                "block": block
            })

        return labels

    def is_label(
        self,
        block
    ):

        field, _ = (
            self.detect_label(
                block["text"]
            )
        )

        return field is not None

    # =========================================================
    # 같은 행 오른쪽 값
    # =========================================================

    def values_on_right(
        self,
        label_block,
        blocks
    ):

        candidates = []

        # 2열 표에서 오른쪽의 *다른 필드 라벨*을 넘어서
        # 값을 가져오지 않도록 칸 경계를 찾는다.
        other_labels_to_right = [
            b["x1"] for b in blocks
            if b is not label_block
            and self.is_label(b)
            and self.same_row(label_block, b)
            and b["center_x"] > label_block["center_x"]
        ]
        right_boundary = min(other_labels_to_right) if other_labels_to_right else float("inf")

        for block in blocks:

            if block is label_block:
                continue

            if self.is_label(
                block
            ):
                continue

            if not self.same_row(
                label_block,
                block
            ):
                continue

            # 반드시 라벨 오른쪽
            if (
                block["center_x"]
                <=
                label_block["center_x"]
            ):
                continue

            if block["center_x"] >= right_boundary:
                continue

            distance = max(
                0,
                block["x1"]
                - label_block["x2"]
            )

            candidates.append(
                (
                    distance,
                    block
                )
            )

        candidates.sort(
            key=lambda item: (
                item[0],
                item[1]["center_x"]
            )
        )

        return [
            item[1]
            for item
            in candidates
        ]

    # =========================================================
    # 다음 라벨 Y 좌표
    # =========================================================

    def next_label_y(
        self,
        current_label,
        labels
    ):

        current_y = (
            current_label[
                "block"
            ][
                "center_y"
            ]
        )

        following = []

        for label in labels:

            y = (
                label[
                    "block"
                ][
                    "center_y"
                ]
            )

            if y > current_y + 10:
                following.append(
                    y
                )

        if not following:
            return None

        return min(
            following
        )

    # =========================================================
    # 라벨 아래 값
    # =========================================================

    def values_below(
        self,
        label,
        blocks,
        labels
    ):

        label_block = (
            label["block"]
        )

        start_y = (
            label_block[
                "center_y"
            ]
        )

        end_y = (
            self.next_label_y(
                label,
                labels
            )
        )

        if end_y is None:

            end_y = (
                start_y
                + max(
                    self.height(
                        label_block
                    ) * 5,
                    180
                )
            )

        candidates = []

        for block in blocks:

            if block is label_block:
                continue

            if self.is_label(
                block
            ):
                continue

            cy = block[
                "center_y"
            ]

            if cy <= start_y + 5:
                continue

            if cy >= end_y - 5:
                continue

            candidates.append(
                block
            )

        candidates.sort(
            key=lambda block: (
                block["center_y"],
                block["center_x"]
            )
        )

        return candidates

    # =========================================================
    # 일반 단일 값
    # =========================================================

    def extract_single_value(
        self,
        label,
        blocks,
        labels
    ):

        block = (
            label["block"]
        )

        alias = (
            label["alias"]
        )

        # -----------------------------------------------------
        # 1. 같은 OCR 블록
        # -----------------------------------------------------

        inline = (
            self.extract_inline_value(
                block["text"],
                alias
            )
        )

        if inline:

            field, _ = (
                self.detect_label(
                    inline
                )
            )

            if field is None:
                return inline

        # -----------------------------------------------------
        # 2. 같은 행 오른쪽
        # -----------------------------------------------------

        right = (
            self.values_on_right(
                block,
                blocks
            )
        )

        if right:

            nearest = (
                right[0]
            )

            gap = max(
                0,
                nearest["x1"]
                - block["x2"]
            )

            # 다른 표 칸을 값으로 가져오는 것 방지
            max_gap = max(
                self.width(block)
                * 3,
                250
            )

            if gap <= max_gap:
                return nearest[
                    "text"
                ]

        # 단일 값은 함부로 다음 행에서
        # 가져오지 않는다.
        return None

    # =========================================================
    # 병명의 보조 라벨인지 검사
    # =========================================================

    def is_disease_meta_label(
        self,
        text
    ):

        normalized = (
            self.normalize(
                text
            )
        )

        for meta in (
            self.disease_meta_labels
        ):

            normalized_meta = (
                self.normalize(
                    meta
                )
            )

            if (
                normalized_meta
                in normalized
            ):
                return True

        return False

    # =========================================================
    # 여러 줄 값
    # =========================================================

    def extract_multiline_value(
        self,
        label,
        blocks,
        labels
    ):

        block = (
            label["block"]
        )

        alias = (
            label["alias"]
        )

        field = (
            label["field"]
        )

        values = [
            b["text"] for b in self._lines_above_label(label, blocks)
            if not (
                field == "disease_name"
                and (
                    self.is_disease_meta_label(b["text"])
                    or self.normalize_date(b["text"])
                )
            )
        ]

        # 가운데 정렬된 다른 라벨에 속한 줄은 이 항목의 값이 아니다.
        claimed = {
            id(b)
            for other in labels
            if other is not label and other["field"] in MULTILINE_FIELDS
            for b in self._lines_above_label(other, blocks)
        }
        blocks = [b for b in blocks if id(b) not in claimed]

        # -----------------------------------------------------
        # 1. 같은 OCR 블록
        # -----------------------------------------------------

        inline = (
            self.extract_inline_value(
                block["text"],
                alias
            )
        )

        if inline:

            detected_field, _ = (
                self.detect_label(
                    inline
                )
            )

            if detected_field is None:

                if not (
                    field
                    == "disease_name"
                    and
                    self.is_disease_meta_label(
                        inline
                    )
                ):
                    values.append(
                        inline
                    )

        # -----------------------------------------------------
        # 2. 같은 행 오른쪽
        # -----------------------------------------------------

        right = (
            self.values_on_right(
                block,
                blocks
            )
        )

        # 두 줄짜리 칸은 두 줄 모두 라벨과 같은 행이므로 위에서부터 읽는다.
        if right and all(
            abs(b["x1"] - right[0]["x1"]) <= self._line_height(blocks)
            for b in right
        ):
            right = sorted(right, key=lambda b: b["center_y"])

        for candidate in right:

            text = (
                candidate[
                    "text"
                ]
            )

            if (
                field
                == "disease_name"
                and
                self.is_disease_meta_label(
                    text
                )
            ):
                continue

            if text not in values:

                values.append(
                    text
                )

        # -----------------------------------------------------
        # 3. 다음 주요 라벨 전까지
        # -----------------------------------------------------

        below = (
            self.values_below(
                label,
                blocks,
                labels
            )
        )

        for candidate in below:

            text = (
                candidate[
                    "text"
                ]
            )


            # 문서 하단의 독립적인 날짜 블록 제외
            if self.normalize_date(text) and re.fullmatch(
                r"\s*20\d{2}\s*년\s*\d{1,2}\s*월\s*\d{1,2}\s*일\s*",
                text
            ):
                continue


            detected_field, _ = (
                self.detect_label(
                    text
                )
            )

            if detected_field is not None:
                continue

            if (
                field
                == "disease_name"
                and
                self.is_disease_meta_label(
                    text
                )
            ):
                continue

            # 여러 줄 필드에서도 왼쪽의 다른 라벨이나
            # 다른 표 행의 날짜를 값으로 가져오지 않게 한다.
            if candidate["center_x"] <= block["center_x"] + 8:
                continue
            if field == "disease_name" and self.normalize_date(text):
                continue

            if text not in values:

                values.append(
                    text
                )

        # 라벨과 같은 블록 또는 오른쪽 칸에서 시작한 값의 다음 줄들
        base = block if inline else (right[0] if right else None)
        if base is not None:
            for text in self._continuation_lines(base, blocks, in_cell=not inline):
                if field == "disease_name" and (
                    self.is_disease_meta_label(text) or self.normalize_date(text)
                ):
                    continue
                if text not in values:
                    values.append(text)

        if not values:
            return None

        return " ".join(
            values
        )

    # =========================================================
    # NOTES / 비고
    # =========================================================

    def extract_notes(
        self,
        label,
        blocks
    ):

        """
        비고/그 밖의 사항은 문서 하단의
        법률 안내문을 잘못 가져오기 쉬움.

        따라서 같은 OCR 박스 또는
        같은 행 오른쪽 값만 사용한다.
        """

        block = (
            label["block"]
        )

        alias = (
            label["alias"]
        )

        # 같은 블록
        inline = (
            self.extract_inline_value(
                block["text"],
                alias
            )
        )

        if inline:
            return inline

        # 같은 행 오른쪽
        right = (
            self.values_on_right(
                block,
                blocks
            )
        )

        if not right:
            return None

        values = []

        for candidate in right:

            text = candidate[
                "text"
            ]

            if text not in values:

                values.append(
                    text
                )

        if not values:
            return None

        return " ".join(
            values
        )

    # =========================================================
    # 이어지는 줄 / 좌표 크기 정규화
    # =========================================================

    def _line_height(self, blocks):
        """한 줄 글자 높이. 여러 줄 문단의 영향을 줄이려 짧은 블록을 우선한다."""
        heights = [
            self.height(b) for b in blocks
            if len(self.normalize(b["text"])) <= 12
        ] or [self.height(b) for b in blocks]
        return median(heights) if heights else REFERENCE_LINE_HEIGHT

    def _normalize_scale(self, blocks):
        """고해상도 좌표를 기준 글자 높이에 맞춰 축소한 사본을 만든다.

        파서의 픽셀 기준값은 글자 높이 14~20px 문서를 기준으로 정해져 있다.
        """
        line_height = self._line_height(blocks)
        if line_height <= MAX_LINE_HEIGHT:
            return blocks
        scale = REFERENCE_LINE_HEIGHT / line_height
        keys = ("x1", "y1", "x2", "y2", "center_x", "center_y")
        return [{**b, **{key: b[key] * scale for key in keys}} for b in blocks]

    def _is_prose_line(self, block, blocks):
        """'치료 후 재진'처럼 라벨 단어로 시작하지만 라벨이 아닌 문장인지 확인.

        같은 항목의 명시적 라벨이 위에 이미 있을 때만 문장으로 본다.
        """
        text = block["text"]
        field, alias = self.detect_label(text)
        if (
            self._strong_label_markers(text)
            or self.normalize(text) == self.normalize(alias)
        ):
            return False
        for other in blocks:
            if other["center_y"] >= block["center_y"]:
                continue
            other_field, other_alias = self.detect_label(other["text"])
            if (
                other_field == field
                and (
                    self.normalize(other["text"]) == self.normalize(other_alias)
                    # '치료 내용'처럼 본문에 우연히 나오기 어려운 긴 라벨
                    or len(self.normalize(other_alias)) >= 4
                )
            ) or any(m[2] == field for m in self._strong_label_markers(other["text"])):
                return True
        return False

    def _lines_above_label(self, label, blocks):
        """세로 가운데 정렬된 라벨보다 위에 있는 같은 칸의 값 블록들.

        아래쪽 줄 수만큼만 인정하고, 위 칸과의 간격이 줄 간격보다 확실히
        넓지 않으면 위 칸의 값일 수 있으므로 가져오지 않는다.
        """
        block = label["block"]
        if self.extract_inline_value(block["text"], label["alias"]):
            return []
        right = self.values_on_right(block, blocks)
        if not right:
            return []
        base = right[0]
        line_height = self._line_height(blocks)
        column = sorted(
            (
                b for b in blocks
                if abs(b["x1"] - base["x1"]) <= line_height and not self.is_label(b)
            ),
            key=lambda b: b["center_y"],
        )
        index = next(i for i, b in enumerate(column) if b is base)

        below_count = 0
        bottom = base["y2"]
        for b in column[index + 1:]:
            if b["y1"] - bottom > line_height:
                break
            below_count += 1
            bottom = b["y2"]

        above = []
        current = base
        for b in reversed(column[:index]):
            gap = current["y1"] - b["y2"]
            has_left_cell = any(
                x["x2"] <= base["x1"] and self.same_row(x, b)
                for x in blocks if x is not block
            )
            if gap > line_height or has_left_cell:
                # 위 칸과 구분되는 간격이 없으면 어느 칸의 줄인지 알 수 없다.
                if above and gap <= max(current_gap, line_height * 0.3) * 1.5:
                    return []
                break
            current_gap = gap
            above.append(b)
            current = b
        if len(above) > below_count:
            return []
        if above and self._footer_pattern().search(above[-1]["text"]):
            return []
        return above[::-1]

    def _continuation_lines(self, base, blocks, in_cell=False):
        """base 문단에 세로로 바로 이어지는 줄들의 텍스트.

        다른 라벨, 법률 문구, 병원 정보, 날짜만 있는 줄, 다른 표 행을
        만나거나 줄 간격이 벌어지면 멈춘다.
        """
        line_height = self._line_height(blocks)
        rows = []
        for block in sorted(blocks, key=lambda b: (b["center_y"], b["x1"])):
            if block is base or block["center_y"] <= base["center_y"]:
                continue
            if self.same_row(base, block) and block["x1"] >= base["x2"]:
                continue
            if rows and self.same_row(rows[-1][0], block):
                rows[-1].append(block)
            else:
                rows.append([block])

        lines = []
        bottom = base["y2"]
        for row in rows:
            row.sort(key=lambda b: b["x1"])
            first = next(
                (
                    b for b in row
                    if base["x1"] - line_height <= b["x1"] < base["x2"]
                ),
                None,
            )
            # 오른쪽 칸의 값이면 왼쪽에 다른 칸이 있는 행은 다음 표 행이다.
            if in_cell and any(b["x2"] <= base["x1"] for b in row):
                break
            if first is None:
                continue
            if first["y1"] - bottom > line_height * 1.5:
                break

            # 가까운 조각은 같은 줄, 멀리 떨어진 조각은 다른 표 칸이다.
            parts = [first]
            other_cell = False
            for b in row[row.index(first) + 1:]:
                if b["x1"] - parts[-1]["x2"] <= line_height * 2:
                    parts.append(b)
                elif b["x1"] < base["x2"]:
                    other_cell = True
            if other_cell:
                break

            text = " ".join(b["text"] for b in parts)
            if (
                self._footer_pattern().search(text)
                or self._strong_label_markers(text)
                or FOOTER_INFO_PATTERN.search(text)
                or DATE_ONLY_PATTERN.fullmatch(text)
                or any(
                    self.is_label(b) and not self._is_prose_line(b, blocks)
                    for b in parts
                )
            ):
                break
            lines.append(text)
            bottom = max(b["y2"] for b in parts)
        return lines

    # =========================================================
    # 날짜 정규화
    # =========================================================

    @staticmethod
    def normalize_date(
        text
    ):

        if not text:
            return None

        # -----------------------------------------------------
        # 2025년 10월 31일
        # -----------------------------------------------------

        match = re.search(
            r"(20\d{2})\s*년\s*"
            r"(\d{1,2})\s*월\s*"
            r"(\d{1,2})\s*일",
            text
        )

        if match:

            year, month, day = (
                match.groups()
            )

            try:
                return date(int(year), int(month), int(day)).isoformat()
            except ValueError:
                return None

        # -----------------------------------------------------
        # 2025.10.31
        # 2025-10-31
        # 2025/10/31
        # -----------------------------------------------------

        match = re.search(
            r"(20\d{2})\s*"
            r"[./\-]\s*"
            r"(\d{1,2})\s*"
            r"[./\-]\s*"
            r"(\d{1,2})",
            text
        )

        if match:

            year, month, day = (
                match.groups()
            )

            try:
                return date(int(year), int(month), int(day)).isoformat()
            except ValueError:
                return None

        # 흐린 인쇄물에서 Google Vision이 연도 뒤의 점을 놓치는 경우:
        # "2020 10.28" -> 2020-10-28. 실제 일자가 타당할 때만 복원.
        match = re.search(
            r"(?<!\d)(20\d{2})\s+(\d{1,2})\s*[./\-]\s*(\d{1,2})(?!\d)",
            text,
        )
        if match:
            year, month, day = map(int, match.groups())
            try:
                return date(year, month, day).isoformat()
            except ValueError:
                return None

        # Google Vision이 구분자 없이 읽는 YYYYMMDD (예: 20201028)
        match = re.search(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)", text)
        if match:
            year, month, day = map(int, match.groups())
            try:
                return date(year, month, day).isoformat()
            except ValueError:
                return None

        return None

    # =========================================================
    # 날짜 필드
    # =========================================================

    def _before_footer(self, candidates):
        """법률 고지 문구가 나오기 전까지의 블록."""
        result = []
        for block in candidates:
            if self._footer_pattern().search(block["text"]):
                break
            result.append(block)
        return result

    def _hospitalization_dates(self, label, blocks, labels):
        """입원·퇴원일에 명시된 날짜만 반환한다.

        '해당 없음'처럼 값이 적혀 있으면 다른 줄의 날짜(작성일 등)를
        가져오지 않는다.
        """
        block = label["block"]
        own = re.sub(
            r"^\s*입\s*(?:원\s*(?:[·ㆍ./\-]|및)?\s*)?퇴\s*원\s*일(?:\s*자)?\s*[:：]?",
            "",
            block["text"],
        )
        # 같은 문단 뒤쪽의 다른 항목과 법률 고지는 이 항목의 값이 아니다.
        ends = [m[0] for m in self._strong_label_markers(own)]
        legal = self._footer_pattern().search(own)
        if legal:
            ends.append(legal.start())
        own = own[:min(ends)] if ends else own
        right = self._before_footer(self.values_on_right(block, blocks))

        text = " ".join([own, *(b["text"] for b in right)])
        if not text.strip(" :：/|,.-"):
            # 값이 비어 있으면 라벨 바로 아래 줄까지만 확인한다.
            line_height = self._line_height(blocks)
            bottom = block["y2"]
            lines = []
            for b in self._before_footer(self.values_below(label, blocks, labels)):
                if b["y1"] - bottom > line_height:
                    break
                lines.append(b["text"])
                bottom = max(bottom, b["y2"])
            text = " ".join(lines)

        dates = []
        for token in re.findall(
            r"20\d{2}\s*(?:년\s*\d{1,2}\s*월\s*\d{1,2}\s*일|[./-]\s*\d{1,2}\s*[./-]\s*\d{1,2})",
            text,
        ):
            normalized = self.normalize_date(token)
            if normalized and normalized not in dates:
                dates.append(normalized)
        return " ~ ".join(dates[:2]) or None

    def extract_date(
        self,
        label,
        blocks,
        labels
    ):

        block = (
            label["block"]
        )

        # 입원/퇴원일은 범위일 수 있으므로 단일 날짜로 잘라내지 않는다.
        if label["field"] == "hospitalization_discharge_date":
            return self._hospitalization_dates(label, blocks, labels)

        # -----------------------------------------------------
        # 1. 같은 OCR 블록
        # -----------------------------------------------------

        inline = (
            self.extract_inline_value(
                block["text"],
                label["alias"]
            )
        )

        if inline:

            date = (
                self.normalize_date(
                    inline
                )
            )

            if date:
                return date

        # -----------------------------------------------------
        # 2. 같은 행 오른쪽
        # -----------------------------------------------------

        right = (
            self.values_on_right(
                block,
                blocks
            )
        )

        if right:

            text = " ".join(
                item["text"]
                for item
                in right
            )

            date = (
                self.normalize_date(
                    text
                )
            )

            if date:
                return date

        # -----------------------------------------------------
        # 3. 아래쪽 날짜 조각
        # -----------------------------------------------------

        below = self._before_footer(
            self.values_below(
                label,
                blocks,
                labels
            )
        )

        if below:

            text = " ".join(
                item["text"]
                for item
                in below[:5]
            )

            date = (
                self.normalize_date(
                    text
                )
            )

            if date:
                return date

        return None

    # =========================================================
    # 문서 하단 작성일 탐색
    # =========================================================

    def find_document_date(
        self,
        blocks,
        excluded_dates=None
    ):

        """
        '작성일'이라는 라벨 없이

        2026년 9월 28일

        처럼 문서 하단에 날짜만 있는
        진단서도 처리한다.
        """

        if not blocks:
            return None

        max_y = max(
            block["center_y"]
            for block in blocks
        )

        # 문서 아래쪽 40%
        threshold = (
            max_y * 0.60
        )

        bottom_blocks = [
            block
            for block in blocks
            if (
                block["center_y"]
                >= threshold
            )
        ]

        # -----------------------------------------------------
        # 비슷한 Y 좌표끼리 행 생성
        # -----------------------------------------------------

        rows = []

        for block in bottom_blocks:

            placed = False

            for row in rows:

                if abs(
                    row[0]["center_y"]
                    - block["center_y"]
                ) <= 25:

                    row.append(
                        block
                    )

                    placed = True
                    break

            if not placed:

                rows.append(
                    [block]
                )

        dates = []

        for row in rows:

            row.sort(
                key=lambda block:
                block["center_x"]
            )

            text = " ".join(
                block["text"]
                for block
                in row
            )

            date = (
                self.normalize_date(
                    text
                )
            )

            if date:

                average_y = sum(
                    block["center_y"]
                    for block
                    in row
                ) / len(row)

                dates.append(
                    (
                        average_y,
                        date
                    )
                )

        if not dates:
            return None

        
        # 이미 다른 날짜 필드에서 사용한 날짜는
        # 작성일 후보에서 제외한다.
        excluded_dates = set(excluded_dates or [])

        dates = [
            (y, date)
            for y, date in dates
            if date not in excluded_dates
        ]

        if not dates:
            return None

        # 남은 날짜 중 가장 아래쪽 날짜 선택
        dates.sort(key=lambda item: item[0])

        return dates[-1][1]

    # =========================================================
    # 등록번호
    # =========================================================

    @staticmethod
    def extract_registration_number(
        value
    ):

        if not value:
            return None

        match = re.search(
            r"\b\d[\d\- ]{8,18}\d\b",
            value
        )

        if not match:
            return None

        return re.sub(
            r"\D",
            "",
            match.group()
        )

    # =========================================================
    # 진단서 표 OCR 오인식 복원 (문서 내용 자체를 만들지 않음)
    # =========================================================

    def recover_template_labels(self, original_blocks):
        """일부 OCR 오타를 *주변 라벨과 표 위치가 확실할 때만* 복원.

        원본 OCR 데이터는 수정하지 않는다. 임의의 진단명/날짜는 만들지 않는다.
        """
        blocks = [dict(b) for b in original_blocks]

        # '진단 연월일'이 '진단 연일'로 OCR 된 사례: 날짜가 같은
        # 블록에 명시돼 있을 때만 라벨을 복원 (진단일을 창작하지 않음).
        for b in blocks:
            text = b["text"]
            if (
                re.match(r"^\s*진\s*단\s*연\s*일\b", text)
                and self.normalize_date(text) is not None
            ):
                b["text"] = re.sub(
                    r"^\s*진\s*단\s*연\s*일\b",
                    "진단 연월일", text, count=1,
                )

        all_fields = [(self.detect_label(b["text"])[0], b) for b in blocks]

        def first_y(field):
            matches = [b["center_y"] for f, b in all_fields if f == field]
            return min(matches) if matches else None

        features_y = first_y("features")
        diag_y = first_y("diagnosis_date")
        if features_y is None or diag_y is None:
            return blocks

        # 이 진단서처럼 특징 → 병명 → 발병일 → 진단일 순서가 확인될 때만
        # "별명"(병명 오인식)을 보정한다.
        disease_blocks = [b for f, b in all_fields if f == "disease_name"]
        if not disease_blocks:
            malformed_onset = any(
                self.normalize(b["text"]).startswith("별명(")
                for b in blocks
            )
            has_date_row = any(
                self.normalize(b["text"]) == "연월일"
                and features_y < b["center_y"] < diag_y
                for b in blocks
            )
            if malformed_onset and has_date_row:
                for b in blocks:
                    if (
                        self.normalize(b["text"]) == "별명"
                        and features_y + 10 < b["center_y"] < diag_y - 12
                    ):
                        b["text"] = "병명"
                        break

        # "발병(발견) 연월일"이 두 블록으로 손상되어 인식된 경우.
        has_onset = any(self.detect_label(b["text"])[0] == "onset_date" for b in blocks)
        if not has_onset:
            for b in blocks:
                if not (
                    self.normalize(b["text"]) == "연월일"
                    and features_y < b["center_y"] < diag_y
                ):
                    continue
                near_malformed = any(
                    self.normalize(x["text"]).startswith("별명(")
                    and abs(x["center_y"] - b["center_y"]) <= 22
                    for x in blocks if x is not b
                )
                near_date = any(
                    self.normalize_date(x["text"])
                    and abs(x["center_y"] - b["center_y"]) <= 18
                    and x["center_x"] > b["center_x"]
                    for x in blocks if x is not b
                )
                if near_malformed and near_date:
                    b["text"] = "발병 연월일"
                    break

        # 진단서 하단 "그 밖의 사항"을 "그림 사항"으로 잘못 읽는 경우.
        if not any(self.detect_label(b["text"])[0] == "notes" for b in blocks):
            for b in blocks:
                if (
                    self.normalize(b["text"]) in {"그림사항", "그림사"}
                    and b["center_y"] > diag_y + 30
                    # 짧은 '그림 사'는 문맥(진단일 뒤의 긴 의학 소견)을 확인.
                    and (
                        self.normalize(b["text"]) == "그림사항"
                        or any(
                            diag_y + 12 < x["center_y"] < b["center_y"]
                            and ("검사" in x["text"] or "의심" in x["text"])
                            for x in blocks
                        )
                    )
                ):
                    b["text"] = "그 밖의 사항"
                    break

        # 예후 소견은 긴 내용과 왼쪽 라벨이 한 OCR 블록에 합쳐지기도 함.
        # 예후 라벨이 없어도 병원 소견 본문은 원문 블록 그대로 보존한다.
        if not any(self.detect_label(b["text"])[0] == "prognosis" for b in blocks):
            note_ys = [
                b["center_y"] for b in blocks
                if self.detect_label(b["text"])[0] == "notes"
                and b["center_y"] > diag_y
            ]
            if note_ys:
                notes_y = min(note_ys)
                candidates = [
                    b for b in blocks
                    if diag_y + 12 < b["center_y"] < notes_y - 12
                    and len(b["text"]) >= 24
                    and ("검사" in b["text"] or "의심" in b["text"])
                ]
                if candidates:
                    main = min(candidates, key=lambda b: b["center_y"])
                    synthetic = {
                        "text": "예후 소견",
                        "confidence": 0.0,
                        "x1": 10, "x2": 65,
                        "y1": main["center_y"] - 8,
                        "y2": main["center_y"] + 8,
                        "center_x": 37,
                        "center_y": main["center_y"],
                        "bbox": [],
                    }
                    blocks.append(synthetic)

        blocks.sort(key=lambda b: (b["center_y"], b["center_x"]))
        return blocks

    # =========================================================
    # OCR 한 문단에 여러 '라벨: 값'이 합쳐진 경우 복원
    # =========================================================

    @staticmethod
    def _footer_pattern():
        # 법률 고지는 필드값이 아니다. 실제 OCR에서 한 글자씩 공백이
        # 삽입될 수 있으므로 이를 허용한다.
        return re.compile(
            r"[「『]?\s*수\s*의\s*사\s*법\s*[」』]?\s*제\s*\d+\s*조"
        )

    @staticmethod
    def _strong_label_markers(text):
        """명시적인 '필드명 :'만 인식한다 (일반 문장 속 낱말은 제외)."""
        patterns = {
            "species": [r"종\s*류", r"동\s*물\s*종"],
            "breed": [r"품\s*종", r"견\s*종", r"묘\s*종"],
            "animal_name": [r"동\s*물\s*명", r"동\s*물\s*이\s*름"],
            "registration_number": [r"동\s*물\s*[등동]\s*록\s*번\s*호", r"등\s*록\s*번\s*호"],
            "gender": [r"성\s*별"],
            "age": [r"연\s*령", r"나\s*이"],
            "coat_color": [r"모\s*색", r"털\s*색"],
            "features": [r"특\s*징"],
            "disease_name": [r"병\s*명", r"진\s*단\s*명"],
            "onset_date": [r"발\s*병\s*(?:\(\s*발\s*견\s*\))?\s*(?:연\s*월\s*일|일)"],
            "diagnosis_date": [r"진\s*단\s*(?:연\s*월\s*일|일)"],
            "symptoms": [r"주\s*요\s*증\s*상", r"증\s*상"],
            "treatment": [r"치\s*료\s*(?:내\s*용|명\s*칭)?", r"처\s*치\s*내\s*용"],
            "hospitalization_discharge_date": [
                r"입\s*원\s*[·ㆍ.\-/]?\s*퇴\s*원\s*일",
                r"입\s*퇴\s*원\s*일",
                r"입\s*원\s*및\s*퇴\s*원\s*일",
            ],
            "prognosis": [r"예\s*후\s*(?:소\s*견)?"],
            "notes": [r"비\s*고", r"그\s*밖\s*의\s*사\s*항", r"기\s*타\s*사\s*항"],
            "document_date": [r"작\s*성\s*일", r"발\s*급\s*일"],
        }
        matches = []
        for field, labels in patterns.items():
            for pattern in labels:
                expression = r"(?<![가-힣A-Za-z0-9])(?:" + pattern + r")\s*[:：]"
                for m in re.finditer(expression, text, flags=re.IGNORECASE):
                    matches.append((m.start(), m.end(), field))
        # 동일 위치에 겹치는 라벨이 있으면 더 긴 것만 남긴다.
        matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
        chosen = []
        last_end = -1
        for start, end, field in matches:
            if start >= last_end:
                chosen.append((start, end, field))
                last_end = end
        return chosen

    def _inline_sections(self, text):
        """한 OCR paragraph 내 연속된 명시적 라벨을 분리한다.

        OCR confidence를 인위적으로 높이거나 없는 내용을 생성하지 않는다.
        """
        legal = self._footer_pattern().search(text)
        content = text[:legal.start()] if legal else text
        markers = self._strong_label_markers(content)
        values = {}
        for index, (_start, end, field) in enumerate(markers):
            finish = markers[index + 1][0] if index + 1 < len(markers) else len(content)
            value = self.clean_value(content[end:finish].strip(" /|,;"))
            if not value:
                continue
            if field in DATE_FIELDS:
                if field == "hospitalization_discharge_date":
                    # '해당 없음'을 임의 날짜로 만들어 넣지 않는다.
                    dates = []
                    for match in re.finditer(
                        r"20\d{2}\s*(?:년\s*\d{1,2}\s*월\s*\d{1,2}\s*일|[./-]\s*\d{1,2}\s*[./-]\s*\d{1,2})",
                        value,
                    ):
                        d = self.normalize_date(match.group())
                        if d and d not in dates:
                            dates.append(d)
                    value = " ~ ".join(dates[:2]) if dates else None
                else:
                    value = self.normalize_date(value)
            if field == "registration_number":
                value = self.extract_registration_number(value)
            if value:
                values.setdefault(field, value)
        return values

    @staticmethod
    def _animal_label_markers(text):
        """콜론 없이도 인식하는 동물 정보 라벨 (독립된 단어일 때만)."""
        patterns = (
            ("species", r"종\s*류|동\s*물\s*종"),
            ("breed", r"품\s*종|견\s*종|묘\s*종"),
            ("animal_name", r"동\s*물\s*명"),
            ("registration_number", r"동\s*물\s*[등동]\s*록\s*번\s*호|등\s*록\s*번\s*호"),
            ("gender", r"성\s*별"),
            ("age", r"연\s*령|나\s*이"),
            ("coat_color", r"모\s*색|털\s*색"),
            ("features", r"특\s*징"),
        )
        found = []
        for field, pattern in patterns:
            for m in re.finditer(
                r"(?<![^\s/|,;])(?:" + pattern + r")(?=\s|[:：]|$)\s*[:：]?",
                text,
            ):
                # '동물명 ( 동물등록번호 )'의 괄호 안 설명은 라벨이 아니다.
                if not text[:m.start()].rstrip().endswith("("):
                    found.append((m.start(), m.end(), field))
        found.sort(key=lambda item: (item[0], -item[1]))
        markers = []
        for marker in found:
            if not markers or marker[0] >= markers[-1][1]:
                markers.append(marker)
                # 특징은 자유 서술이므로 그 뒤의 단어는 라벨로 보지 않는다.
                if marker[2] == "features":
                    break
        return markers

    def _animal_sections(self, text):
        """'종류 개 품종 말티즈 성별 수컷'처럼 콜론 없이 합쳐진 문단을 분리한다."""
        markers = self._animal_label_markers(text)
        values = {}
        for index, (_start, end, field) in enumerate(markers):
            finish = markers[index + 1][0] if index + 1 < len(markers) else len(text)
            value = self.clean_value(text[end:finish].strip(" /|,;"))
            if not value:
                # 라벨만 나열된 표 머리글은 값의 주인을 알 수 없다.
                return {}
            if field == "registration_number":
                value = self.extract_registration_number(value)
            if value:
                values.setdefault(field, value)
        return values

    def _trim_merged_value(self, field, value):
        """단일 값 뒤에 붙은 다른 항목의 라벨부터 잘라낸다."""
        markers = [m for m in self._strong_label_markers(value) if m[2] != field]
        if field != "features":
            markers += [m for m in self._animal_label_markers(value) if m[2] != field]
        if not markers:
            return value
        return self.clean_value(value[:min(m[0] for m in markers)].strip(" /|,;")) or None

    @staticmethod
    def _strip_revision_dates(text):
        """서식 개정일/시행일(예: <개정 2022. 7. 5.>)은 작성일이 아니므로 제거한다."""
        return re.sub(
            r"(?:개\s*정|시\s*행|신\s*설)\s*[:：]?\s*20\d{2}\s*[년./\-]\s*"
            r"\d{1,2}\s*[월./\-]\s*\d{1,2}\s*[일.]?",
            " ",
            text,
        )

    def _body_bottom_y(self, blocks):
        """본문 진단 항목 라벨 중 가장 아래쪽의 y 좌표 (없으면 문서 중간)."""
        body_fields = {
            "disease_name", "onset_date", "diagnosis_date",
            "symptoms", "treatment", "prognosis",
        }
        first_y = {}
        for block in sorted(blocks, key=lambda b: b["center_y"]):
            fields = {self.detect_label(block["text"])[0]}
            fields.update(m[2] for m in self._strong_label_markers(block["text"]))
            for field in fields & body_fields:
                # 같은 라벨이 다시 나오면 첫 번째 위치만 사용한다.
                first_y.setdefault(field, block["center_y"])
        if first_y:
            return max(first_y.values())
        ys = [block["center_y"] for block in blocks]
        return (min(ys) + max(ys)) / 2 if ys else 0

    def _footer_document_date(self, original_blocks):
        """Read a printed issue date *after* the veterinary legal attestation.

        Google Vision can split one date row into multiple paragraphs, e.g.:
        ["2026 년", "11", "월", "12", "일"].  A date in a distinct
        footer row may equal the diagnosis date; that is not an error.

        Never borrow a date from the diagnosis table to fabricate an issue date.
        """
        ordered = sorted(
            original_blocks, key=lambda b: (b["center_y"], b["center_x"])
        )

        body_bottom_y = self._body_bottom_y(ordered)

        for i, block in enumerate(ordered):
            # 문서 상단의 서식 근거 문구는 하단 증명 문구가 아니다.
            if block["center_y"] < body_bottom_y:
                continue
            text = block["text"]
            marker = self._footer_pattern().search(text)
            if marker is None:
                continue

            # A single Vision paragraph can contain attestation + issue date.
            inline_date = self.normalize_date(
                self._strip_revision_dates(text[marker.end():])
            )
            if inline_date:
                return inline_date

            # Restrict footer candidates to the first short area beneath the
            # attestation and above further hospital/doctor information.
            footer_y = block["center_y"]
            following = [
                b for b in ordered[i + 1:]
                if 5 <= b["center_y"] - footer_y <= 95
            ]
            if not following:
                continue

            # Group paragraphs of the same *printed line* first. This avoids
            # combining a date's year with unrelated digits on later lines.
            rows = []
            for candidate in following:
                if any(abs(row[0]["center_y"] - candidate["center_y"]) <= 18 for row in rows):
                    closest = min(rows, key=lambda row: abs(row[0]["center_y"] - candidate["center_y"]))
                    closest.append(candidate)
                else:
                    rows.append([candidate])

            for row in sorted(rows, key=lambda items: min(b["center_y"] for b in items)):
                row_text = " ".join(
                    b["text"] for b in sorted(row, key=lambda b: b["center_x"])
                )
                row_text = self._strip_revision_dates(row_text)
                # Only accept an explicit year + month + day recognized together
                # on this footer line (possibly across many OCR paragraphs).
                if not re.search(r"(?<!\d)20\d{2}(?!\d)", row_text):
                    continue
                issue_date = self.normalize_date(row_text)
                if issue_date:
                    return issue_date

        return None

    def _registration_from_original(self, original_blocks):
        """OCR이 실제 읽은 15자리 번호만 복구 (없는 번호는 추측하지 않음)."""
        for block in original_blocks:
            text = block["text"]
            if re.search(r"동\s*물\s*[등동]\s*록\s*번\s*호|등\s*록\s*번\s*호", text):
                m = re.search(r"(?<!\d)(?:\d[ -]?){14}\d(?!\d)", text)
                if m:
                    return re.sub(r"\D", "", m.group())
        return None

    # =========================================================
    # 전체 Parsing
    # =========================================================

    def parse(
        self,
        ocr_result
    ):

        original_blocks = self._normalize_scale(
            ocr_result[
                "blocks"
            ]
        )

        blocks = (
            self.merge_split_labels(
                self.recover_template_labels(original_blocks)
            )
        )

        labels = (
            self.find_labels(
                blocks
            )
        )

        result = {
            field: None
            for field
            in self.aliases.keys()
        }

        # -----------------------------------------------------
        # 필드별 값 추출
        # -----------------------------------------------------

        for label in labels:

            field = (
                label["field"]
            )

            # 이미 값을 얻은 경우
            if (
                result[field]
                is not None
            ):
                continue

            # 날짜
            if field in DATE_FIELDS:

                value = (
                    self.extract_date(
                        label,
                        blocks,
                        labels
                    )
                )

            # 비고
            elif field == "notes":

                value = (
                    self.extract_notes(
                        label,
                        blocks
                    )
                )

            # 여러 줄
            elif field in MULTILINE_FIELDS:

                value = (
                    self.extract_multiline_value(
                        label,
                        blocks,
                        labels
                    )
                )

            # 일반 단일 값
            else:

                value = (
                    self.extract_single_value(
                        label,
                        blocks,
                        labels
                    )
                )

            result[field] = (
                self.clean_value(
                    value
                )
            )

        # Google Vision이 여러 표 필드를 한 문단에 합치면 기존 파서는
        # 예: '치료 내용: ... / 비고: ... 수의사법...' 전체를 치료로 저장한다.
        # 명시적 '라벨:' 경계가 있는 문단만 교정한다.
        for block in original_blocks:
            text = block["text"]
            extracted = self._inline_sections(text)
            markers = self._strong_label_markers(text)
            footer_inside = self._footer_pattern().search(text) is not None
            multiple_labels = len(extracted) >= 2
            # 문단의 마지막 항목만 다음 줄로 이어질 수 있다.
            last_field = markers[-1][2] if markers and not footer_inside else None

            for field, value in extracted.items():
                current = result.get(field)
                full_value = value
                if field == last_field and field in MULTILINE_FIELDS:
                    right = [
                        b["text"] for b in self.values_on_right(block, original_blocks)
                        if not self._footer_pattern().search(b["text"])
                    ]
                    below = self._continuation_lines(block, original_blocks)
                    full_value = " ".join([value, *right, *below])

                if current is None:
                    result[field] = self.clean_value(full_value)
                elif (
                    # '치료 내용 : ...'이 하나의 라벨인 경우에도 기존
                    # 한 단어 alias가 '내용 :'을 값으로 잘못 포함할 수 있다.
                    (
                        field in {"treatment", "notes"}
                        or (field in MULTILINE_FIELDS and (multiple_labels or footer_inside))
                    )
                    # 이 문단에서 나온 오염된 값만 명시적 경계로 교체한다.
                    # 다른 문단에서 먼저 찾은 값은 덮어쓰지 않는다.
                    and self.normalize(value) in self.normalize(current)
                ):
                    result[field] = self.clean_value(full_value)

        # 한 문단에 합쳐진 동물 정보: 값 뒤에 붙은 다른 항목을 잘라내고,
        # 잘려 나온 항목은 비어 있을 때만 채운다.
        for block in original_blocks:
            text = block["text"]
            markers = self._animal_label_markers(text)
            if not markers:
                continue
            starts_with_label = not text[:markers[0][0]].strip()
            is_field_value = any(
                result.get(field) == self.clean_value(text) for field in ANIMAL_FIELDS
            )
            if (starts_with_label and len(markers) >= 2) or is_field_value:
                for field, value in self._animal_sections(text).items():
                    if result.get(field) is None:
                        result[field] = self._trim_merged_value(field, value)
        if result.get("animal_name"):
            # '동물명 ( 동물등록번호 ) 초코'의 괄호 안 설명 제거
            result["animal_name"] = re.sub(
                r"^\(\s*동\s*물\s*[등동]\s*록\s*번\s*호\s*\)\s*", "", result["animal_name"]
            ) or None
        for field in ANIMAL_FIELDS:
            if result.get(field):
                result[field] = self._trim_merged_value(field, result[field])

        # 등록번호가 동물명 대신 '동물등록번호: 15자리'로 붙은 문단에 있을 수 있다.
        if result.get("registration_number") is None:
            result["registration_number"] = self._registration_from_original(original_blocks)

        # -----------------------------------------------------
        # 작성일 라벨이 없는 문서
        # -----------------------------------------------------

        
        if result.get("document_date") is None:

            # 이미 추출된 날짜 필드의 값 수집
            excluded_dates = {
                result[field]
                for field in DATE_FIELDS
                if field != "document_date"
                and result.get(field) is not None
            }

            result["document_date"] = (
                self._footer_document_date(original_blocks)
                or self.find_document_date(
                    [
                        {**b, "text": self._strip_revision_dates(b["text"])}
                        for b in original_blocks
                    ],
                    excluded_dates=excluded_dates
                )
            )


        # -----------------------------------------------------
        # 동물명 안에 등록번호가 섞여 있는 경우
        # -----------------------------------------------------

        animal_name = (
            result.get(
                "animal_name"
            )
        )

        if animal_name:

            registration = (
                self.extract_registration_number(
                    animal_name
                )
            )

            if registration:

                if (
                    result.get(
                        "registration_number"
                    )
                    is None
                ):

                    result[
                        "registration_number"
                    ] = (
                        registration
                    )

        return result