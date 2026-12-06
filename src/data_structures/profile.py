from collections.abc import Sequence

from data_structures.phonemes import tokenize

type ProfileColumn = dict[str, str]


class Profile:
    def __init__(self, rows: dict[str, list[str]], row_languages: dict[str, str] | None = None):
        if len({len(row) for row in rows.values()}) > 1:
            raise ValueError("all profile rows must have the same token count")
        self.rows = {row_id: list(tokens) for row_id, tokens in rows.items()}
        self.row_languages = dict(row_languages) if row_languages is not None else {row_id: row_id for row_id in rows}
        if self.row_languages.keys() != self.rows.keys():
            raise ValueError("each profile row must have a language")

    @classmethod
    def from_single_word(cls, word: str | Sequence[str], lang_name: str) -> "Profile":
        return cls({lang_name: list(tokenize(word))})

    @classmethod
    def empty(cls, lang_names: list[str], row_languages: dict[str, str] | None = None) -> "Profile":
        return cls({lid: [] for lid in lang_names}, row_languages)

    @property
    def height(self) -> int:
        return len(self.rows)

    @property
    def width(self) -> int:
        # get token count from the first row
        return len(next(iter(self.rows.values()))) if self.rows else 0

    def get_column(self, col_idx: int) -> ProfileColumn:
        return {lang: chars[col_idx] for lang, chars in self.rows.items()}

    def get_columns(self) -> list[ProfileColumn]:
        return [self.get_column(col_idx) for col_idx in range(self.width)]

    def swap_columns(self, first: int, second: int, length: int = 1) -> None:
        # Swap two equal-length blocks of columns starting at 'first' and 'second'
        if length <= 0:
            return
        if first < 0 or second < 0 or max(first, second) + length > self.width:
            raise ValueError("column range out of bounds")

        for chars in self.rows.values():
            for offset in range(length):
                a, b = first + offset, second + offset
                chars[a], chars[b] = chars[b], chars[a]

    def append_column(self, chars: list[str]):
        if len(chars) != self.height:
            raise ValueError("token count must match profile height")

        for char_list, char in zip(self.rows.values(), chars):
            char_list.append(char)

    def insert_front(self, chars: list[str]):
        if len(chars) != self.height:
            raise ValueError("token count must match profile height")

        for char_list, char in zip(self.rows.values(), chars):
            char_list.insert(0, char)

    def insert_front_lang_sensitive(self, mapped_chars: dict[str, str]):
        if any(lang not in mapped_chars for lang in self.rows):
            raise ValueError("not all langs in input map")

        for lang, char_list in self.rows.items():
            char_list.insert(0, mapped_chars[lang])

    def update_row(self, lang_name: str, new_chars: list[str]):
        if lang_name not in self.rows:
            raise ValueError(f"language {lang_name} not found")

        if self.width > 0 and len(new_chars) != self.width:
            raise ValueError("token count must match profile width")

        self.rows[lang_name] = new_chars

    def get_languages(self) -> list[str]:
        return list(self.row_languages.values())

    def ensure_first_column_is_gap(self):
        if self.width == 0:
            return

        first_column = self.get_column(0)

        all_gaps = all(char == "-" for char in first_column.values())

        if not all_gaps:
            self.insert_front(["-"] * self.height)

    def __str__(self) -> str:
        if not self.rows or self.width == 0:
            return "empty profile"

        col_widths = []
        for j in range(self.width):
            col = self.get_column(j)
            max_col_w = max(len(char) for char in col.values())
            col_widths.append(max_col_w)

        max_lang_pad = max(len(lang) for lang in self.rows)

        lines = []
        for lang, chars in self.rows.items():
            padded_chars = [
                f"{char:<{col_widths[j]}}" for j, char in enumerate(chars)
            ]
            lines.append(f"{lang:<{max_lang_pad}} : {' '.join(padded_chars)}")

        return "\n".join(lines)