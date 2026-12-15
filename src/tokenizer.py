import re
from nltk.stem import PorterStemmer


_ACRONYM_BOUNDARY = re.compile(r'([A-Z]+)([A-Z][a-z])')
_LOWER_UPPER_BOUNDARY = re.compile(r'([a-z0-9])([A-Z])')
_IDENTIFIER_SEPARATORS = re.compile(r'[_./\\:-]+')
_WORD_PATTERN = re.compile(r'\b\w+\b')


class Tokenizer:
    def __init__(self) -> None:
        self._stemmer = PorterStemmer()

    def tokenize(self, text: str) -> list[str]:
        text = _ACRONYM_BOUNDARY.sub(r'\1 \2', text)
        text = _LOWER_UPPER_BOUNDARY.sub(r'\1 \2', text)
        text = _IDENTIFIER_SEPARATORS.sub(' ', text).lower()

        raw_tokens = _WORD_PATTERN.findall(text)
        return [self._stemmer.stem(token) for token in raw_tokens]
