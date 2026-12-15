import re
import json
from pydantic import PrivateAttr
from pathlib import Path

from .validation import StrictModel


class DelimiterConfig(StrictModel):
    _delimiters: dict[re.Pattern[str], tuple[re.Pattern, ...]] = PrivateAttr()

    def __init__(self, delimiters: dict[str, tuple[str]]):
        super().__init__()
        self._delimiters = {
            re.compile(k): tuple(v) for k, v in delimiters.items()
        }

    @classmethod
    def from_file(cls, file_path: Path) -> 'DelimiterConfig':
        '''Create DelimiterConfig from config json file.'''
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        return cls(data)

    def get_delimiters_for(self, file_path: Path
                           ) -> tuple[re.Pattern, ...] | None:
        '''Returns a set of delimiters for file_name.'''

        for rgx, dels in self._delimiters.items():
            if rgx.match(file_path.name):
                return dels
        return None

    def supports(self, file_path: Path) -> bool:
        '''Returns true if supports such files. Otherwise false.'''

        return any(d.match(file_path.name) for d in self._delimiters)


delimiter_config = DelimiterConfig.from_file(Path(__file__)
                                             .with_name('delimiters.json'))
