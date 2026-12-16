from pydantic import (
    BaseModel,
    Field,
    model_validator,
    validate_call,
)
import re
from pathlib import Path

from .delimiter_config import delimiter_config
from .config import config
from .chunk import Chunk
from .validation import NonNegativeInt


class Chunker(BaseModel):
    chunk_size: int = Field(default=config.default_chunk_size, ge=1)
    overlap_size: int = Field(default=config.default_overlap_size, ge=0)

    @model_validator(mode='after')
    def validate_overlap(self) -> 'Chunker':
        '''Ensure overlap is not larger than chunk size.'''
        if self.overlap_size > self.chunk_size:
            raise ValueError('overlap_size must be <= chunk_size')
        return self

    @validate_call
    def ChunkFile(self, file_path: Path) -> list[Chunk]:
        '''Chunk content of the file.'''

        delimiters = delimiter_config.get_delimiters_for(file_path)
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        chunks = self.Chunk(content, delimiters, str(file_path))
        for chunk in chunks:
            chunk.file_path = file_path
        return chunks

    @validate_call
    def Chunk(
              self,
              text: str,
              delimiters: tuple[re.Pattern[str], ...],
              header: str = '',
              offset: NonNegativeInt = 0,
              ) -> list[Chunk]:
        '''Chunk text.'''

        if not text:
            return []

        if (header[-1] != '\n'):
            header += '\n'

        if len(text) <= self.chunk_size - len(header):
            return [Chunk.create(offset, header + text)]

        parts = []
        if len(delimiters) > 0:
            parts = self._splitWithOverlap(text, delimiters[0])
        else:
            parts = self._splitBySize(text, header)

        chunks = []
        for part, p_offset in parts:
            chunks.extend(self.Chunk(
                part, delimiters[1:], header, offset + p_offset))
        return chunks

    @validate_call
    def _splitBySize(self, text: str, header: str) -> list[tuple[str, int]]:
        '''
        Splits text based on size.
        Used when splitting by delimiters was not enough.
        '''
        parts = []
        start = 0

        while start < len(text):
            end = min(start + self.chunk_size - len(header), len(text))

            if end < len(text):
                split_at = text.rfind(' ', start, end)

                if split_at > start:
                    end = split_at + 1

            parts.append((text[start:end], start))

            if end >= len(text):
                break

            start = max(start + 1, end - self.overlap_size)

        return parts

    @validate_call
    def _splitWithOverlap(
        self,
        text: str,
        delimiter: re.Pattern[str],
    ) -> list[tuple[str, int]]:
        '''
        Returns a list of tuples with text and offset.
        Parts overlap with the previous ones.
        '''

        indices = [m.start() for m in re.finditer(delimiter, text)]
        indices = [0] + indices + [len(text)]

        parts: list[tuple[str, int]] = []
        for i in range(len(indices) - 1):
            start = indices[i]
            end = indices[i + 1]
            chars_free = max(self.chunk_size - end + start, 0)
            overlap_start = max(0, start - min(self.overlap_size, chars_free))
            p = text[start:end]
            if p:
                if not parts or len(parts[-1][0]) + len(p) > self.chunk_size:
                    overlap = text[overlap_start:start]
                    parts.append((overlap + p, overlap_start))
                else:
                    parts[-1] = (parts[-1][0] + p, parts[-1][1])

        return parts
