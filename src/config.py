import json
from pathlib import Path
from functools import lru_cache
from pydantic import Field

from .validation import StrictModel


class Config(StrictModel):
    """Application configuration loaded from config.json."""

    model_name: str = Field(min_length=1)
    model_system_message: list[str] = Field(min_length=1)

    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.8, gt=0.0, le=1.0)
    num_ctx: int = Field(default=8192, gt=0)
    num_predict: int = Field(default=256, gt=0)

    default_chunk_size: int = Field(default=2000, gt=0)
    default_overlap_size: int = Field(default=200, ge=0)

    @classmethod
    def from_file(cls, file_path: Path) -> "Config":
        """Load configuration from a JSON file."""

        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return cls.model_validate(data)

    @property
    @lru_cache
    def model_system_message(self):
        """Build the Ollama system message."""

        return "\n".join(self.model_system_message)


config = Config.from_file(Path(__file__).with_name("config.json"))
