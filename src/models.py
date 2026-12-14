import uuid

from pydantic import BaseModel, Field, ConfigDict


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True
    )


class MinimalSource(StrictModel):
    """A source location in the indexed codebase."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(StrictModel):
    """A question before it is answered or processed."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question together with its sources and answer."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(StrictModel):
    """A collection of answered or unanswered RAG questions."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(StrictModel):
    """The retrieved sources for one question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """A search result enriched with a generated answer."""

    answer: str


class StudentSearchResults(StrictModel):
    """Search results for a complete RAG dataset."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(StrictModel):
    """Search results and answers for a complete RAG dataset."""

    search_results: list[MinimalAnswer]
    k: int
