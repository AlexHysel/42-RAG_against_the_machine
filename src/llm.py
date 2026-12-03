import ollama

from .chunk import Chunk
from .models import AnsweredQuestion, MinimalSource, UnansweredQuestion


class LLM:
    """Generate grounded answers using a local Ollama model."""

    def __init__(
        self,
        model_path: str = "qwen3:0.6b",
    ):
        self._model_path = model_path

    def answer(
        self,
        question: UnansweredQuestion,
        chunks: list[Chunk],
    ) -> AnsweredQuestion:
        """Generate an answer from the retrieved chunks."""
        context = "\n\n".join(
            f"Source: {chunk.file_path}\n"
            f"Characters: {chunk.start}-{chunk.end}\n"
            f"Content:\n{chunk.content}"
            for chunk in chunks
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "State only facts explicitly present in Sources. "
                    "Do not use general knowledge, prior knowledge, or model knowledge. "
                    "If Sources do not explicitly answer the question, output exactly: "
                    "The provided sources do not contain enough information." 
                    "Include source file and character range for every factual claim."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question.question}\n\nSources:\n{context}",
            },
        ]

        response = ollama.chat(
            model=self._model_path,
            messages=messages,
            think=False,
            options={
                "temperature": 0.4,
                "top_p": 0.9,
            },
        )

        answer = response.message.content.strip()
        sources = [
            MinimalSource(
                file_path=str(chunk.file_path),
                first_character_index=chunk.start,
                last_character_index=chunk.end,
            )
            for chunk in chunks
        ]

        return AnsweredQuestion(
            question_id=question.question_id,
            question=question.question,
            sources=sources,
            answer=answer,
        )