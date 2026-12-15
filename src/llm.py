import ollama

from .chunk import Chunk
from .config import config
from .models import AnsweredQuestion, MinimalSource, UnansweredQuestion


class LLM:
    '''Generate grounded answers using a local Ollama model.'''

    def __init__(self) -> None:
        self._system_msg = {
            'role': 'system',
            'content': config.system_message,
        }

        try:
            available_models = {
                model.model for model in ollama.list().models
            }
        except Exception as error:
            raise RuntimeError(
                'Could not connect to Ollama. '
                'Start Ollama and run: ollama pull qwen3:0.6b'
            ) from error

        if config.model_name not in available_models:
            raise RuntimeError(
                f'Ollama model \'{config.model_name}\' is not installed. '
                f'Run: ollama pull {config.model_name}'
            )

    def answer(
        self,
        question: UnansweredQuestion,
        chunks: list[Chunk],
    ) -> AnsweredQuestion:
        '''Generate an answer from the retrieved chunks.'''
        context = '\n\n'.join(
            f'Source: {chunk.file_path}\n'
            f'Characters: {chunk.start}-{chunk.end}\n'
            f'Content:\n{chunk.content}'
            for chunk in chunks
        )

        user_msg = {
            'role': 'user',
            'content': f'Question: {question.question}\n\nSources:\n{context}',
        }

        messages = [self._system_msg, user_msg]

        response = ollama.chat(
            model=config.model_name,
            messages=messages,
            think=False,
            options={
                'temperature': config.temperature,
                'num_ctx': config.num_ctx,
                'top_p': config.top_p,
                'num_predict': config.num_predict,
            },
        )

        answer = (response.message.content or '').strip()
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
