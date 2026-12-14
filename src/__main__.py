import json
from pathlib import Path
import fire
import pickle
import time
import uuid
from typing import Annotated
from pydantic import (
    DirectoryPath,
    Field,
    FilePath,
    StringConstraints,
    ValidationError,
    validate_call,
)
from rank_bm25 import BM25Okapi
from tqdm import tqdm
from .llm import LLM
from .chunker import Chunker
from .chunk import Chunk
from .delimiter_config import DelimiterConfig
from .tokenizer import Tokenizer
from .retriever import Retriever
from .models import (
    MinimalSearchResults,
    UnansweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    MinimalAnswer
)

PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]
NonEmptyStr = Annotated[
    str,
    StringConstraints(min_length=1, strip_whitespace=True)
]


@validate_call
def get_all_files(
    directory: DirectoryPath,
    delimiter_config: DelimiterConfig
) -> list[Path]:
    '''Recursively find all files in a directory.'''

    return [
        path
        for path in directory.rglob('*')
        if path.is_file() and delimiter_config.supports(path)
    ]


@validate_call
def load_index(
    index_path: FilePath = 'data/processed/index.pkl',
) -> Retriever:
    '''Load a saved BM25 index and create a retriever.'''

    index_file = Path(index_path)

    with index_file.open('rb') as file:
        index = pickle.load(file)

    bm25 = index['bm25']
    chunks = index['chunks']
    return Retriever(bm25, chunks)


@validate_call
def chunks_to_sources(chunks: list[Chunk]) -> list[MinimalSource]:
    '''Convert internal chunks into public MinimalSource locations.'''

    return [
        MinimalSource(
            file_path=str(chunk.file_path),
            first_character_index=chunk.start,
            last_character_index=chunk.end,
        )
        for chunk in chunks
    ]


@validate_call
def index(
    max_chunk_size: PositiveInt = 2000,
    dataset_path: DirectoryPath = 'data/raw',
    save_directory: NonEmptyStr = 'data/processed',
):
    '''Build and save the BM25 index.'''

    source_directory = Path(dataset_path)
    output_directory = Path(save_directory)

    delimiter_config = DelimiterConfig.from_file('src/delimiters.json')

    files = get_all_files(source_directory, delimiter_config)
    print(f'Found {len(files)} matching files')

    # === CHUNKING ===

    overlap_size = min(200, max_chunk_size // 10)
    chunker = Chunker(
        delimiter_config=delimiter_config,
        chunk_size=max_chunk_size,
        overlap_size=overlap_size,
    )

    start = time.perf_counter()
    print('\nCHUNKING...')

    chunks: list[Chunk] = []
    for file in tqdm(files, desc='Chunking files'):
        chunks.extend(chunker.ChunkFile(file))

    end = time.perf_counter()
    lengths = [len(chunk.content) for chunk in chunks]
    print(f'Chunking finished with {len(chunks)} Chunks. ({end - start:.4f} sec.)')
    print(f'Average chunk length: {sum(lengths) / len(lengths):.2f}')
    print(f'Min chunk length: {min(lengths)}')
    print(f'Max chunk length: {max(lengths)}')

    # === TOKENIZATION ===

    start = time.perf_counter()    
    print('\nTOKENIZATION...')

    tokenizer = Tokenizer()
    chunksTokens = [
        tokenizer.tokenize(chunk.content)
        for chunk in tqdm(chunks, desc='Tokenizing chunks')
    ]

    end = time.perf_counter()
    print(f'Chunks Tokenized ({end - start:.4f} sec.)')

    # === BM50 ===

    start = time.perf_counter()    
    print('\nBM25 STATISTICS...')

    statistics = BM25Okapi(chunksTokens)

    end = time.perf_counter()
    print(f'BM25 statistics calculated. ({end - start:.4f} sec.)')

    # === SAVING ===
    
    start = time.perf_counter()    
    print('\nSAVING INDEX FILE...')

    output_directory.mkdir(parents=True, exist_ok=True)

    with open(output_directory / 'index.pkl', 'wb') as f:
        pickle.dump({
            'bm25': statistics,
            'chunks': chunks,
        }, f)

    end = time.perf_counter()
    index_path = output_directory / 'index.pkl'
    print(f'Index file saved to: {index_path} ({end - start:.4f} sec.)')


@validate_call
def search(
    query: NonEmptyStr,
    k: NonNegativeInt = 5,
    index_path: FilePath = 'data/processed/index.pkl',
):
    '''Search for the most relevant chunks and print their source locations.'''

    retriever = load_index(index_path)

    relevant = retriever.get_relevant_chunks(query, k)

    result = MinimalSearchResults(
        question_id=str(uuid.uuid4()),
        question=query,
        retrieved_sources=chunks_to_sources(relevant),
    )
    print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))

    print('\nRetrieved chunk content:')
    for num, chunk in enumerate(relevant, start=1):
        print('\n' + '=' * 80)
        print(
            f'Source {num}: {chunk.file_path} '
            f'[{chunk.start}:{chunk.end}]'
        )
        print('=' * 80)
        print(chunk.content)


@validate_call
def search_dataset(
    dataset_path: FilePath,
    k: NonNegativeInt = 10,
    save_directory: NonEmptyStr = 'data/output/search_results',
    index_path: FilePath = 'data/processed/index.pkl',
):
    '''Search every question in a RAG dataset and save the sources.'''

    dataset_file = Path(dataset_path)
    output_directory = Path(save_directory)

    with dataset_file.open('r', encoding='utf-8') as file:
        dataset = RagDataset.model_validate(json.load(file))

    retriever = load_index(index_path)

    search_results: list[MinimalSearchResults] = []

    for rag_question in tqdm(dataset.rag_questions, desc='Searching dataset'):
        relevant = retriever.get_relevant_chunks(rag_question.question, k)

        search_results.append(MinimalSearchResults(
            question_id=rag_question.question_id,
            question=rag_question.question,
            retrieved_sources=chunks_to_sources(relevant),
        ))

    result = StudentSearchResults(search_results=search_results, k=k)

    output_directory.mkdir(parents=True, exist_ok=True)
    output_file = output_directory / dataset_file.name

    with output_file.open('w', encoding='utf-8') as file:
        json.dump(result.model_dump(), file, ensure_ascii=False, indent=2)

    print(f'Saved student_search_results to {output_file}')


@validate_call
def answer(query: NonEmptyStr, k: PositiveInt = 10):
    '''Generate an answer using retrieved context.'''

    llm = LLM('qwen3:0.6b')
    question = UnansweredQuestion(question=query)
    retriever = load_index()
    relevant = retriever.get_relevant_chunks(query, k)
    result = llm.answer(question, relevant)
    print(result.answer)
    

@validate_call
def answer_dataset(
    student_search_results_path: FilePath,
    save_directory: NonEmptyStr = 'data/output/search_results_and_answer',
):
    '''Generate answers for a whole search-results dataset.'''

    student_file = Path(student_search_results_path)
    output_directory = Path(save_directory)

    with student_file.open('r', encoding='utf-8') as file:
        search_results = StudentSearchResults.model_validate(json.load(file))

    llm = LLM('qwen3:0.6b')

    file_cache: dict[Path, str] = {}
    answer_results: list[MinimalAnswer] = []

    for search_result in tqdm(
        search_results.search_results,
        desc='Generating answers',
    ):
        relevant_chunks: list[Chunk] = []

        for source in search_result.retrieved_sources:
            source_file = Path(source.file_path)

            if not source_file.is_file():
                raise FileNotFoundError(f'Source file does not exist: {source_file}')

            if source_file not in file_cache:
                file_cache[source_file] = source_file.read_text(
                    encoding='utf-8',
                    errors='replace',
                )

            content = file_cache[source_file][
                source.first_character_index:
                source.last_character_index
            ]
            if content:
                relevant_chunks.append(Chunk.create(
                    offset=source.first_character_index,
                    content=content,
                    file_path=source_file,
                ))

        question = UnansweredQuestion(
            question_id=search_result.question_id,
            question=search_result.question,
        )
        answered = llm.answer(question, relevant_chunks)

        answer_results.append(MinimalAnswer(
            question_id=search_result.question_id,
            question=search_result.question,
            retrieved_sources=search_result.retrieved_sources,
            answer=answered.answer,
        ))

    result = StudentSearchResultsAndAnswer(
        search_results=answer_results,
        k=search_results.k,
    )

    output_directory.mkdir(parents=True, exist_ok=True)
    output_file = output_directory / student_file.name

    with output_file.open('w', encoding='utf-8') as file:
        json.dump(result.model_dump(), file, ensure_ascii=False, indent=2)

    print(f'Saved student_search_results_and_answer to {output_file}')


@validate_call
def evaluate(
    student_search_results_path: FilePath,
    dataset_path: FilePath,
):
    '''Evaluate retrieval Recall using local ground-truth data.'''

    student_file = Path(student_search_results_path)
    ground_truth_file = Path(dataset_path)

    with student_file.open('r', encoding='utf-8') as file:
        student = StudentSearchResults.model_validate(json.load(file))
    with ground_truth_file.open('r', encoding='utf-8') as file:
        ground_truth = RagDataset.model_validate(json.load(file))

    ground_truth_by_id = {
        question.question_id: question
        for question in ground_truth.rag_questions
        if hasattr(question, 'sources')
    }

    k_values = {1, 3, 5, 10}
    if student.k > 0:
        k_values.add(student.k)

    recalls: dict[int, float] = {}

    for k in sorted(k_values):
        found_sources = 0
        total_sources = 0

        for result in student.search_results:
            ground_truth_question = ground_truth_by_id.get(result.question_id)
            if ground_truth_question is None:
                continue

            expected_sources = ground_truth_question.sources
            retrieved_sources = result.retrieved_sources[:k]
            total_sources += len(expected_sources)

            for expected in expected_sources:
                for retrieved in retrieved_sources:
                    if expected.file_path != retrieved.file_path:
                        continue

                    overlap_start = max(
                        expected.first_character_index,
                        retrieved.first_character_index,
                    )
                    overlap_end = min(
                        expected.last_character_index,
                        retrieved.last_character_index,
                    )
                    overlap = max(0, overlap_end - overlap_start)

                    expected_length = (
                        expected.last_character_index
                        - expected.first_character_index
                    )
                    retrieved_length = (
                        retrieved.last_character_index
                        - retrieved.first_character_index
                    )
                    union_length = expected_length + retrieved_length - overlap
                    iou = overlap / union_length if union_length > 0 else 0.0

                    if iou >= 0.05:
                        found_sources += 1
                        break

        recalls[k] = found_sources / total_sources if total_sources else 0.0

    print('Recall results:')
    for k in sorted(recalls):
        recall = recalls[k]
        print(f'Recall@{k}: {recall:.3f} ({recall * 100:.1f}%)')

    return recalls


if __name__ == '__main__':
    try:
        fire.Fire({
            'index': index,
            'search': search,
            'search_dataset': search_dataset,
            'answer': answer,
            'answer_dataset': answer_dataset,
            'evaluate': evaluate,
        })

    except ValidationError as error:
        print('Invalid CLI arguments:')
        for issue in error.errors(include_url=False):
            location = '.'.join(str(part) for part in issue['loc'])
            print(f'- {location}: {issue['msg']}')

    except json.JSONDecodeError as error:
        print(f'Malformed JSON: {error}')

    except FileNotFoundError as error:
        print(error)

    except OSError as error:
        print(f'File system error: {error}')
    
    except (pickle.UnpicklingError, RuntimeError, ValueError) as error:
        print(error)

    except Exception as error:
        print(f'Unexpected error: {error}')
