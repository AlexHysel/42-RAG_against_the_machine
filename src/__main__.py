import json
from pathlib import Path
import fire
import pickle
import time
import uuid
import ollama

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
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    MinimalAnswer
)


def get_all_files(directory: Path, delimiter_config: DelimiterConfig) -> list[Path]:
    """Recursively find all files in a directory."""
    return [
        path
        for path in directory.rglob("*")
        if path.is_file() and delimiter_config.supports(path)
    ]


def load_index(
    index_path: str = "data/processed/index.pkl",
) -> tuple[Retriever, list[Chunk]]:
    """Load a saved BM25 index and create a retriever."""
    index_file = Path(index_path)
    if not index_file.is_file():
        raise FileNotFoundError(
            f"Index file does not exist: {index_file}. Run 'index' first."
        )

    try:
        with index_file.open("rb") as file:
            index = pickle.load(file)
    except pickle.UnpicklingError as error:
        raise ValueError(f"Could not load index: {error}") from error

    bm25 = index["bm25"]
    chunks = index["chunks"]
    return Retriever(bm25, chunks), chunks


def search_chunks(
    retriever: Retriever,
    question: str,
    k: int,
) -> list[Chunk]:
    """Return relevant chunks for a query; empty inputs produce no sources."""
    if k <= 0 or not question.strip():
        return []
    return retriever.get_relevant_chunks(question, k)


def chunks_to_sources(chunks: list[Chunk]) -> list[MinimalSource]:
    """Convert internal chunks into public MinimalSource locations."""
    return [
        MinimalSource(
            file_path=str(chunk.file_path),
            first_character_index=chunk.start,
            last_character_index=chunk.end,
        )
        for chunk in chunks
    ]


def index(
    max_chunk_size: int = 2000,
    dataset_path: str = "data/raw",
    save_directory: str = "data/processed",
):
    """Build and save the BM25 index."""
    source_directory = Path(dataset_path)
    output_directory = Path(save_directory)

    if not source_directory.is_dir():
        raise ValueError(f"Dataset directory does not exist: {source_directory}")

    delimiter_config = DelimiterConfig.from_file("src/delimiters.json")

    files = get_all_files(source_directory, delimiter_config)
    print(f"Found {len(files)} matching files")

    # === CHUNKING ===

    if max_chunk_size < 1:
        raise ValueError("max_chunk_size must be greater than 0")

    overlap_size = min(200, max_chunk_size // 10)
    chunker = Chunker(
        delimiter_config=delimiter_config,
        chunk_size=max_chunk_size,
        overlap_size=overlap_size,
    )

    start = time.perf_counter()
    print("\nCHUNKING...")

    chunks: list[Chunk] = []
    for file in tqdm(files, desc="Chunking files"):
        chunks.extend(chunker.ChunkFile(file))

    end = time.perf_counter()
    lengths = [len(chunk.content) for chunk in chunks]
    print(f"Chunking finished with {len(chunks)} Chunks. ({end - start:.4f} sec.)")
    print(f"Average chunk length: {sum(lengths) / len(lengths):.2f}")
    print(f"Min chunk length: {min(lengths)}")
    print(f"Max chunk length: {max(lengths)}")

    # === TOKENIZATION ===

    start = time.perf_counter()    
    print("\nTOKENIZATION...")

    tokenizer = Tokenizer()
    chunksTokens = [
        tokenizer.tokenize(chunk.content)
        for chunk in tqdm(chunks, desc="Tokenizing chunks")
    ]

    end = time.perf_counter()
    print(f"Chunks Tokenized ({end - start:.4f} sec.)")

    # === BM50 ===

    start = time.perf_counter()    
    print("\nBM25 STATISTICS...")

    statistics = BM25Okapi(chunksTokens)

    end = time.perf_counter()
    print(f"BM25 statistics calculated. ({end - start:.4f} sec.)")

    # === SAVING ===
    
    start = time.perf_counter()    
    print("\nSAVING INDEX FILE...")

    output_directory.mkdir(parents=True, exist_ok=True)

    with open(output_directory / "index.pkl", "wb") as f:
        pickle.dump({
            "bm25": statistics,
            "chunks": chunks,
        }, f)

    end = time.perf_counter()
    index_path = output_directory / "index.pkl"
    print(f"Index file saved to: {index_path} ({end - start:.4f} sec.)")


def search(query: str, k: int = 5, index_path: str = "data/processed/index.pkl"):
    """Search for the most relevant chunks and print their source locations."""
    if not query.strip():
        print("Query must not be empty")
        return

    if k < 0:
        print("k must be greater than or equal to 0")
        return

    index_file = Path(index_path)
    if not index_file.is_file():
        print(f"Index file does not exist: {index_file}. Run 'index' first.")
        return

    try:
        retriever, _ = load_index(index_path)
    except (FileNotFoundError, OSError, ValueError) as error:
        print(error)
        return

    relevant_chunks = search_chunks(retriever, query, k)
    retrieved_sources = chunks_to_sources(relevant_chunks)

    result = MinimalSearchResults(
        question_id=str(uuid.uuid4()),
        question=query,
        retrieved_sources=retrieved_sources,
    )
    print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))

    print("\nRetrieved chunk content:")
    for number, chunk in enumerate(relevant_chunks, start=1):
        print("\n" + "=" * 80)
        print(
            f"Source {number}: {chunk.file_path} "
            f"[{chunk.start}:{chunk.end}]"
        )
        print("=" * 80)
        print(chunk.content)


def search_dataset(
    dataset_path: str,
    k: int = 10,
    save_directory: str = "data/output/search_results",
    index_path: str = "data/processed/index.pkl",
):
    """Search every question in a RAG dataset and save the sources."""
    dataset_file = Path(dataset_path)
    output_directory = Path(save_directory)

    if k < 0:
        print("k must be greater than or equal to 0")
        return

    if not dataset_file.is_file():
        print(f"Dataset file does not exist: {dataset_file}")
        return

    try:
        with dataset_file.open("r", encoding="utf-8") as file:
            dataset = RagDataset.model_validate(json.load(file))
    except json.JSONDecodeError:
        print(f"Malformed JSON dataset: {dataset_file}")
        return
    except (OSError, ValueError) as error:
        print(f"Could not read dataset: {error}")
        return

    try:
        retriever, _ = load_index(index_path)
    except (FileNotFoundError, OSError, ValueError) as error:
        print(error)
        return

    search_results: list[MinimalSearchResults] = []

    for rag_question in tqdm(dataset.rag_questions, desc="Searching dataset"):
        relevant_chunks = search_chunks(retriever, rag_question.question, k)
        retrieved_sources = chunks_to_sources(relevant_chunks)

        search_results.append(MinimalSearchResults(
            question_id=rag_question.question_id,
            question=rag_question.question,
            retrieved_sources=retrieved_sources,
        ))

    result = StudentSearchResults(search_results=search_results, k=k)

    output_directory.mkdir(parents=True, exist_ok=True)
    output_file = output_directory / dataset_file.name

    try:
        with output_file.open("w", encoding="utf-8") as file:
            json.dump(result.model_dump(), file, ensure_ascii=False, indent=2)
    except OSError as error:
        print(f"Could not save search results: {error}")
        return

    print(f"Saved student_search_results to {output_file}")


def answer(query: str, k: int = 10):
    """Generate an answer using retrieved context."""
    llm = LLM("qwen3:0.6b")

    try:
        available_models = {
            model.model for model in ollama.list().models
        }
    except Exception as error:
        print(f"Could not connect to Ollama: {error}")
        print("Start Ollama and run: ollama pull qwen3:0.6b")
        return

    if "qwen3:0.6b" not in available_models:
        print("Ollama model 'qwen3:0.6b' is not installed.")
        print("Run: ollama pull qwen3:0.6b")
        return

    question = UnansweredQuestion(question=query)
    retriever, _ = load_index()
    relevant = retriever.get_relevant_chunks(query, k)
    result = llm.answer(question, relevant)
    print(result.answer)


def answer_dataset(
    student_search_results_path: str,
    save_directory: str = "data/output/search_results_and_answer",
):
    """Generate answers for a whole search-results dataset."""
    student_file = Path(student_search_results_path)
    output_directory = Path(save_directory)

    if not student_file.is_file():
        print(f"Student search-results file does not exist: {student_file}")
        return

    try:
        with student_file.open("r", encoding="utf-8") as file:
            search_results = StudentSearchResults.model_validate(json.load(file))
    except (json.JSONDecodeError, OSError, ValueError) as error:
        print(f"Could not read student search results: {error}")
        return

    llm = LLM("qwen3:0.6b")

    try:
        available_models = {
            model.model for model in ollama.list().models
        }
    except Exception as error:
        print(f"Could not connect to Ollama: {error}")
        print("Start Ollama and run: ollama pull qwen3:0.6b")
        return

    if "qwen3:0.6b" not in available_models:
        print("Ollama model 'qwen3:0.6b' is not installed.")
        print("Run: ollama pull qwen3:0.6b")
        return

    file_cache: dict[Path, str] = {}
    answer_results: list[MinimalAnswer] = []

    for search_result in tqdm(
        search_results.search_results,
        desc="Generating answers",
    ):
        relevant_chunks: list[Chunk] = []

        for source in search_result.retrieved_sources:
            source_file = Path(source.file_path)

            if not source_file.is_file():
                print(f"Source file does not exist: {source_file}")
                continue

            try:
                if source_file not in file_cache:
                    file_cache[source_file] = source_file.read_text(
                        encoding="utf-8",
                        errors="replace",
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
            except (OSError, ValueError) as error:
                print(f"Could not read source {source_file}: {error}")

        question = UnansweredQuestion(
            question_id=search_result.question_id,
            question=search_result.question,
        )
        try:
            answered = llm.answer(question, relevant_chunks)
        except Exception as error:
            print(f"Could not generate answer for {search_result.question_id}: {error}")
            return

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

    try:
        with output_file.open("w", encoding="utf-8") as file:
            json.dump(result.model_dump(), file, ensure_ascii=False, indent=2)
    except OSError as error:
        print(f"Could not save answers: {error}")
        return

    print(f"Saved student_search_results_and_answer to {output_file}")


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
):
    """Evaluate retrieval Recall using local ground-truth data."""
    student_file = Path(student_search_results_path)
    ground_truth_file = Path(dataset_path)

    if not student_file.is_file():
        print(f"Student search-results file does not exist: {student_file}")
        return

    if not ground_truth_file.is_file():
        print(f"Ground-truth dataset does not exist: {ground_truth_file}")
        return

    try:
        with student_file.open("r", encoding="utf-8") as file:
            student = StudentSearchResults.model_validate(json.load(file))
        with ground_truth_file.open("r", encoding="utf-8") as file:
            ground_truth = RagDataset.model_validate(json.load(file))
    except (json.JSONDecodeError, OSError, ValueError) as error:
        print(f"Could not read evaluation data: {error}")
        return

    ground_truth_by_id = {
        question.question_id: question
        for question in ground_truth.rag_questions
        if hasattr(question, "sources")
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

    print("Recall results:")
    for k in sorted(recalls):
        recall = recalls[k]
        print(f"Recall@{k}: {recall:.3f} ({recall * 100:.1f}%)")

    return recalls


if __name__ == "__main__":
    fire.Fire({
        "index": index,
        "search": search,
        "search_dataset": search_dataset,
        "answer": answer,
        "answer_dataset": answer_dataset,
        "evaluate": evaluate,
    })
