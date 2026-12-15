*This project has been created as part of the 42 curriculum by afomin*

# RAG against the machine

## Description

This project implements a local Retrieval-Augmented Generation system for a codebase. It indexes source files, retrieves relevant chunks for questions, uses a local model through Ollama to generate answers, and evaluates retrieval quality with Recall@k.

## System architecture

The pipeline contains four stages:

1. **Indexing:** read supported files and split them into chunks.
2. **Retrieval:** rank chunks with BM25 and return source locations.
3. **Generation:** provide retrieved context to a local model.
4. **Evaluation:** compare retrieved ranges with ground-truth sources.

## Chunking strategy

Python and Markdown/text files use separate delimiter strategies. Chunks keep exact character offsets and may overlap to preserve context around boundaries. Maximum chunk size is configurable.

## Retrieval method

The system uses BM25, a lexical ranking method based on term frequency and document length. Tokenization handles identifier boundaries, separators and stemming. Retrieval returns file paths and character ranges.

## Instructions

### Installation

```bash
make install
```

Python 3.12+, uv and Ollama are required. Install and start the configured model before answer generation.

```bash
ollama pull qwen3:0.6b
ollama serve
```

### Usage

```bash
uv run python -m src index --max_chunk_size 2000
uv run python -m src search "How does vLLM work?" --k 5
uv run python -m src search_dataset --dataset_path <dataset.json> --k 5 --save_directory <directory>
uv run python -m src answer "How does vLLM work?" --k 5
uv run python -m src answer_dataset --student_search_results_path <results.json> --save_directory <directory>
uv run python -m src evaluate --student_search_results_path <results.json> --dataset_path <answered-dataset.json>
```

Common tasks are available through the Makefile:

```bash
make run ARGS="index --max_chunk_size 2000"
make run ARGS='search "How does vLLM work?" --k 5'
make test
make lint
make clean
```

## Performance analysis

Recall@k compares retrieved source ranges with ground-truth ranges in the same file. Documentation and code datasets are evaluated separately. Performance must remain within the limits stated in the subject.

## Design decisions

Pydantic models validate exchanged data, BM25 provides fast local retrieval, and Ollama provides answer generation. Source ranges are preserved so results can be traced back to the corpus.

## Challenges faced

Important challenges are splitting code and documents appropriately, preserving exact offsets, matching natural-language questions with code identifiers, and keeping answers grounded in retrieved context.

## Resources

- Qwen on Ollama: https://ollama.com/library/qwen3
- Ollama documentation: https://docs.ollama.com
- Pydantic: https://docs.pydantic.dev
- BM25: https://en.wikipedia.org/wiki/Okapi_BM25
- Python 3 and uv documentation

AI tools were used to assist with implementation, debugging and documentation. All generated code and project decisions were reviewed and tested before use.

## Example usage

```bash
uv run python -m src index
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 5 \
  --save_directory data/output/search_results/UnansweredQuestions

./moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 5 --max_context_length 2000
```
