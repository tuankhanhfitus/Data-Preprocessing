"""Record exact Hugging Face revisions; run once before reproducible execution."""
import json
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / 'source_revisions.json'
SOURCES = {
    'weather': ('AiiN-aini/weatherAUS', 'dataset'),
    'imdb': ('stanfordnlp/imdb', 'dataset'),
    'minilm': ('sentence-transformers/all-MiniLM-L6-v2', 'model'),
}

if LOCK.exists():
    print(f'{LOCK} already exists; preserving locked revisions.')
else:
    api = HfApi()
    revisions = {}
    for key, (repo, kind) in SOURCES.items():
        sha = api.repo_info(repo_id=repo, repo_type=kind).sha
        if not sha:
            raise RuntimeError(f'No revision returned for {repo}')
        revisions[key] = {'repo': repo, 'revision': sha}
    LOCK.write_text(json.dumps(revisions, indent=2) + '\n', encoding='utf-8')
    print(LOCK.read_text(encoding='utf-8'))
