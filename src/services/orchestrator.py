"""
Main workflow orchestration for tagging.

This module coordinates the tagging workflow with cache-first strategy.
"""
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlsplit

from eegdash_tagger.tagging import OpenRouterTagger, ParsedMetadata
from eegdash_tagger.metadata import build_dataset_summary_from_path
from eegdash_tagger.scraping import extract_dois_from_references, fetch_abstract_with_cache

from .cache import TaggingCache
from .config import config_hash_for_tagger


# Git hosts the tagger may clone from. Override with a comma-separated
# TAGGER_ALLOWED_GIT_PREFIXES (e.g. for a mirror); anything else is rejected
# so the API cannot be used to clone arbitrary URLs.
DEFAULT_ALLOWED_GIT_PREFIXES = (
    "https://github.com/OpenNeuroDatasets/",
    "https://github.com/nemarDatasets/",
    "https://github.com/nemarOrg/",
)
_DATASET_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def _split_https_url(url: str):
    """Return ``(host, [path segments])`` for a plain https URL, else None.

    Rejects userinfo, explicit ports, query/fragment and dot segments
    (literal or percent-encoded), so the host we compare is the host git
    actually connects to.
    """
    if not url or any(c.isspace() or c == "\\" for c in url):
        return None
    lowered = url.lower()
    if ".." in url or "%2e" in lowered:
        return None
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    if parts.scheme.lower() != "https" or not parts.hostname:
        return None
    if parts.username is not None or parts.password is not None or port is not None:
        return None
    if "@" in parts.netloc or parts.query or parts.fragment:
        return None
    segments = [seg for seg in parts.path.split("/") if seg]
    if any(seg == "." for seg in segments):
        return None
    return parts.hostname.lower(), [seg.lower() for seg in segments]


def _allowed_prefixes():
    raw = os.getenv("TAGGER_ALLOWED_GIT_PREFIXES")
    prefixes = [p.strip() for p in raw.split(",")] if raw else DEFAULT_ALLOWED_GIT_PREFIXES
    return [split for split in map(_split_https_url, prefixes) if split]


def is_allowed_source_url(url: str) -> bool:
    """True if ``url`` is an https URL on an allowed host, under an allowed path.

    Host match is exact (case-insensitive); the path must start with the
    prefix's full path segments and name at least one more segment.
    """
    split = _split_https_url(url)
    if split is None:
        return False
    host, segments = split
    return any(
        host == p_host
        and len(segments) > len(p_segments)
        and segments[: len(p_segments)] == p_segments
        for p_host, p_segments in _allowed_prefixes()
    )


def is_valid_dataset_id(dataset_id: str) -> bool:
    """Dataset ids become directory names, so no separators or ``..``."""
    return bool(_DATASET_ID_RE.fullmatch(dataset_id)) and ".." not in dataset_id


class TaggingOrchestrator:
    """
    Orchestrates the tagging workflow with cache-first strategy.

    Flow:
    1. Clone repository
    2. Extract BIDS metadata
    3. Fetch paper abstracts
    4. Check cache
    5. On miss: call LLM, store result
    6. Return result
    """

    def __init__(
        self,
        tagger: OpenRouterTagger,
        cache: TaggingCache,
        allow_on_demand: bool = True,
        serve_stale_on_error: bool = True,
        clone_timeout: int = 120,
        abstract_cache_path: Path = None
    ):
        """
        Initialize the orchestrator.

        Args:
            tagger: OpenRouterTagger instance for LLM calls
            cache: TaggingCache instance for result caching
            allow_on_demand: If False, only serve cached results
            serve_stale_on_error: Serve stale results on LLM errors
            clone_timeout: Timeout for git clone in seconds
            abstract_cache_path: Path to abstract cache file
        """
        self.tagger = tagger
        self.cache = cache
        self.cache.config_hash = config_hash_for_tagger(tagger)
        self.allow_on_demand = allow_on_demand
        self.serve_stale_on_error = serve_stale_on_error
        self.clone_timeout = clone_timeout
        self.abstract_cache_path = abstract_cache_path or Path("data/cache/abstract_cache.json")

    def tag(
        self,
        dataset_id: str,
        source_url: str,
        force_refresh: bool = False
    ) -> Dict[str, Any]:
        """
        Tag a dataset with cache-first strategy.

        Args:
            dataset_id: Dataset identifier (e.g., "ds004398")
            source_url: Git repository URL
            force_refresh: Skip cache lookup and force new LLM call

        Returns:
            Tagging result dict with keys:
            - dataset_id, pathology, modality, type, confidence, reasoning
            - from_cache: bool
            - stale: bool (if serving stale result)
            - cache_key: str (for debugging)
            - error: str (if error occurred)
        """
        # Clone and extract metadata
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                repo_path = self._clone_repo(source_url, dataset_id, tmpdir)
                metadata = self._extract_metadata(repo_path)
            except Exception as e:
                # Clone failed - try to serve stale result
                if self.serve_stale_on_error:
                    stale = self.cache.get_any_for_dataset(dataset_id)
                    if stale:
                        return {
                            **stale["result"],
                            "dataset_id": dataset_id,
                            "from_cache": True,
                            "stale": True,
                            "error": f"Clone failed: {str(e)}"
                        }
                return self._error_response(dataset_id, f"Clone failed: {str(e)}")

        # Check for sufficient data
        if not metadata.get('readme') and not metadata.get('dataset_description'):
            return self._insufficient_data_response(dataset_id)

        # Use the current effective prompt, including edits since startup.
        self.cache.config_hash = config_hash_for_tagger(self.tagger)

        # Build cache key
        cache_key = self.cache.build_key(
            dataset_id=dataset_id,
            metadata=metadata,
            model=self.tagger.model
        )

        # Check cache (unless force refresh)
        if not force_refresh:
            cached = self.cache.get(cache_key)
            if cached:
                return {
                    **cached,
                    "dataset_id": dataset_id,
                    "from_cache": True,
                    "cache_key": cache_key
                }

        # Cache miss - check if on-demand allowed
        if not self.allow_on_demand:
            stale = self.cache.get_any_for_dataset(dataset_id)
            if stale:
                return {
                    **stale["result"],
                    "dataset_id": dataset_id,
                    "from_cache": True,
                    "stale": True
                }
            return self._cache_miss_response(dataset_id)

        # Call LLM
        try:
            parsed = self._build_parsed_metadata(metadata)
            result = self.tagger.tag_with_details(parsed, dataset_id)

            # Store in cache
            self.cache.set(cache_key, result, metadata)

            return {
                **result,
                "dataset_id": dataset_id,
                "from_cache": False,
                "cache_key": cache_key
            }

        except Exception as e:
            if self.serve_stale_on_error:
                stale = self.cache.get_any_for_dataset(dataset_id)
                if stale:
                    return {
                        **stale["result"],
                        "dataset_id": dataset_id,
                        "from_cache": True,
                        "stale": True,
                        "error": f"LLM call failed: {str(e)}"
                    }
            return self._error_response(dataset_id, f"LLM call failed: {str(e)}")

    def _clone_repo(self, source_url: str, dataset_id: str, tmpdir: str) -> str:
        """
        Shallow clone repository.

        Args:
            source_url: Git repository URL
            dataset_id: Dataset identifier (used as directory name)
            tmpdir: Temporary directory path

        Returns:
            Path to cloned repository

        Raises:
            RuntimeError: If clone fails
        """
        if not is_allowed_source_url(source_url):
            raise RuntimeError(f"source_url not in allowed git hosts: {source_url}")
        if not is_valid_dataset_id(dataset_id):
            raise RuntimeError(f"invalid dataset_id: {dataset_id!r}")
        repo_path = os.path.join(tmpdir, dataset_id)
        env = os.environ.copy()
        env['GIT_LFS_SKIP_SMUDGE'] = '1'
        env['GIT_TERMINAL_PROMPT'] = '0'

        result = subprocess.run(
            [
                'git', '-c', 'http.followRedirects=false',
                'clone', '--depth', '1', '--', source_url, repo_path,
            ],
            env=env,
            capture_output=True,
            timeout=self.clone_timeout
        )

        if result.returncode != 0:
            raise RuntimeError(result.stderr.decode())

        return repo_path

    def _extract_metadata(self, repo_path: str) -> Dict[str, Any]:
        """
        Extract BIDS metadata and fetch paper abstracts.

        Args:
            repo_path: Path to cloned repository

        Returns:
            Metadata dict ready for tagging
        """
        # Parse BIDS structure
        summary = build_dataset_summary_from_path(repo_path)
        metadata = summary.to_llm_json()

        # Fetch paper abstracts from DOIs
        paper_abstract = ""
        if summary.dataset_description:
            dois = extract_dois_from_references(summary.dataset_description, None)
            for doi in dois[:2]:  # Max 2 abstracts
                abstract = fetch_abstract_with_cache(doi, self.abstract_cache_path)
                if abstract:
                    paper_abstract += f"\n\n{abstract}"

        metadata['paper_abstract'] = paper_abstract.strip()
        return metadata

    def _build_parsed_metadata(self, metadata: Dict[str, Any]) -> ParsedMetadata:
        """
        Convert metadata dict to ParsedMetadata TypedDict.

        Args:
            metadata: Extracted metadata dict

        Returns:
            ParsedMetadata instance
        """
        return ParsedMetadata(
            title=metadata.get('title', ''),
            dataset_description=metadata.get('dataset_description', ''),
            readme=metadata.get('readme', ''),
            participants_overview=metadata.get('participants_overview', ''),
            tasks=metadata.get('tasks', []),
            events=metadata.get('events', []),
            paper_abstract=metadata.get('paper_abstract', ''),
            task_details=metadata.get('task_details', '')
        )

    def _insufficient_data_response(self, dataset_id: str) -> Dict[str, Any]:
        """Response when dataset has insufficient metadata."""
        return {
            "dataset_id": dataset_id,
            "pathology": ["Unknown"],
            "modality": ["Unknown"],
            "type": ["Unknown"],
            "confidence": {"pathology": 0, "modality": 0, "type": 0},
            "reasoning": {},
            "from_cache": False,
            "error": "Insufficient metadata - no readme or dataset_description found"
        }

    def _cache_miss_response(self, dataset_id: str) -> Dict[str, Any]:
        """Response when cache miss and on-demand disabled."""
        return {
            "dataset_id": dataset_id,
            "pathology": ["Unknown"],
            "modality": ["Unknown"],
            "type": ["Unknown"],
            "confidence": {"pathology": 0, "modality": 0, "type": 0},
            "reasoning": {},
            "from_cache": False,
            "error": "Cache miss and on-demand tagging disabled"
        }

    def _error_response(self, dataset_id: str, error: str) -> Dict[str, Any]:
        """Generic error response."""
        return {
            "dataset_id": dataset_id,
            "pathology": ["Unknown"],
            "modality": ["Unknown"],
            "type": ["Unknown"],
            "confidence": {"pathology": 0, "modality": 0, "type": 0},
            "reasoning": {},
            "from_cache": False,
            "error": error
        }
