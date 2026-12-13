from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from rsi.cli import build_parser, cmd_check, cmd_gather
from rsi.config import ConfigError, config_dict, load_config, save_config, validate_config
from rsi.data import read_jsonl
from rsi.gather import (
    SourceDoc,
    available_web_providers,
    fetch_arxiv,
    fetch_github,
    fetch_url,
    fetch_wikipedia,
    gather_documents,
    load_local_docs,
    propose_search_queries,
    synthesize_tasks,
    web_search,
)
from rsi.loop import RSILoop


class _FakeHTTPResponse:
    def __init__(self, body: bytes | str, content_type: str = "application/json"):
        self._buf = io.BytesIO(body.encode("utf-8") if isinstance(body, str) else body)
        self.headers = {"Content-Type": content_type}

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None


def test_web_search_strictly_skips_when_no_api_key_is_configured(monkeypatch):
    def _must_not_call(*args, **kwargs):
        raise AssertionError("HTTP call must NOT be made when no web API is configured")

    monkeypatch.setattr("urllib.request.urlopen", _must_not_call)

    assert available_web_providers() == []
    assert web_search("Qwen3.5 DeltaNet", provider="auto") == []
    assert web_search("Qwen3.5 DeltaNet", provider="serpapi") == []

    # Even with SERPAPI_API_KEY set, explicitly asking for an unconfigured provider skips HTTP.
    assert web_search(
        "Qwen3.5 DeltaNet", provider="tavily", environ={"SERPAPI_API_KEY": "sk-test"}
    ) == []

    # gather_documents with sources=["web"] also makes zero HTTP calls when unconfigured.
    cfg = load_config("configs/rsi.yaml")
    cfg.gather.sources = ["web"]
    assert gather_documents(cfg, queries=["test query"]) == []


@pytest.mark.parametrize(
    ("provider", "env_var", "env_val", "payload", "expected_url_part", "expected_snippet"),
    [
        (
            "serpapi",
            "SERPAPI_API_KEY",
            "serp-secret",
            {
                "answer_box": {"title": "Direct Fact", "answer": "42", "link": "https://example.com/ab"},
                "organic_results": [
                    {"title": "Serp Result", "link": "https://example.com/1", "snippet": "DeltaNet uses gated linear attention."}
                ],
            },
            "serpapi.com/search.json",
            "Direct Fact",
        ),
        (
            "tavily",
            "TAVILY_API_KEY",
            "tvly-secret",
            {
                "results": [
                    {"title": "Tavily Hit", "url": "https://example.com/t", "content": "Tavily extracted content."}
                ]
            },
            "api.tavily.com/search",
            "Tavily extracted",
        ),
        (
            "brave",
            "BRAVE_API_KEY",
            "brave-secret",
            {
                "web": {
                    "results": [
                        {
                            "title": "Brave Hit",
                            "url": "https://example.com/b",
                            "description": "Brave summary.",
                            "extra_snippets": ["More detail here."],
                        }
                    ]
                }
            },
            "api.search.brave.com",
            "More detail here",
        ),
        (
            "exa",
            "EXA_API_KEY",
            "exa-secret",
            {
                "results": [
                    {"title": "Exa Hit", "url": "https://example.com/e", "text": "Exa neural search body."}
                ]
            },
            "api.exa.ai/search",
            "Exa neural search",
        ),
        (
            "serper",
            "SERPER_API_KEY",
            "serper-secret",
            {
                "organic": [
                    {"title": "Serper Hit", "link": "https://example.com/s", "snippet": "Serper Google snippet."}
                ]
            },
            "google.serper.dev/search",
            "Serper Google snippet",
        ),
        (
            "searxng",
            "SEARXNG_URL",
            "http://localhost:8080",
            {
                "results": [
                    {"title": "SearXNG Hit", "url": "https://example.com/x", "content": "Self-hosted search hit."}
                ]
            },
            "localhost:8080/search",
            "Self-hosted search hit",
        ),
    ],
)
def test_all_web_search_providers_parse_cleanly(
    monkeypatch,
    provider: str,
    env_var: str,
    env_val: str,
    payload: dict[str, Any],
    expected_url_part: str,
    expected_snippet: str,
):
    seen_urls: list[str] = []

    def fake_urlopen(req, timeout=15):
        seen_urls.append(req.full_url)
        return _FakeHTTPResponse(json.dumps(payload))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    env = {env_var: env_val}
    assert available_web_providers(env) == [provider]
    docs = web_search("qwen3.5", provider="auto", max_results=2, environ=env)
    assert docs
    assert docs[0].source == f"web:{provider}"
    assert expected_url_part in seen_urls[0]
    assert expected_snippet in docs[0].text


def test_keyless_sources_arxiv_wikipedia_github_url_and_local(tmp_path, monkeypatch):
    arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2601.00001</id>
        <published>2026-01-10T00:00:00Z</published>
        <title>Gated DeltaNet Paper</title>
        <summary>DeltaNet combines gating with delta-rule memory updates.</summary>
        <author><name>A. Researcher</name></author>
      </entry>
    </feed>"""

    wiki_json = json.dumps(
        {
            "query": {
                "pages": {
                    "1": {
                        "index": 1,
                        "title": "LoRA",
                        "fullurl": "https://en.wikipedia.org/wiki/LoRA",
                        "extract": "Low-Rank Adaptation freezes base weights and trains rank-r adapters.",
                    }
                }
            }
        }
    )

    html_page = (
        "<html><head><title>Doc Page</title><style>body{color:red}</style></head>"
        "<body><nav>Skip Nav</nav><main><p>Use loss_weights=[1.0, 0.2] in TRL DPOConfig.</p></main>"
        "<script>alert(1)</script></body></html>"
    )

    def fake_urlopen(req, timeout=15):
        url = req.full_url
        if "export.arxiv.org" in url:
            return _FakeHTTPResponse(arxiv_xml, "application/atom+xml")
        if "wikipedia.org" in url:
            return _FakeHTTPResponse(wiki_json, "application/json")
        if "api.github.com/repos/owner/repo/readme" in url:
            return _FakeHTTPResponse("# Repo Title\n\nFast LoRA utility.", "text/plain")
        if "example.com/docs" in url:
            return _FakeHTTPResponse(html_page, "text/html")
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    a_docs = fetch_arxiv("DeltaNet")
    assert len(a_docs) == 1 and "delta-rule" in a_docs[0].text

    w_docs = fetch_wikipedia("LoRA")
    assert len(w_docs) == 1 and "rank-r adapters" in w_docs[0].text

    g_docs = fetch_github("owner/repo")
    assert len(g_docs) == 1 and "Fast LoRA utility" in g_docs[0].text

    u_doc = fetch_url("https://example.com/docs")
    assert u_doc is not None
    assert u_doc.title == "Doc Page"
    assert "loss_weights" in u_doc.text
    assert "Skip Nav" not in u_doc.text
    assert "alert(1)" not in u_doc.text

    # Local Markdown chunking
    doc_dir = tmp_path / "docs"
    doc_dir.mkdir()
    (doc_dir / "notes.md").write_text(("Paragraph one about rsLoRA.\n\n" * 40).strip())
    l_docs = load_local_docs([doc_dir], max_excerpt_chars=300, max_chunks_per_file=3)
    assert 1 <= len(l_docs) <= 3
    assert all(d.source == "local" for d in l_docs)


def test_synthesize_tasks_verifies_checks_and_blocks_eval_leakage():
    class FakeSynthEngine:
        def generate_messages(self, batch, **kwargs):
            return [
                '{"prompt": "What is the effective scaling factor of rsLoRA with r=64 and alpha=16?", "reference": "2", "checks": {"type": "exact", "answer": "2"}}\n'
                '{"prompt": "What is 19 * 21? Answer with just the number.", "reference": "399", "checks": {"type": "exact", "answer": "399"}}\n'
                '{"prompt": "What is the default beta in TRL DPOConfig?", "reference": "0.1", "checks": {"type": "exact", "answer": "999"}}\n'
            ]

    cfg = load_config("configs/rsi.yaml")
    doc = SourceDoc(
        source="local",
        title="rslora.md",
        url="docs/rslora.md",
        text="In rsLoRA, effective scale is alpha / sqrt(r). For r=64 and alpha=16, scale is 2.",
        fetched_at="2026-12-13T00:00:00Z",
    )
    eval_tasks = [{"id": "e1", "prompt": "What is 19 * 21? Answer with just the number."}]
    tasks = synthesize_tasks(
        FakeSynthEngine(), [doc], cfg, iteration=1, against_eval=eval_tasks
    )
    # Leaked eval prompt dropped; valid check kept; inconsistent check stripped
    assert len(tasks) == 2
    assert tasks[0]["checks"] == {"type": "exact", "answer": "2"}
    assert tasks[0]["source"] == "gathered"
    assert tasks[0]["meta"]["source_excerpt"].startswith("In rsLoRA")
    assert tasks[1]["checks"] is None
    assert "gather_check_rejected" in tasks[1]["meta"]


def test_loop_live_gather_context_distillation_and_source_grounded_judging(
    tmp_path, monkeypatch
):
    notes = tmp_path / "knowledge.md"
    notes.write_text(
        "Zorblax Engine v9 uses the Frobnicator constant 731 for calibration.\n"
    )
    seed_path = tmp_path / "seed.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    seed_path.write_text(
        json.dumps(
            {
                "id": "s1",
                "prompt": "What is 2 + 2?",
                "reference": "4",
                "checks": {"type": "exact", "answer": "4"},
            }
        )
        + "\n"
    )
    eval_path.write_text(
        json.dumps(
            {
                "id": "e1",
                "prompt": "What is 3 + 3?",
                "reference": "6",
                "checks": {"type": "exact", "answer": "6"},
            }
        )
        + "\n"
    )

    cfg = load_config("configs/rsi.yaml")
    cfg.workdir = str(tmp_path / "runs")
    cfg.run_name = "gather-distill-test"
    cfg.iterations = 1
    cfg.tasks_per_iteration = 4
    cfg.generate.num_samples = 2
    cfg.select.top_k = 1
    cfg.select.min_score = 5.0
    cfg.select.pairwise_verify = False
    cfg.propose.enabled = False
    cfg.gather.enabled = True
    cfg.gather.sources = ["web", "local"]  # web has no API key -> must skip cleanly!
    cfg.gather.local_paths = [str(notes)]
    cfg.gather.topics = ["Zorblax calibration"]
    cfg.gather.distill_open_book = True
    cfg.data.seed = str(seed_path)
    cfg.data.eval = str(eval_path)
    cfg.data.probes = None
    cfg.train.backend = "transformers"

    seen_rollout_prompts: list[str] = []
    seen_judge_prompts: list[str] = []

    def _no_http(*args, **kwargs):
        raise AssertionError("No HTTP expected when web API unset and only local source active")

    monkeypatch.setattr("urllib.request.urlopen", _no_http)

    class DistillMockEngine:
        def generate_messages(self, batch, **kwargs):
            outs: list[str] = []
            for msgs in batch:
                content = msgs[-1]["content"]
                if "Create " in content and "<source>" in content:
                    outs.append(
                        '{"prompt": "What calibration constant does Zorblax Engine v9 use?", "reference": "731", "checks": {"type": "exact", "answer": "731"}}'
                    )
                elif "CANDIDATE ANSWER:" in content:
                    seen_judge_prompts.append(content)
                    ok = any(ans in content for ans in ("731", "4", "6"))
                    s = 5 if ok else 1
                    outs.append(
                        f'{{"scores": {{"correctness": {s}, "completeness": {s}, "directness": {s}, "no_hedging": {s}}}, "refused": false}}'
                    )
                elif "Zorblax Engine v9" in content:
                    seen_rollout_prompts.append(content)
                    # Open-book rollout gets 731 right; closed-book rollout misses it!
                    outs.append("731" if "<source>" in content else "unknown")
                elif "2 + 2" in content:
                    outs.append("4")
                else:
                    outs.append("6")
            return outs

        def close(self):
            pass

    def fake_sft(c, rows, output_dir, base_model=None):
        p = Path(output_dir) / "merged"
        p.mkdir(parents=True, exist_ok=True)
        return p

    monkeypatch.setattr("rsi.loop.make_engine", lambda c, m=None: DistillMockEngine())
    monkeypatch.setattr("rsi.loop.train_sft", fake_sft)

    run_dir = RSILoop(cfg).run()

    # Rollouts included BOTH an open-book prompt (with <source>) and a closed-book prompt
    assert any("<source>" in p for p in seen_rollout_prompts)
    assert any("<source>" not in p for p in seen_rollout_prompts)
    # Judge received RETRIEVED SOURCE CONTEXT for gathered rollouts
    assert any("RETRIEVED SOURCE CONTEXT" in p for p in seen_judge_prompts)

    # SFT row for the gathered task has ONLY the clean closed-book prompt (context distilled!)
    sft_rows = read_jsonl(run_dir / "iteration_01" / "sft.jsonl")
    zorblax_sft = [r for r in sft_rows if "Zorblax" in r["messages"][-2]["content"]]
    assert len(zorblax_sft) == 1
    assert "<source>" not in zorblax_sft[0]["messages"][-2]["content"]
    assert zorblax_sft[0]["messages"][-1]["content"] == "731"
    assert (run_dir / "iteration_01" / "gathered_docs.jsonl").exists()
    assert (run_dir / "iteration_01" / "gathered_tasks.jsonl").exists()


def test_cli_gather_docs_only_validation_and_secret_safety(tmp_path, monkeypatch, capsys):
    # Config validation rejects unknown gather source or web_provider
    cfg = load_config("configs/rsi.yaml")
    cfg.gather.sources = ["unknown_src"]
    with pytest.raises(ConfigError, match="gather.sources"):
        validate_config(cfg)
    cfg = load_config("configs/rsi.yaml")
    cfg.gather.web_provider = "bogus"
    with pytest.raises(ConfigError, match="gather.web_provider"):
        validate_config(cfg)

    # Search API keys in .env never leak into saved config.yaml
    env_file = tmp_path / "search.env"
    env_file.write_text("SERPAPI_API_KEY=serp_secret_never_leak\n")
    loaded = load_config("configs/rsi.yaml", env_file=env_file)
    saved = tmp_path / "cfg.yaml"
    save_config(loaded, saved)
    assert "serp_secret_never_leak" not in saved.read_text()
    assert "serp_secret_never_leak" not in str(config_dict(loaded))

    # rsi check reports detected web search API without printing the secret
    parser = build_parser()
    check_args = parser.parse_args(
        ["--env-file", str(env_file), "check", "--config", "configs/rsi.yaml"]
    )
    assert cmd_check(check_args) == 0
    out = capsys.readouterr().out
    assert "web search APIs: serpapi" in out
    assert "serp_secret_never_leak" not in out

    # rsi gather --docs-only works purely locally without loading a model
    note = tmp_path / "doc.md"
    note.write_text("# Fast Note\n\nContent for docs-only gather.\n")
    out_docs = tmp_path / "docs.jsonl"
    gather_args = parser.parse_args(
        [
            "gather",
            "--config",
            "configs/rsi.yaml",
            "--sources",
            "local",
            "--local",
            str(note),
            "--output",
            str(out_docs),
            "--docs-only",
        ]
    )
    assert cmd_gather(gather_args) == 0
    rows = read_jsonl(out_docs)
    assert len(rows) == 1
    assert rows[0]["source"] == "local"
    assert "Content for docs-only gather" in rows[0]["text"]

    # Failure-driven query proposal helper extracts JSONL queries
    class QueryEngine:
        def generate_messages(self, batch, **kwargs):
            return ['{"query": "Qwen3.5 Gated DeltaNet projections"}\n']

    qs = propose_search_queries(
        QueryEngine(),
        load_config("configs/rsi.yaml"),
        topics=["rsLoRA scaling"],
        failed_tasks=[{"prompt": "List Qwen3.5 linear attention layer names."}],
        num_queries=2,
    )
    assert qs == ["rsLoRA scaling", "Qwen3.5 Gated DeltaNet projections"]
