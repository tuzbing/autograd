#!/usr/bin/env python3
"""
python download_dataset.py --output=../datasets --workers 10
默认目标：https://huggingface.co/datasets/emozilla/pg19/tree/main/data
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import gzip
import sqlite3

PRINT_LOCK = threading.Lock()
CHUNK_SIZE = 1024 * 1024  # 1 MB
BAD_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f\ufffd\ue000-\uf8ff]+")
WIKI_TAIL_RE = re.compile(
    r"\n##+\s*(?:See also|References|External links|Further reading|Notes|Bibliography)[ \t]*(?:\r?\n|$)",
    re.IGNORECASE,
)
WIKI_TRIVIA_TITLE_RE = re.compile(
    r"(?:^(?:list of |lists of |index of |bibliography of |timeline of \d|\d{3,4}s?$|\d{3,4}\s+in\s+)"
    r"|^(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}$"
    r"|\b(?:disambiguation|discography|filmography|videography|season \d+|episode \d+|episodes\)|football club|f\.c\.|infantry regiment|volunteer infantry|tank corps)\b"
    r"|\bat the \d{4} (?:summer|winter) olympics\b"
    r"|\b\d{4}\b.*\b(?:season|championships?|grand prix|nfl draft|nba draft|box office)\b)"
)
WIKI_META_PREFIXES = (
    "wikipedia:", "template:", "category:", "portal:", "help:", "file:",
    "image:", "special:", "module:", "draft:", "talk:", "user:", "mediawiki:",
)
EN_STOPWORDS = (" the ", " of ", " and ", " to ", " in ", " is ", " that ", " for ", " with ", " as ")
FINEMATH_SKIP_DOMAINS = (
    "libretexts.org", "stackexchange.com", "mathoverflow.net",
    "arxiv.org", "proofwiki.org", "books.google.",
)
COSMO_BAD_FORMATS = ("story", "poem", "blog", "wikihow", "forum", "reddit", "social")
COSMO_BAD_AUDIENCES = ("child", "kid", "grade_school", "middle_school", "layperson")
COSMO_BAD_TOPICS = (
    "workplace software", "google docs", "google sheets",
    "microsoft word", "microsoft excel", "powerpoint",
)
ULTRA_TEXTBOOK_SOURCES = (
    "textbook_quality_programming", "clean_notebooks_filtered", "libre_chem_textbooks",
)
OPENSTAX_SKIP_SECTIONS = (
    "preface", "index", "answer key", "appendix", "table of ",
    "glossary", "bibliography", "references", "review exercises", "practice test",
)
OPENSTAX_BOILER_RE = re.compile(r"(?i)Access\s+for\s+free\s+at\s+openstax\.org\.?")
OSR2_SHELL_RE = re.compile(
    r"(?is)^\s*Solve\s+the\s+following\s+problem\.\s*Make\s+sure\s+to\s+put\s+the\s+answer\s*\(and\s+only\s+answer\)\s*inside\s*\\boxed\{\}\.\s*"
)
WIKI_CORE_TITLES: set[str] = set()
OFFLINE_FILTER_REPOS = {
    "common-pile/doab_filtered",
    "common-pile/pubmed_filtered",
    "common-pile/uk_hansard_filtered",
    "common-pile/regulations_filtered",
    "common-pile/stackexchange_filtered",
    "PleIAs/Telco-Common-Corpus",
    "open-thoughts/OpenThoughts-114k",
    "common-pile/caselaw_access_project_filtered",
    "common-pile/stackv2_edu_filtered",
    "yoonholee/olympiad-books-open-source",
    "JackHsieh/peS2o-humanities",
    "HuggingFaceTB/finemath",
    "HuggingFaceTB/cosmopedia",
    "HuggingFaceFW/finewiki",
    "HuggingFaceTB/dclm-edu",
    "HuggingFaceTB/openstax_paragraphs",
    "Locutusque/UltraTextbooks-2.0",
    "nvidia/Nemotron-Pretraining-Specialized-v1.1",
    "nvidia/OpenCodeInstruct",
    "open-r1/Mixture-of-Thoughts",
    "open-thoughts/OpenThoughts3-1.2M",
    "nvidia/OpenScienceReasoning-2",
    "nvidia/Nemotron-Pretraining-Specialized-v1",
}
STEM_SE_DOMAINS = (
    "://mathoverflow.net",
    "://math.stackexchange.com",
    "://physics.stackexchange.com",
    "://stats.stackexchange.com",
    "://chemistry.stackexchange.com",
    "://biology.stackexchange.com",
    "://cstheory.stackexchange.com",
    "://scicomp.stackexchange.com",
    "://electronics.stackexchange.com",
    "://engineering.stackexchange.com",
    "://earthscience.stackexchange.com",
    "://astronomy.stackexchange.com",
    "://space.stackexchange.com",
    "://economics.stackexchange.com",
    "://quant.stackexchange.com",
    "://or.stackexchange.com",
    "://philosophy.stackexchange.com",
    "://cogsci.stackexchange.com",
    "://linguistics.stackexchange.com",
    "://hsm.stackexchange.com",
)
STEM_SE_BYTES = tuple(d.encode("utf-8") for d in STEM_SE_DOMAINS)

class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """跨域重定向时剥离 Authorization 请求头，避免 S3/CDN 返回 400 错误。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = urllib.parse.urlparse(req.full_url).netloc
        new_host = urllib.parse.urlparse(new_req.full_url).netloc
        if old_host != new_host:
            new_req.remove_header("Authorization")
        return new_req


def log(msg: str) -> None:
    with PRINT_LOCK:
        print(msg, flush=True)


def format_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def make_headers(token: str | None = None, extra: dict | None = None) -> dict:
    headers = {"User-Agent": "python-stdlib-hf-downloader/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if extra:
        headers.update(extra)
    return headers


def list_dataset_files(
    repo_id: str,
    revision: str,
    subpath: str,
    endpoint: str,
    token: str | None = None,
    timeout: int = 30,
) -> list[dict]:
    """调用 Hugging Face Tree API 列出目录下所有文件（支持自动翻页）。"""
    subpath = subpath.strip("/")
    base = f"{endpoint.rstrip('/')}/api/datasets/{repo_id}/tree/{revision}"
    url = f"{base}/{urllib.parse.quote(subpath, safe='/')}?recursive=true" if subpath else f"{base}?recursive=true"

    opener = urllib.request.build_opener(SafeRedirectHandler())
    files: list[dict] = []

    while url:
        req = urllib.request.Request(url, headers=make_headers(token))
        with opener.open(req, timeout=timeout) as resp:
            items = json.loads(resp.read().decode("utf-8"))
            for item in items:
                if item.get("type") == "file":
                    lfs = item.get("lfs") or {}
                    files.append(
                        {
                            "path": item["path"],
                            "size": lfs.get("size") or item.get("size"),
                            "sha256": lfs.get("oid"),
                        }
                    )

            # 检查是否存在 Link 分页头
            link_header = resp.headers.get("Link", "")
            match = re.search(r'<([^>]+)>;\s*rel="next"', link_header)
            url = match.group(1) if match else None

    return files


def calc_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest()


def download_one(
    file_info: dict,
    repo_id: str,
    revision: str,
    endpoint: str,
    output_dir: Path,
    token: str | None,
    verify_hash: bool,
    max_retries: int,
    timeout: int,
) -> tuple[str, bool, str]:
    """下载单个文件，支持断点续传、失败重试与 SHA-256 校验。"""
    rel_path = file_info["path"]
    expected_size = file_info["size"]
    expected_sha256 = file_info["sha256"]

    dest_path = output_dir / rel_path
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    sha_marker = dest_path.with_name(f".{dest_path.name}.sha256")
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. 已存在且校验通过则跳过（离线过滤数据集通过 .sha256 标记校验原始哈希）
    if repo_id in OFFLINE_FILTER_REPOS:
        if sha_marker.exists():
            parts = sha_marker.read_text(encoding="utf-8").strip().split(":")
            saved_sha = parts[0]
            kept_cnt = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
            hash_ok = (not verify_hash) or (not expected_sha256) or (saved_sha == expected_sha256)
            must_exist = kept_cnt > 0 or (rel_path.lower().endswith(".parquet") and bool(file_info.get("is_last")))
            file_ok = (dest_path.exists() and dest_path.stat().st_size > 0) if must_exist else (not dest_path.exists())
            if hash_ok and file_ok:
                sz_str = format_size(dest_path.stat().st_size) if dest_path.exists() else "0 B"
                log(f"[跳过(已过滤)] {rel_path} ({sz_str}, 保留 {kept_cnt} 条)")
                return rel_path, True, "skipped"
        dest_path.unlink(missing_ok=True)
    elif dest_path.exists():
        local_size = dest_path.stat().st_size
        if expected_size is not None and local_size == expected_size:
            log(f"[跳过] {rel_path} ({format_size(local_size)})")
            return rel_path, True, "skipped"
        if expected_size is None and (not verify_hash or not expected_sha256 or calc_sha256(dest_path) == expected_sha256):
            log(f"[跳过] {rel_path} ({format_size(local_size)})")
            return rel_path, True, "skipped"
        log(f"[文件大小或校验异常，重新下载] {rel_path}")
        dest_path.unlink()

    encoded_path = urllib.parse.quote(rel_path, safe="/")
    url = f"{endpoint.rstrip('/')}/datasets/{repo_id}/resolve/{revision}/{encoded_path}"
    opener = urllib.request.build_opener(SafeRedirectHandler())

    for attempt in range(1, max_retries + 1):
        try:
            existing = part_path.stat().st_size if part_path.exists() else 0

            # 如果 .part 文件异常大于目标大小，重新开始
            if expected_size is not None and existing > expected_size:
                part_path.unlink()
                existing = 0

            # 若 .part 已完整，直接进入校验与重命名
            if expected_size is None or existing < expected_size:
                extra_headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
                req = urllib.request.Request(url, headers=make_headers(token, extra_headers))

                if existing > 0:
                    log(f"[续传] {rel_path} 从 {format_size(existing)} 继续 (尝试 {attempt}/{max_retries})")
                else:
                    log(f"[开始] {rel_path} ({format_size(expected_size or 0)})")

                with opener.open(req, timeout=timeout) as resp:
                    status = resp.status
                    if existing > 0 and status == 206:
                        mode = "ab"
                        downloaded = existing
                    else:
                        mode = "wb"
                        downloaded = 0

                    last_report = time.monotonic()
                    with part_path.open(mode) as f:
                        while True:
                            chunk = resp.read(CHUNK_SIZE)
                            if not chunk:
                                break
                            f.write(chunk)
                            downloaded += len(chunk)

                            now = time.monotonic()
                            if now - last_report >= 10:
                                pct = f"{downloaded / expected_size * 100:.1f}%" if expected_size else "?"
                                log(f"[进度] {rel_path}: {format_size(downloaded)} / {format_size(expected_size or 0)} ({pct})")
                                last_report = now

            # 校验文件大小
            final_size = part_path.stat().st_size
            if expected_size is not None and final_size != expected_size:
                raise IOError(f"文件大小不匹配: 实际 {final_size}, 期望 {expected_size}")

            # 校验 LFS SHA-256
            if verify_hash and expected_sha256:
                actual_sha256 = calc_sha256(part_path)
                if actual_sha256 != expected_sha256:
                    part_path.unlink(missing_ok=True)
                    raise IOError(f"SHA-256 校验失败: 实际 {actual_sha256[:12]}, 期望 {expected_sha256[:12]}")

            if repo_id in OFFLINE_FILTER_REPOS:
                is_pq = rel_path.lower().endswith(".parquet")
                is_gz = rel_path.lower().endswith(".gz")
                keep_empty = is_pq and bool(file_info.get("is_last"))
                filt_tmp = dest_path.with_suffix(dest_path.suffix + ".filt.tmp")
                total_cnt = 0
                kept_cnt = 0
                try:
                    if is_pq:
                        import pyarrow as pa
                        import pyarrow.parquet as pq
                        pf = pq.ParquetFile(part_path)
                        total_cnt = pf.metadata.num_rows
                        schema_names = set(pf.schema_arrow.names)
                        text_only_repo = repo_id in (
                            "JackHsieh/peS2o-humanities",
                            "HuggingFaceTB/finemath",
                            "HuggingFaceTB/cosmopedia",
                            "HuggingFaceFW/finewiki",
                            "HuggingFaceTB/dclm-edu",
                            "HuggingFaceTB/openstax_paragraphs",
                            "Locutusque/UltraTextbooks-2.0",
                            "nvidia/Nemotron-Pretraining-Specialized-v1.1",
                            "nvidia/OpenCodeInstruct",
                            "open-r1/Mixture-of-Thoughts",
                            "open-thoughts/OpenThoughts3-1.2M",
                            "nvidia/OpenScienceReasoning-2",
                            "nvidia/Nemotron-Pretraining-Specialized-v1",
                        )
                        if repo_id == "PleIAs/Telco-Common-Corpus":
                            cols = [c for c in ("text", "collection") if c in schema_names]
                        elif repo_id == "open-thoughts/OpenThoughts-114k":
                            cols = [c for c in ("problem", "deepseek_reasoning", "deepseek_solution", "domain") if c in schema_names]
                        elif repo_id == "yoonholee/olympiad-books-open-source":
                            cols = [c for c in ("text", "book_key") if c in schema_names]
                        elif repo_id == "JackHsieh/peS2o-humanities":
                            cols = [c for c in ("text", "s2_fields") if c in schema_names]
                        elif repo_id == "HuggingFaceTB/finemath":
                            cols = [c for c in ("text", "url", "int_score", "token_count", "language", "language_score") if c in schema_names]
                        elif repo_id == "HuggingFaceTB/cosmopedia":
                            cols = [c for c in ("text", "prompt", "format", "audience") if c in schema_names]
                        elif repo_id == "HuggingFaceTB/dclm-edu":
                            cols = [c for c in ("text", "edu_score", "int_score", "score") if c in schema_names]
                        elif repo_id == "HuggingFaceTB/openstax_paragraphs":
                            cols = [c for c in ("book_title", "language", "chapters") if c in schema_names]
                        elif repo_id == "Locutusque/UltraTextbooks-2.0":
                            cols = [c for c in ("text", "source") if c in schema_names]
                        elif repo_id in ("nvidia/Nemotron-Pretraining-Specialized-v1.1", "nvidia/Nemotron-Pretraining-Specialized-v1"):
                            cols = [c for c in ("text", "license") if c in schema_names]
                        elif repo_id == "nvidia/OpenCodeInstruct":
                            cols = [c for c in ("input", "output", "average_test_score") if c in schema_names]
                        elif repo_id == "open-r1/Mixture-of-Thoughts":
                            cols = [c for c in ("messages",) if c in schema_names]
                        elif repo_id == "open-thoughts/OpenThoughts3-1.2M":
                            cols = [c for c in ("conversations", "domain") if c in schema_names]
                        elif repo_id == "nvidia/OpenScienceReasoning-2":
                            cols = [c for c in ("input", "question", "problem", "output", "generated_solution", "r1_generation", "solution") if c in schema_names]
                        else:
                            cols = [c for c in ("title", "text", "in_language") if c in schema_names]
                        if text_only_repo:
                            out_schema = pa.schema([pa.field("text", pa.string())])
                        elif repo_id == "yoonholee/olympiad-books-open-source":
                            out_schema = pa.schema([pa.field("text", pa.string()), pa.field("book_key", pa.string())])
                        else:
                            out_schema = pa.schema([pf.schema_arrow.field(c) for c in cols])
                        seen_olympiad: set[bytes] = set()
                        writer = None
                        try:
                            for rg_i in range(pf.num_row_groups):
                                if repo_id == "PleIAs/Telco-Common-Corpus" and "collection" in schema_names:
                                    if "IETF-RFCs" not in pf.read_row_group(rg_i, columns=["collection"]).column(0).to_pylist():
                                        continue
                                elif repo_id == "open-thoughts/OpenThoughts-114k" and "domain" in schema_names:
                                    if not any(str(v or "").strip().lower() not in ("math", "code") for v in pf.read_row_group(rg_i, columns=["domain"]).column(0).to_pylist()):
                                        continue
                                elif repo_id == "yoonholee/olympiad-books-open-source" and "book_key" in schema_names:
                                    if not any(v in ("napkin", "openlogic") for v in pf.read_row_group(rg_i, columns=["book_key"]).column(0).to_pylist()):
                                        continue
                                elif repo_id == "JackHsieh/peS2o-humanities" and "s2_fields" in schema_names:
                                    if not any("Philosophy" in (v or ()) for v in pf.read_row_group(rg_i, columns=["s2_fields"]).column(0).to_pylist()):
                                        continue
                                elif repo_id == "Locutusque/UltraTextbooks-2.0" and "source" in schema_names:
                                    if not any(any(k in str(v or "").lower() for k in ULTRA_TEXTBOOK_SOURCES) for v in pf.read_row_group(rg_i, columns=["source"]).column(0).to_pylist()):
                                        continue
                                elif repo_id == "open-thoughts/OpenThoughts3-1.2M" and "domain" in schema_names:
                                    if not any(str(v or "").strip().lower() == "science" for v in pf.read_row_group(rg_i, columns=["domain"]).column(0).to_pylist()):
                                        continue
                                pq_bs = 16 if repo_id == "HuggingFaceTB/openstax_paragraphs" else (512 if repo_id == "nvidia/OpenScienceReasoning-2" else 2048)
                                for rb in pf.iter_batches(batch_size=pq_bs, row_groups=[rg_i], columns=cols):
                                    if repo_id in ("PleIAs/Telco-Common-Corpus", "open-thoughts/OpenThoughts-114k"):
                                        if repo_id == "PleIAs/Telco-Common-Corpus":
                                            keep_idx = [
                                                i for i, (c_v, t_v) in enumerate(zip(rb.column("collection").to_pylist(), rb.column("text").to_pylist()))
                                                if c_v == "IETF-RFCs" and t_v
                                            ]
                                        else:
                                            doms = rb.column("domain").to_pylist() if "domain" in cols else [""] * rb.num_rows
                                            prbs = rb.column("problem").to_pylist()
                                            rsns = rb.column("deepseek_reasoning").to_pylist() if "deepseek_reasoning" in cols else [""] * rb.num_rows
                                            sols = rb.column("deepseek_solution").to_pylist() if "deepseek_solution" in cols else [""] * rb.num_rows
                                            keep_idx = [
                                                i for i, (d_v, p_v, r_v, s_v) in enumerate(zip(doms, prbs, rsns, sols))
                                                if str(d_v or "").strip().lower() not in ("math", "code") and p_v and (r_v or s_v)
                                            ]
                                        if not keep_idx:
                                            continue
                                        out_rb = rb.take(keep_idx)
                                    elif repo_id == "yoonholee/olympiad-books-open-source":
                                        out_texts, out_bks = [], []
                                        bks = rb.column("book_key").to_pylist() if "book_key" in cols else [""] * rb.num_rows
                                        for t_v, bk_v in zip(rb.column("text").to_pylist(), bks):
                                            if bk_v not in ("napkin", "openlogic") or not t_v:
                                                continue
                                            raw_t = BAD_CHARS_RE.sub("", str(t_v).replace("\x0c", "\n")).strip()
                                            if not raw_t or "ko-fi.com" in raw_t.lower():
                                                continue
                                            dedup_p, seen_p = [], set()
                                            for para in raw_t.split("\n\n"):
                                                ps = para.strip()
                                                if not ps:
                                                    continue
                                                if len(ps) >= 80:
                                                    if ps in seen_p:
                                                        continue
                                                    seen_p.add(ps)
                                                dedup_p.append(ps)
                                            clean_t = "\n\n".join(dedup_p)
                                            if not clean_t:
                                                continue
                                            h_key = hashlib.blake2b(clean_t.encode("utf-8"), digest_size=16).digest()
                                            if h_key in seen_olympiad:
                                                continue
                                            seen_olympiad.add(h_key)
                                            out_texts.append(clean_t)
                                            out_bks.append(str(bk_v))
                                        if not out_texts:
                                            continue
                                        out_rb = pa.RecordBatch.from_arrays(
                                            [pa.array(out_texts, type=pa.string()), pa.array(out_bks, type=pa.string())],
                                            schema=out_schema,
                                        )
                                    else:
                                        out_texts = []
                                        if repo_id == "JackHsieh/peS2o-humanities":
                                            flds = rb.column("s2_fields").to_pylist() if "s2_fields" in cols else [["Philosophy"]] * rb.num_rows
                                            keep_i = [i for i, f_v in enumerate(flds) if "Philosophy" in (f_v or ())]
                                            if keep_i:
                                                for t_v in rb.take(keep_i).column("text").to_pylist():
                                                    if not t_v:
                                                        continue
                                                    t_s = BAD_CHARS_RE.sub("", str(t_v).replace("\x0c", "\n")).strip()
                                                    if len(t_s) < 4096:
                                                        continue
                                                    smp = t_s[:8192]
                                                    toks = smp.split()
                                                    if (
                                                        sum(ord(ch) < 128 for ch in smp) / len(smp) < 0.96
                                                        or sum(sw in smp.lower() for sw in EN_STOPWORDS) < 4
                                                        or len(toks) < 200
                                                        or sum(any(ch.isalpha() for ch in w) for w in toks) / len(toks) < 0.68
                                                    ):
                                                        continue
                                                    out_texts.append(t_s)
                                        elif repo_id == "HuggingFaceTB/finemath":
                                            txts = rb.column("text").to_pylist()
                                            urls = rb.column("url").to_pylist() if "url" in cols else [""] * rb.num_rows
                                            scrs = rb.column("int_score").to_pylist() if "int_score" in cols else [4] * rb.num_rows
                                            tkcs = rb.column("token_count").to_pylist() if "token_count" in cols else [1024] * rb.num_rows
                                            lngs = rb.column("language").to_pylist() if "language" in cols else ["en"] * rb.num_rows
                                            lscs = rb.column("language_score").to_pylist() if "language_score" in cols else [1.0] * rb.num_rows
                                            for t_v, u_v, sc_v, tk_v, lg_v, ls_v in zip(txts, urls, scrs, tkcs, lngs, lscs):
                                                if (
                                                    not t_v
                                                    or (sc_v is not None and int(sc_v) < 4)
                                                    or (lg_v and str(lg_v).strip().lower() != "en")
                                                    or (ls_v is not None and float(ls_v) < 0.88)
                                                    or (tk_v is not None and not (256 <= int(tk_v) <= 16384))
                                                ):
                                                    continue
                                                u_low = str(u_v or "").lower()
                                                if any(dom in u_low for dom in FINEMATH_SKIP_DOMAINS):
                                                    continue
                                                t_s = BAD_CHARS_RE.sub("", str(t_v).replace("\x0c", "\n")).strip()
                                                smp = t_s[:8192]
                                                if len(t_s) < 1024 or sum(ord(ch) < 128 for ch in smp) / len(smp) < 0.95:
                                                    continue
                                                out_texts.append(t_s)
                                        elif repo_id == "HuggingFaceTB/cosmopedia":
                                            txts = rb.column("text").to_pylist()
                                            prms = rb.column("prompt").to_pylist() if "prompt" in cols else [""] * rb.num_rows
                                            fmts = rb.column("format").to_pylist() if "format" in cols else [""] * rb.num_rows
                                            auds = rb.column("audience").to_pylist() if "audience" in cols else [""] * rb.num_rows
                                            for t_v, pr_v, fm_v, au_v in zip(txts, prms, fmts, auds):
                                                if not t_v:
                                                    continue
                                                fm_low = str(fm_v or "").strip().lower()
                                                au_low = str(au_v or "").strip().lower()
                                                pr_low = (str(pr_v or "") + " " + str(t_v)[:240]).lower()
                                                if (
                                                    any(b in fm_low for b in COSMO_BAD_FORMATS)
                                                    or any(b in au_low for b in COSMO_BAD_AUDIENCES)
                                                    or any(b in pr_low for b in COSMO_BAD_TOPICS)
                                                ):
                                                    continue
                                                t_s = BAD_CHARS_RE.sub("", str(t_v).replace("\x0c", "\n")).strip()
                                                if len(t_s) >= 1500:
                                                    out_texts.append(t_s)
                                        elif repo_id == "HuggingFaceTB/dclm-edu":
                                            txts = rb.column("text").to_pylist()
                                            sc_col = "edu_score" if "edu_score" in cols else ("score" if "score" in cols else ("int_score" if "int_score" in cols else None))
                                            scrs = rb.column(sc_col).to_pylist() if sc_col else [4.0] * rb.num_rows
                                            for t_v, sc_v in zip(txts, scrs):
                                                if not t_v or (sc_v is not None and float(sc_v) < 4.0):
                                                    continue
                                                t_s = BAD_CHARS_RE.sub("", str(t_v).replace("\x0c", "\n")).strip()
                                                if not (1500 <= len(t_s) <= 24000) or "```" in t_s:
                                                    continue
                                                smp = t_s[:8192]
                                                toks = smp.split()
                                                if (
                                                    sum(ord(ch) < 128 for ch in smp) / len(smp) < 0.96
                                                    or sum(sw in smp.lower() for sw in EN_STOPWORDS) < 4
                                                    or len(toks) < 200
                                                    or sum(any(ch.isalpha() for ch in w) for w in toks) / len(toks) < 0.72
                                                ):
                                                    continue
                                                out_texts.append(t_s)
                                        elif repo_id == "HuggingFaceTB/openstax_paragraphs":
                                            btls = rb.column("book_title").to_pylist() if "book_title" in cols else [""] * rb.num_rows
                                            lngs = rb.column("language").to_pylist() if "language" in cols else ["en"] * rb.num_rows
                                            chps = rb.column("chapters").to_pylist() if "chapters" in cols else [[] for _ in range(rb.num_rows)]
                                            for bt_v, lg_v, ch_list in zip(btls, lngs, chps):
                                                bt_s = BAD_CHARS_RE.sub("", str(bt_v or "")).strip()
                                                if (lg_v and str(lg_v).strip().lower() != "en") or any(b in bt_s.lower() for b in COSMO_BAD_TOPICS):
                                                    continue
                                                for ch_obj in (ch_list or ()):
                                                    if not isinstance(ch_obj, dict):
                                                        continue
                                                    ch_title = BAD_CHARS_RE.sub("", str(ch_obj.get("title") or "")).strip()
                                                    if any(sk in ch_title.lower() for sk in OPENSTAX_SKIP_SECTIONS):
                                                        continue
                                                    sec_blocks = []
                                                    if ch_obj.get("abstract"):
                                                        sec_blocks.append(BAD_CHARS_RE.sub("", str(ch_obj["abstract"])).strip())
                                                    for sec_obj in (ch_obj.get("sections") or ()):
                                                        if not isinstance(sec_obj, dict):
                                                            continue
                                                        p_txt = BAD_CHARS_RE.sub("", str(sec_obj.get("paragraph") or "")).strip()
                                                        if not p_txt:
                                                            continue
                                                        s_title = BAD_CHARS_RE.sub("", str(sec_obj.get("title") or "")).strip()
                                                        sec_blocks.append(f"## {s_title}\n{p_txt}" if s_title else p_txt)
                                                    body_s = "\n\n".join(b for b in sec_blocks if b)
                                                    if len(body_s) >= 1200:
                                                        hdr = f"# {bt_s} — {ch_title}" if (bt_s and ch_title) else (f"# {bt_s}" if bt_s else "")
                                                        out_texts.append(f"{hdr}\n\n{body_s}".strip())
                                        elif repo_id == "Locutusque/UltraTextbooks-2.0":
                                            txts = rb.column("text").to_pylist()
                                            srcs = rb.column("source").to_pylist() if "source" in cols else [""] * rb.num_rows
                                            for t_v, src_v in zip(txts, srcs):
                                                if not t_v or not any(k in str(src_v or "").lower() for k in ULTRA_TEXTBOOK_SOURCES):
                                                    continue
                                                t_s = BAD_CHARS_RE.sub("", str(t_v).replace("\x0c", "\n")).strip()
                                                smp = t_s[:8192]
                                                if len(t_s) >= 1500 and sum(ord(ch) < 128 for ch in smp) / len(smp) >= 0.95:
                                                    out_texts.append(t_s)
                                        elif repo_id in ("nvidia/Nemotron-Pretraining-Specialized-v1.1", "nvidia/Nemotron-Pretraining-Specialized-v1"):
                                            for t_v in rb.column("text").to_pylist():
                                                if not t_v:
                                                    continue
                                                t_s = BAD_CHARS_RE.sub("", str(t_v).replace("\x0c", "\n")).strip()
                                                t_s = t_s.replace("<|begin_of_thought|>", "<think>").replace("<|end_of_thought|>", "</think>")
                                                if ("<think>" in t_s) != ("</think>" in t_s):
                                                    continue
                                                if "<think>" in t_s and (t_s.find("<think>") > t_s.find("</think>") or not t_s.split("</think>", 1)[1].strip()):
                                                    continue
                                                smp = t_s[:8192]
                                                low_smp = " " + smp.lower().replace("\n", " ") + " "
                                                if (
                                                    320 <= len(t_s) <= 16000
                                                    and sum(ord(ch) < 128 for ch in smp) / len(smp) >= 0.85
                                                    and sum(sw in low_smp for sw in EN_STOPWORDS) >= 2
                                                ):
                                                    out_texts.append(t_s)
                                        elif repo_id == "nvidia/OpenCodeInstruct":
                                            inps = rb.column("input").to_pylist() if "input" in cols else [""] * rb.num_rows
                                            outs = rb.column("output").to_pylist() if "output" in cols else [""] * rb.num_rows
                                            ts_list = rb.column("average_test_score").to_pylist() if "average_test_score" in cols else ["1.0"] * rb.num_rows
                                            for q_v, a_v, ts_v in zip(inps, outs, ts_list):
                                                if not q_v or not a_v:
                                                    continue
                                                try:
                                                    if ts_v is not None and float(str(ts_v).strip()) < 0.999:
                                                        continue
                                                except ValueError:
                                                    continue
                                                q_s = BAD_CHARS_RE.sub("", str(q_v)).strip()
                                                a_s = BAD_CHARS_RE.sub("", str(a_v)).strip()
                                                full_s = f"Problem:\n{q_s}\n\nSolution:\n{a_s}"
                                                if 400 <= len(full_s) <= 16000 and sum(ord(ch) < 128 for ch in full_s[:8192]) / len(full_s[:8192]) >= 0.95:
                                                    out_texts.append(full_s)
                                        elif repo_id in ("open-r1/Mixture-of-Thoughts", "open-thoughts/OpenThoughts3-1.2M", "nvidia/OpenScienceReasoning-2"):
                                            qa_pairs = []
                                            if repo_id == "open-r1/Mixture-of-Thoughts":
                                                for m_list in (rb.column("messages").to_pylist() if "messages" in cols else []):
                                                    if not isinstance(m_list, list):
                                                        continue
                                                    u_msg, a_msg = "", ""
                                                    for m in m_list:
                                                        if isinstance(m, dict):
                                                            rl = str(m.get("role") or "").lower()
                                                            if rl == "user" and not u_msg:
                                                                u_msg = str(m.get("content") or "")
                                                            elif rl == "assistant" and not a_msg:
                                                                a_msg = str(m.get("content") or "")
                                                    qa_pairs.append((u_msg, a_msg))
                                            elif repo_id == "open-thoughts/OpenThoughts3-1.2M":
                                                doms = rb.column("domain").to_pylist() if "domain" in cols else ["science"] * rb.num_rows
                                                convs = rb.column("conversations").to_pylist() if "conversations" in cols else [[] for _ in range(rb.num_rows)]
                                                for d_v, c_list in zip(doms, convs):
                                                    if str(d_v or "").strip().lower() != "science" or not isinstance(c_list, list):
                                                        continue
                                                    u_msg, a_msg = "", ""
                                                    for m in c_list:
                                                        if isinstance(m, dict):
                                                            fr = str(m.get("from") or m.get("role") or "").lower()
                                                            val = str(m.get("value") or m.get("content") or "")
                                                            if fr in ("human", "user") and not u_msg:
                                                                u_msg = val
                                                            elif fr in ("gpt", "assistant") and not a_msg:
                                                                a_msg = val
                                                    qa_pairs.append((u_msg, a_msg))
                                            else:
                                                q_col = next((c for c in ("input", "question", "problem") if c in cols), None)
                                                a_col = next((c for c in ("output", "generated_solution", "r1_generation", "solution") if c in cols), None)
                                                if q_col and a_col:
                                                    qa_pairs = list(zip(rb.column(q_col).to_pylist(), rb.column(a_col).to_pylist()))
                                            for q_v, a_v in qa_pairs:
                                                if not q_v or not a_v:
                                                    continue
                                                q_s = OSR2_SHELL_RE.sub("", BAD_CHARS_RE.sub("", str(q_v).replace("\x0c", "\n"))).strip()
                                                a_s = BAD_CHARS_RE.sub("", str(a_v).replace("\x0c", "\n")).strip()
                                                a_s = a_s.replace("<|begin_of_thought|>", "<think>").replace("<|end_of_thought|>", "</think>")
                                                if "</think>" in a_s and "<think>" not in a_s:
                                                    a_s = "<think>\n" + a_s
                                                if "<think>" in a_s and ("</think>" not in a_s or a_s.find("<think>") > a_s.find("</think>") or not a_s.split("</think>", 1)[1].strip()):
                                                    continue
                                                full_s = f"Problem:\n{q_s}\n\n{a_s}"
                                                smp = full_s[:8192]
                                                if 600 <= len(full_s) <= 16000 and sum(ord(ch) < 128 for ch in smp) / len(smp) >= 0.94:
                                                    out_texts.append(full_s)
                                        else:
                                            ttls = rb.column("title").to_pylist() if "title" in cols else [""] * rb.num_rows
                                            lngs = rb.column("in_language").to_pylist() if "in_language" in cols else ["en"] * rb.num_rows
                                            keep_i = [
                                                i for i, (ttl_v, lg_v) in enumerate(zip(ttls, lngs))
                                                if (not lg_v or str(lg_v).strip().lower() == "en")
                                                and re.sub(r"[\s_]+", " ", str(ttl_v or "").strip()).lower() in WIKI_CORE_TITLES
                                            ]
                                            if keep_i:
                                                for t_v in rb.take(keep_i).column("text").to_pylist():
                                                    if not t_v:
                                                        continue
                                                    t_s = str(t_v).replace("\x0c", "\n")
                                                    tail_m = WIKI_TAIL_RE.search(t_s)
                                                    if tail_m:
                                                        t_s = t_s[:tail_m.start()]
                                                    t_s = BAD_CHARS_RE.sub("", t_s).strip()
                                                    if len(t_s) > 12000:
                                                        cut = t_s.rfind("\n\n", 6000, 12000)
                                                        if cut == -1:
                                                            cut = t_s.rfind("\n", 6000, 12000)
                                                        if cut == -1:
                                                            cut = t_s.rfind(". ", 6000, 12000)
                                                            if cut != -1:
                                                                cut += 1
                                                        t_s = t_s[:cut if cut != -1 else 12000].strip()
                                                    if len(t_s) >= 1200:
                                                        out_texts.append(t_s)
                                        if not out_texts:
                                            continue
                                        out_rb = pa.RecordBatch.from_arrays([pa.array(out_texts, type=pa.string())], schema=out_schema)
                                    if writer is None:
                                        writer = pq.ParquetWriter(filt_tmp, out_schema, compression="zstd")
                                    writer.write_batch(out_rb)
                                    kept_cnt += out_rb.num_rows
                            if writer is None and keep_empty:
                                writer = pq.ParquetWriter(filt_tmp, out_schema, compression="zstd")
                        finally:
                            if writer is not None:
                                writer.close()
                    else:
                        with (
                            gzip.open(part_path, "rb") if is_gz else part_path.open("rb")
                        ) as in_f, (
                            gzip.open(filt_tmp, "wb", compresslevel=6) if is_gz else filt_tmp.open("wb")
                        ) as out_f:
                            seen_openstax_paras: set[bytes] = set()
                            for raw_line in in_f:
                                raw_line = raw_line.strip()
                                if not raw_line:
                                    continue
                                total_cnt += 1
                                if repo_id == "common-pile/doab_filtered" and len(raw_line) < 4096:
                                    continue
                                if repo_id == "common-pile/pubmed_filtered" and len(raw_line) < 12000:
                                    continue
                                if repo_id in ("common-pile/uk_hansard_filtered", "common-pile/regulations_filtered") and len(raw_line) < 16384:
                                    continue
                                if repo_id == "common-pile/caselaw_access_project_filtered" and len(raw_line) < 32768:
                                    continue
                                if repo_id == "common-pile/stackv2_edu_filtered" and b'"int_score"' in raw_line and not any(
                                    tag in raw_line for tag in (b'"int_score":3', b'"int_score":4', b'"int_score":5', b'"int_score": 3', b'"int_score": 4', b'"int_score": 5')
                                ):
                                    continue
                                if repo_id == "common-pile/stackexchange_filtered" and (
                                    len(raw_line) < 1500 or not any(d in raw_line for d in STEM_SE_BYTES)
                                ):
                                    continue
                                obj = json.loads(raw_line)
                                if repo_id == "HuggingFaceTB/openstax_paragraphs":
                                    bt_s = BAD_CHARS_RE.sub("", str(obj.get("book_title") or "")).strip()
                                    lg_s = str(obj.get("language") or "en").strip().lower()
                                    if (lg_s and lg_s != "en") or any(b in bt_s.lower() for b in COSMO_BAD_TOPICS):
                                        continue
                                    ch_queue = list(obj.get("chapters") or ())
                                    q_idx = 0
                                    while q_idx < len(ch_queue):
                                        ch_obj = ch_queue[q_idx]
                                        q_idx += 1
                                        if not isinstance(ch_obj, dict):
                                            continue
                                        ch_title = BAD_CHARS_RE.sub("", str(ch_obj.get("title") or "")).strip()
                                        if any(sk in ch_title.lower() for sk in OPENSTAX_SKIP_SECTIONS):
                                            continue
                                        if ch_obj.get("chapters"):
                                            ch_queue.extend(ch_obj["chapters"])
                                        if not ch_obj.get("sections"):
                                            continue
                                        sec_blocks, ch_hashes = [], []
                                        dup_paras = 0
                                        abs_raw = ch_obj.get("abstract")
                                        if abs_raw and str(abs_raw).strip().lower() != "none":
                                            abs_s = OPENSTAX_BOILER_RE.sub("", BAD_CHARS_RE.sub("", str(abs_raw))).strip()
                                            if abs_s:
                                                sec_blocks.append(abs_s)
                                        for sec_obj in (ch_obj.get("sections") or ()):
                                            if not isinstance(sec_obj, dict):
                                                continue
                                            s_title = BAD_CHARS_RE.sub("", str(sec_obj.get("title") or "")).strip()
                                            if any(sk in s_title.lower() for sk in OPENSTAX_SKIP_SECTIONS):
                                                continue
                                            p_raw = sec_obj.get("paragraph")
                                            if not p_raw or str(p_raw).strip().lower() == "none":
                                                continue
                                            p_txt = OPENSTAX_BOILER_RE.sub("", BAD_CHARS_RE.sub("", str(p_raw))).strip()
                                            if not p_txt:
                                                continue
                                            if len(p_txt) >= 120:
                                                ph = hashlib.blake2b(" ".join(p_txt.lower().split()).encode("utf-8"), digest_size=8).digest()
                                                ch_hashes.append(ph)
                                                if ph in seen_openstax_paras:
                                                    dup_paras += 1
                                            sec_blocks.append(f"## {s_title}\n{p_txt}" if s_title else p_txt)
                                        if ch_hashes and (dup_paras / len(ch_hashes)) >= 0.40:
                                            continue
                                        body_s = "\n\n".join(b for b in sec_blocks if b)
                                        smp = body_s[:8192]
                                        toks = smp.split()
                                        low_smp = " " + smp.lower().replace("\n", " ") + " "
                                        if (
                                            len(body_s) >= 1200
                                            and len(toks) >= 120
                                            and sum(any(ch.isalpha() for ch in w) for w in toks) / len(toks) >= 0.65
                                            and sum(sw in low_smp for sw in EN_STOPWORDS) >= 2
                                        ):
                                            seen_openstax_paras.update(ch_hashes)
                                            hdr = f"# {bt_s} — {ch_title}" if (bt_s and ch_title) else (f"# {bt_s}" if bt_s else "")
                                            ch_text = f"{hdr}\n\n{body_s}".strip()
                                            out_f.write((json.dumps({"text": ch_text}, ensure_ascii=False) + "\n").encode("utf-8"))
                                            kept_cnt += 1
                                    continue
                                text = obj.get("text")
                                if not isinstance(text, str) or not text:
                                    continue
                                meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
                                text = BAD_CHARS_RE.sub("", text.replace("\x0c", "\n")).strip()
                                if not text:
                                    continue
                                if repo_id == "common-pile/doab_filtered":
                                    lang = str(meta.get("language") or "en").strip().lower()
                                    if not lang.startswith("en") or len(text) < 4096:
                                        continue
                                    smp = text[:16384]
                                    toks = smp.split()
                                    if (
                                        sum(ord(ch) < 128 for ch in smp) / len(smp) < 0.94
                                        or len(toks) < 200
                                        or sum(any(ch.isalpha() for ch in w) for w in toks) / len(toks) < 0.68
                                        or len({tuple(toks[i:i + 5]) for i in range(len(toks) - 4)}) / max(1, len(toks) - 4) < 0.78
                                    ):
                                        continue
                                elif repo_id == "common-pile/pubmed_filtered":
                                    lang = str(meta.get("language") or "en").strip().lower()
                                    if not lang.startswith("en") or len(text) < 12000:
                                        continue
                                    head_low = text[:3000].lower()
                                    if any(
                                        bad in head_low
                                        for bad in ("case report", "a case of ", "patient was admitted", "study protocol", "corrigendum", "retraction", "erratum")
                                    ):
                                        continue
                                    text_low = text.lower()
                                    has_method = any(
                                        k in text_low
                                        for k in ("materials and methods", "experimental procedures", "\n# methods", "\n## methods", "\n### methods", "methodology")
                                    )
                                    has_mech = any(
                                        k in text_low
                                        for k in ("\n# results", "\n## results", "\n### results", "mechanism", "pathway", "hypothesis")
                                    )
                                    if not (has_method and has_mech):
                                        continue
                                elif repo_id == "common-pile/uk_hansard_filtered":
                                    lang = str(meta.get("language") or "en").strip().lower()
                                    if not lang.startswith("en") or len(text) < 16384:
                                        continue
                                elif repo_id == "common-pile/regulations_filtered":
                                    if len(text) < 16384:
                                        continue
                                    smp = text[:16384]
                                    toks = smp.split()
                                    if (
                                        sum(ord(ch) < 128 for ch in smp) / len(smp) < 0.94
                                        or len(toks) < 200
                                        or sum(any(ch.isalpha() for ch in w) for w in toks) / len(toks) < 0.68
                                        or len({tuple(toks[i:i + 5]) for i in range(len(toks) - 4)}) / max(1, len(toks) - 4) < 0.78
                                    ):
                                        continue
                                elif repo_id == "common-pile/caselaw_access_project_filtered":
                                    if len(text) < 32768:
                                        continue
                                elif repo_id == "common-pile/stackv2_edu_filtered":
                                    score = obj.get("int_score")
                                    if score is not None and int(score) < 3:
                                        continue
                                    ext = str(meta.get("extension", "")).lstrip(".").lower()
                                    if ext and ext not in ("py", "c", "cpp", "cc", "cxx", "h", "hpp", "rs"):
                                        continue
                                    if sum(ord(ch) < 128 for ch in text) / len(text) < 0.96:
                                        continue
                                elif repo_id == "common-pile/stackexchange_filtered":
                                    site_str = str(meta.get("url") or obj.get("url") or meta).lower()
                                    if len(text) < 1500 or not any(dom in site_str for dom in STEM_SE_DOMAINS):
                                        continue
                                out_f.write((json.dumps({"text": text}, ensure_ascii=False) + "\n").encode("utf-8"))
                                kept_cnt += 1
                except Exception:
                    filt_tmp.unlink(missing_ok=True)
                    raise
                if kept_cnt > 0 or keep_empty:
                    filt_tmp.replace(dest_path)
                    kept_size = dest_path.stat().st_size
                else:
                    filt_tmp.unlink(missing_ok=True)
                    dest_path.unlink(missing_ok=True)
                    kept_size = 0
                sha_marker.write_text(f"{expected_sha256 or 'nohash'}:{kept_cnt}\n", encoding="utf-8")
                part_path.unlink(missing_ok=True)
                log(f"[完成(已过滤)] {rel_path}: 保留 {kept_cnt}/{total_cnt} 条, {format_size(final_size)} -> {format_size(kept_size)}")
                return rel_path, True, "downloaded"

            part_path.replace(dest_path)
            log(f"[完成] {rel_path} ({format_size(final_size)})")
            return rel_path, True, "downloaded"

        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                return rel_path, False, f"HTTP {e.code}: {e.reason}"
            wait = min(2**attempt, 30)
            log(f"[重试] {rel_path} 遇到 HTTP {e.code}，{wait}s 后重试 ({attempt}/{max_retries})")
            time.sleep(wait)
        except Exception as e:
            wait = min(2**attempt, 30)
            log(f"[重试] {rel_path} 出错 ({e})，{wait}s 后重试 ({attempt}/{max_retries})")
            time.sleep(wait)

    return rel_path, False, f"超过最大重试次数 ({max_retries})"


def main() -> None:
    parser = argparse.ArgumentParser(description="零依赖下载 Hugging Face 数据集目录")
    parser.add_argument("--repo", default=None, help="数据集仓库 ID（不传则默认下载完整预训练数据集）")
    parser.add_argument("--revision", default="main", help="分支或 commit")
    parser.add_argument("--subpath", default="", help="仓库内目标子目录")
    parser.add_argument("-o", "--output", default="../dataset", help="本地保存根目录")
    parser.add_argument("-w", "--workers", type=int, default=3, help="并发下载线程数（建议 2-4）")
    parser.add_argument("--retries", type=int, default=5, help="单文件最大重试次数")
    parser.add_argument("--timeout", type=int, default=60, help="网络超时秒数")
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        help="Hugging Face 端点（如使用镜像可设为 https://hf-mirror.com）",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN"),
        help="可选的 Hugging Face Access Token（也可通过环境变量 HF_TOKEN 传入）",
    )
    parser.add_argument("--no-verify", action="store_true", help="跳过 LFS 文件的 SHA-256 校验")
    args = parser.parse_args()

    # output_dir = Path(args.output).resolve()
    base_output = Path(args.output).expanduser().resolve()
    default_specs = [
        ("common-pile/project_gutenberg_filtered", "main", ""),
        ("common-pile/public_domain_review_filtered", "main", ""),
        ("abisee/cnn_dailymail", "main", "3.0.0"),
        ("HuggingFaceTB/dclm-edu", "main", "data"),
        ("common-pile/caselaw_access_project_filtered", "main", ""),
        ("common-pile/uk_hansard_filtered", "main", ""),
        ("incrediblecrab/us-crs-research-papers", "main", "data"),
        ("common-pile/regulations_filtered", "main", ""),
        ("common-pile/libretexts_filtered", "main", ""),
        ("HuggingFaceTB/openstax_paragraphs", "main", ""),
        ("Locutusque/UltraTextbooks-2.0", "main", ""),
        ("HuggingFaceTB/cosmopedia", "main", "data"),
        ("HuggingFaceTB/finemath", "main", "finemath-4plus"),
        ("yoonholee/olympiad-books-open-source", "main", "data"),
        ("avewright/proofwiki-math", "refs%2Fconvert%2Fparquet", "default/train"),
        ("common-pile/stackv2_edu_filtered", "main", ""),
        ("PleIAs/Telco-Common-Corpus", "refs%2Fconvert%2Fparquet", "default/train"),
        ("common-pile/python_enhancement_proposals_filtered", "main", ""),
        ("common-pile/arxiv_papers_filtered", "main", ""),
        ("common-pile/pubmed_filtered", "main", ""),
        ("AiresPucrs/stanford-encyclopedia-philosophy", "main", ""),
        ("JackHsieh/peS2o-humanities", "main", ""),
        ("nvidia/Nemotron-Pretraining-Specialized-v1.1", "main", ""),
        ("common-pile/stackexchange_filtered", "main", ""),
        ("HuggingFaceFW/finewiki", "main", "data/enwiki"),
        ("common-pile/doab_filtered", "main", ""),
        ("nvidia/OpenMathReasoning", "main", "data"),
        ("open-r1/Mixture-of-Thoughts", "main", ""),
        ("openai/gsm8k", "main", "socratic"),
        ("EleutherAI/hendrycks_math", "main", ""),
        ("nvidia/OpenCodeReasoning", "main", "split_0"),
        ("nvidia/OpenCodeInstruct", "main", ""),
        ("open-thoughts/OpenThoughts3-1.2M", "main", ""),
        ("open-thoughts/OpenThoughts-114k", "main", "metadata"),
        ("nvidia/OpenScienceReasoning-2", "main", ""),
        ("facebook/natural_reasoning", "main", ""),
        ("nvidia/Nemotron-Pretraining-Specialized-v1", "main", ""),
    ]
    if args.repo:
        repo_name = args.repo.split("/")[-1]
        out_dir = base_output if base_output.name == repo_name else (base_output / repo_name)
        targets = [(args.repo, urllib.parse.quote(args.revision, safe=""), args.subpath, out_dir)]
    else:
        targets = [
            (repo_id, rev, subpath, base_output / repo_id.split("/")[-1])
            for repo_id, rev, subpath in default_specs
        ]
    data_exts = (".parquet", ".json.gz", ".jsonl.gz", ".jsonl", ".ndjson", ".txt")
    all_failed: list[tuple[str, str]] = []

    for repo_id, rev, subpath, output_dir in targets:
        tree_url = f"{args.endpoint}/datasets/{repo_id}/tree/{rev}/{subpath}".rstrip("/")
        log(f"正在获取文件列表: {tree_url}")

        try:
            files = list_dataset_files(
                repo_id=repo_id,
                revision=rev,
                subpath=subpath,
                endpoint=args.endpoint,
                token=args.token,
                timeout=args.timeout,
            )
            files = [f for f in files if f["path"].lower().endswith(data_exts)]
            if not files and rev == "main":
                rev = "refs%2Fconvert%2Fparquet"
                files = list_dataset_files(
                    repo_id=repo_id,
                    revision=rev,
                    subpath="",
                    endpoint=args.endpoint,
                    token=args.token,
                    timeout=args.timeout,
                )
                files = [f for f in files if f["path"].lower().endswith(data_exts)]
            if repo_id in ("openai/gsm8k", "EleutherAI/hendrycks_math"):
                files = [f for f in files if not Path(f["path"]).name.lower().startswith("test-")]
            elif repo_id == "nvidia/OpenMathReasoning":
                files = [f for f in files if Path(f["path"]).name.lower().startswith(("cot-", "tir-"))]
            elif repo_id == "HuggingFaceTB/cosmopedia":
                files = [f for f in files if any(seg in f["path"] for seg in ("/stanford/", "/openstax/", "/auto_math_text/"))]
            elif repo_id == "HuggingFaceTB/dclm-edu":
                files = sorted(files, key=lambda x: x["path"])[:2]
            elif repo_id == "nvidia/Nemotron-Pretraining-Specialized-v1.1":
                fl_files = sorted([f for f in files if "Nemotron-Pretraining-Formal-Logic/" in f["path"]], key=lambda x: x["path"])
                cc_files = sorted([f for f in files if "Nemotron-Pretraining-Code-Concepts/" in f["path"]], key=lambda x: x["path"])[:2]
                ec_files = sorted([f for f in files if "Nemotron-Pretraining-Economics/" in f["path"]], key=lambda x: x["path"])[:1]
                files = fl_files + cc_files + ec_files
            elif repo_id == "nvidia/OpenCodeInstruct":
                files = sorted(files, key=lambda x: x["path"])[:4]
            elif repo_id == "open-r1/Mixture-of-Thoughts":
                files = [f for f in files if f["path"].startswith(("math/", "science/"))]
            elif repo_id == "nvidia/OpenScienceReasoning-2":
                files = sorted(files, key=lambda x: x["path"])[:4]
            elif repo_id == "nvidia/Nemotron-Pretraining-Specialized-v1":
                rqa_files = sorted([f for f in files if "Nemotron-Pretraining-RQA/" in f["path"]], key=lambda x: x["path"])[:2]
                inf_files = sorted([f for f in files if "Nemotron-Pretraining-InfiniByte-Reasoning/" in f["path"]], key=lambda x: x["path"])[:2]
                files = rqa_files + inf_files
        except Exception as e:
            log(f"获取文件列表失败 ({repo_id}): {e}")
            sys.exit(1)

        if not files:
            log(f"未找到任何数据文件 ({repo_id})，请检查仓库名或目录路径。")
            sys.exit(1)

        max(files, key=lambda x: x["path"])["is_last"] = True
        total_size = sum(f["size"] or 0 for f in files)
        log(f"[{repo_id}] 共发现 {len(files)} 个数据文件，总大小约 {format_size(total_size)}，保存目录: {output_dir}\n")

        if repo_id == "HuggingFaceFW/finewiki" and not WIKI_CORE_TITLES:
            output_dir.mkdir(parents=True, exist_ok=True)
            wiki_cache = output_dir / ".wiki_core_titles.json"
            if wiki_cache.exists():
                WIKI_CORE_TITLES.update(json.loads(wiki_cache.read_text(encoding="utf-8")))
            else:
                log("[finewiki] 正在构建中高频核心世界知识白名单 (Wikipedia Vital L5 + NeuML pageviews.sqlite)...")
                opener = urllib.request.build_opener(SafeRedirectHandler())
                vital_base = os.environ.get("WIKI_VITAL_BASE", "https://en.wikipedia.org/wiki/Wikipedia:Vital_articles/data").rstrip("/")
                raw_titles: set[str] = set()
                for vk in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["others"]:
                    v_url = f"{vital_base}/{vk}.json?action=raw"
                    for att in range(1, args.retries + 1):
                        try:
                            v_req = urllib.request.Request(
                                v_url,
                                headers={"User-Agent": "autograd-pretrain-downloader/1.0 (research)"},
                            )
                            with opener.open(v_req, timeout=args.timeout) as v_resp:
                                v_obj = json.loads(v_resp.read().decode("utf-8"))
                            if isinstance(v_obj, dict):
                                for tk in v_obj:
                                    raw_titles.add(re.sub(r"[\s_]+", " ", str(tk).strip()).lower())
                            break
                        except Exception as e:
                            if att == args.retries:
                                raise RuntimeError(f"拉取 Vital L5 ({vk}.json) 失败: {e}") from e
                            time.sleep(min(2**att, 15))
                pv_url = f"{args.endpoint.rstrip('/')}/datasets/NeuML/wikipedia-20240101/resolve/main/pageviews.sqlite"
                pv_tmp = output_dir / ".pageviews.sqlite.part"
                for att in range(1, args.retries + 1):
                    try:
                        pv_exist = pv_tmp.stat().st_size if pv_tmp.exists() else 0
                        pv_hdr = {"Range": f"bytes={pv_exist}-"} if pv_exist > 0 else {}
                        pv_req = urllib.request.Request(pv_url, headers=make_headers(args.token, pv_hdr))
                        try:
                            with opener.open(pv_req, timeout=args.timeout) as pv_resp:
                                pv_mode = "ab" if (pv_exist > 0 and pv_resp.status == 206) else "wb"
                                with pv_tmp.open(pv_mode) as pf_out:
                                    while pv_chunk := pv_resp.read(CHUNK_SIZE):
                                        pf_out.write(pv_chunk)
                        except urllib.error.HTTPError as he:
                            if he.code == 416 and pv_exist > 0:
                                pass
                            else:
                                raise
                        conn = sqlite3.connect(str(pv_tmp))
                        pv_titles: set[str] = set()
                        try:
                            cur = conn.cursor()
                            tbls = [
                                r[0] for r in cur.execute(
                                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                                ).fetchall()
                            ]
                            picked_sql = None
                            t_prio = {"title": 0, "page": 1, "article": 2, "name": 3}
                            n_prio = {"views": 0, "pageviews": 1, "count": 2, "total": 3, "percentile": 4, "score": 5}
                            for tb in tbls:
                                sample_rows = cur.execute(f'SELECT * FROM "{tb}" LIMIT 20').fetchall()
                                if not sample_rows:
                                    continue
                                col_names = [d[0] for d in cur.description]
                                str_cands, num_cands = [], []
                                for ci, cn in enumerate(col_names):
                                    cl = cn.lower()
                                    vals = [r[ci] for r in sample_rows if r[ci] is not None]
                                    if not vals:
                                        continue
                                    if all(isinstance(v, (int, float)) for v in vals):
                                        num_cands.append((n_prio.get(cl, 10 + ci), cn))
                                    elif any(isinstance(v, str) and any(ch.isalpha() for ch in v) for v in vals):
                                        if cl not in ("project", "domain", "lang", "language", "wiki", "wikiname"):
                                            str_cands.append((t_prio.get(cl, 10 + ci), cn))
                                if str_cands and num_cands:
                                    str_cands.sort()
                                    num_cands.sort()
                                    picked_sql = f'SELECT "{str_cands[0][1]}" FROM "{tb}" ORDER BY "{num_cands[0][1]}" DESC LIMIT 150000'
                                    break
                            if not picked_sql:
                                raise RuntimeError(f"无法识别 pageviews.sqlite 表结构: {tbls}")
                            for (raw_t,) in cur.execute(picked_sql):
                                if raw_t:
                                    uq_t = urllib.parse.unquote(str(raw_t))
                                    pv_titles.add(re.sub(r"[\s_]+", " ", uq_t.strip()).lower())
                        finally:
                            conn.close()
                        if len(pv_titles) < 50000:
                            raise RuntimeError(f"pageviews.sqlite 独立词条异常过少 ({len(pv_titles)} 条)")
                        raw_titles.update(pv_titles)
                        pv_tmp.unlink(missing_ok=True)
                        break
                    except Exception as e:
                        if isinstance(e, sqlite3.DatabaseError):
                            pv_tmp.unlink(missing_ok=True)
                        if att == args.retries:
                            raise RuntimeError(f"处理 pageviews.sqlite 失败: {e}") from e
                        time.sleep(min(2**att, 15))
                clean_titles = sorted(
                    nt for nt in raw_titles
                    if nt
                    and nt != "main page"
                    and not nt.startswith(WIKI_META_PREFIXES)
                    and not WIKI_TRIVIA_TITLE_RE.search(nt)
                )
                if len(clean_titles) < 30000:
                    raise RuntimeError(f"finewiki 核心白名单异常过少 ({len(clean_titles)} 条)，中止缓存")
                wiki_cache.write_text(json.dumps(clean_titles, ensure_ascii=False), encoding="utf-8")
                WIKI_CORE_TITLES.update(clean_titles)
            log(f"[finewiki] 核心实体与概念白名单就绪: 共 {len(WIKI_CORE_TITLES)} 个词条")

        failed: list[tuple[str, str]] = []
        start_time = time.monotonic()

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [
                    executor.submit(
                        download_one,
                        f,
                        repo_id,
                        rev,
                        args.endpoint,
                        output_dir,
                        args.token,
                        not args.no_verify,
                        args.retries,
                        args.timeout,
                    )
                    for f in files
                ]
                for fut in concurrent.futures.as_completed(futures):
                    rel_path, ok, detail = fut.result()
                    if not ok:
                        failed.append((f"{repo_id}/{rel_path}", detail))
        except KeyboardInterrupt:
            log("\n用户中断下载。未完成的文件已保留为 .part，重新运行脚本将自动断点续传。")
            sys.exit(130)

        elapsed = time.monotonic() - start_time
        log(f"\n[{repo_id}] 处理结束，耗时 {elapsed:.1f}s。成功: {len(files) - len(failed)}/{len(files)}\n")
        all_failed.extend(failed)

    if all_failed:
        log("以下文件下载失败（可直接重新运行脚本续传）：")
        for path, reason in all_failed:
            log(f"  - {path}: {reason}")
        sys.exit(1)


if __name__ == "__main__":
    main()