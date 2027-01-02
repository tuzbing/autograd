"""
Streaming multi-format text dataset loader for autograd pretraining.
Supports:
  1. Hugging Face split-prefixed Parquet (e.g. ~/Documents/datasets/p19/data/train-*.parquet)
  2. Unsplit Parquet shards (e.g. ~/.cache/nanochat/base_data_climbmix/shard_*.parquet)
  3. Local .jsonl / .ndjson and .txt files
  4. Weighted multi-dataset mixing via "path1:0.3,path2:0.7"
"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import gzip
import re

BAD_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f\ufffd\ue000-\uf8ff]+")
PAGEINDEX_RE = re.compile(r"\\\(\s*\\PageIndex\{[^}]*\}\s*\\\)|\\PageIndex\{[^}]*\}")
CRS_BOILERPLATE_RE = re.compile(
    r"(?im)^[ \t]*(?:Congressional Research Service(?:[ \t,]+\d+)?|https?://(?:crsreports\.|www\.)?congress\.gov\S*|CRS (?:Report|In Focus|Insight|Legal Sidebar) [A-Z0-9-]+.*)[ \t]*$"
)
CRS_DISCLAIMER_RE = re.compile(
    r"(?is)(?:\n[ \t]*Disclaimer\b[ \t:]*\n?)?(?:This\s+document\s+was\s+prepared\s+by\s+the\s+Congressional\s+Research\s+Service|CRS\s+Reports?,\s+as\s+a\s+work\s+of\s+the\s+United\s+States\s+Government|Any\s+CRS\s+Report\s+may\s+be\s+reproduced\s+and\s+distributed)\b.{0,1200}?use\s+copyrighted\s+material\.?"
)
OSR2_PROMPT_RE = re.compile(
    r"(?is)^(\s*Problem:\s*)Solve\s+the\s+following\s+problem\.\s*Make\s+sure\s+to\s+put\s+the\s+answer\s*\(and\s+only\s+answer\)\s*inside\s*\\boxed\{\}\.\s*"
)
PEP_COPYRIGHT_RE = re.compile(
    r"(?is)(?:^|\n)[ \t#*]*Copyright[ \t.:]*\n?(?:[=\-~`]{3,}[ \t]*\n)?\s*This\s+document\s+(?:is|has\s+been)\s+placed\s+in\s+the\s+public\s+domain(?:\s+or\s+under\s+the\s+CC0[\s\-]*1\.0[\s\-]*Universal\s+license,?\s+whichever\s+is\s+more\s+permissive)?\.?"
)
LIBRETEXTS_ALLOWED_DOMAINS = (
    "://math.libretexts.org",
    "://stats.libretexts.org",
    "://eng.libretexts.org",
    "://phys.libretexts.org",
    "://chem.libretexts.org",
    "://bio.libretexts.org",
    "://geo.libretexts.org",
    "://human.libretexts.org",
    "://socialsci.libretexts.org",
)
COSMO_BAD_TOPICS = (
    "workplace software", "google docs provides users with various menus",
    "microsoft word", "microsoft excel", "powerpoint",
)
TEXT_COLUMN_CANDIDATES = ("text", "article", "content", "markdown", "body", "code")
SUPPORTED_EXTS = (".parquet", ".json.gz", ".jsonl.gz", ".jsonl", ".ndjson", ".txt")
DEFAULT_DATASET_WEIGHTS = {
    "project_gutenberg_filtered": 0.16,
    "public_domain_review_filtered": 0.005,
    "cnn_dailymail": 0.06,
    "dclm-edu": 0.04,
    "caselaw_access_project_filtered": 0.04,
    "uk_hansard_filtered": 0.015,
    "us-crs-research-papers": 0.025,
    "regulations_filtered": 0.015,
    "libretexts_filtered": 0.14,
    "openstax_paragraphs": 0.04,
    "UltraTextbooks-2.0": 0.04,
    "cosmopedia": 0.06,
    "finemath": 0.10,
    "olympiad-books-open-source": 0.01,
    "proofwiki-math": 0.02,
    "stackv2_edu_filtered": 0.15,
    "Telco-Common-Corpus": 0.02,
    "python_enhancement_proposals_filtered": 0.005,
    "arxiv_papers_filtered": 0.06,
    "pubmed_filtered": 0.03,
    "stanford-encyclopedia-philosophy": 0.015,
    "peS2o-humanities": 0.025,
    "Nemotron-Pretraining-Specialized-v1.1": 0.045,
    "stackexchange_filtered": 0.03,
    "finewiki": 0.06,
    "doab_filtered": 0.03,
    "OpenMathReasoning": 0.08,
    "Mixture-of-Thoughts": 0.05,
    "gsm8k": 0.005,
    "hendrycks_math": 0.005,
    "OpenCodeReasoning": 0.05,
    "OpenCodeInstruct": 0.03,
    "OpenThoughts3-1.2M": 0.03,
    "OpenThoughts-114k": 0.02,
    "OpenScienceReasoning-2": 0.04,
    "natural_reasoning": 0.035,
    "Nemotron-Pretraining-Specialized-v1": 0.075,
}

ROW_SPLIT_DATASETS = {
    "dclm-edu",
    "libretexts_filtered",
    "openstax_paragraphs",
    "UltraTextbooks-2.0",
    "cosmopedia",
    "olympiad-books-open-source",
    "proofwiki-math",
    "stackv2_edu_filtered",
    "peS2o-humanities",
    "Nemotron-Pretraining-Specialized-v1.1",
    "finewiki",
    "OpenMathReasoning",
    "Mixture-of-Thoughts",
    "gsm8k",
    "hendrycks_math",
    "OpenThoughts3-1.2M",
    "OpenScienceReasoning-2",
    "natural_reasoning",
    "Nemotron-Pretraining-Specialized-v1",
}

def is_row_split_val(text):
    """按归一化题干/定理/文档字符串头部做确定性 1/32 验证集哈希切分，防止一题多解跨 train/val 泄漏。"""
    head = text[:4096]
    cut = len(head)
    for sep in ("\n\nSolution:\n", "\n\nProof:\n", "\n\nReasoning:\n", "\nAnswer:", "\nCorrect Answer:", "<think>"):
        pos = head.find(sep)
        if 12 <= pos < cut:
            cut = pos
    for q_tok in ('"""', "'''"):
        q1 = head.find(q_tok)
        if 0 <= q1 < cut:
            q2 = head.find(q_tok, q1 + 3)
            if q1 < q2 and (q2 + 3) < cut:
                cut = q2 + 3
    stem = " ".join(head[:cut].lower().split())[:1024]
    return (hashlib.blake2b(stem.encode("utf-8"), digest_size=1).digest()[0] & 31) == 0

def _discover_files(root_path):
    root = Path(root_path).expanduser().resolve()
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset path not found: {root}")

    files = sorted(
        p for p in root.rglob("*")
        if p.is_file()
        and p.name.lower().endswith(SUPPORTED_EXTS)
        and not p.name.endswith((".tmp", ".part"))
        and not p.name.startswith(".")
    )
    if not files:
        raise RuntimeError(f"No supported dataset files ({SUPPORTED_EXTS}) found under {root}")
    return files


def resolve_split_files(root_path, split):
    """
    Prefer explicit filename split prefixes (train / validation|val|dev / test).
    Fallback to nanochat convention (all-but-last = train, last = val) for unsplit shards.
    """
    root = Path(root_path).expanduser().resolve()
    files = _discover_files(root)
    if root.name in ROW_SPLIT_DATASETS:
        non_test = [p for p in files if not p.stem.lower().startswith(("test-", "test_", "test."))]
        return non_test or files

    def match_prefix(prefixes):
        matched = []
        for p in files:
            stem = p.stem.lower()
            # Match both "train-00000..." and "pg19-train-00000..."
            if any(
                stem == pref
                or stem.startswith((pref + "-", pref + "_", pref + "."))
                or f"-{pref}-" in stem
                or f"_{pref}_" in stem
                for pref in prefixes
            ):
                matched.append(p)
        return matched

    train_files = match_prefix(("train",))
    val_files = match_prefix(("validation", "val", "valid", "dev"))
    test_files = match_prefix(("test",))

    has_explicit_splits = bool(train_files and (val_files or test_files))
    if has_explicit_splits:
        if split == "train":
            if not train_files:
                raise RuntimeError(f"No train split files found in {root_path}")
            return train_files
        if split == "val":
            chosen = val_files or test_files
            if not chosen:
                raise RuntimeError(f"No validation/test split files found in {root_path}")
            return chosen
        if split == "test":
            if not test_files:
                raise RuntimeError(f"No test split files found in {root_path}")
            return test_files
        raise ValueError(f"Invalid split: {split!r}")

    # Fallback for unsplit shard directories like base_data_climbmix
    if len(files) < 2:
        return files
    if split == "train":
        return files[:-1]
    if split in ("val", "test"):
        return files[-1:]
    raise ValueError(f"Invalid split: {split!r}")


def _split_long_text(text, max_chars=32768):
    """Split book-length strings on paragraph/line boundaries to bound per-call RAM."""
    n = len(text)
    if n <= max_chars:
        return [text] if text else []

    chunks = []
    start = 0
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            cut = text.rfind("\n\n", start + max_chars // 2, end)
            if cut == -1:
                cut = text.rfind("\n", start + max_chars // 2, end)
            if cut == -1:
                cut = text.rfind(" ", start + max_chars // 2, end)
            if cut != -1 and cut > start:
                end = cut + 1
        chunk = text[start:end]
        if chunk:
            chunks.append(chunk)
        start = end
    return chunks

def _extract_record_text(obj, ds_name, preferred_col=None):
    txt = None
    if ds_name == "olympiad-books-open-source":
        if obj.get("book_key") not in ("napkin", "openlogic"):
            return None
        raw_t = str(obj.get("text") or "").strip()
        if not raw_t or "ko-fi.com" in raw_t.lower():
            return None
        dedup_paras = []
        seen_paras = set()
        for para in raw_t.split("\n\n"):
            p_strip = para.strip()
            if not p_strip:
                continue
            if len(p_strip) >= 80:
                if p_strip in seen_paras:
                    continue
                seen_paras.add(p_strip)
            dedup_paras.append(p_strip)
        txt = "\n\n".join(dedup_paras)
    elif ds_name == "proofwiki-math":
        prob, sol = obj.get("problem"), obj.get("solution")
        if not prob or not sol:
            return None
        title = obj.get("title") or ""
        txt = f"{title}\n\nTheorem:\n{prob}\n\nProof:\n{sol}".strip()
    elif ds_name == "Telco-Common-Corpus":
        txt = obj.get("text") if obj.get("collection") == "IETF-RFCs" else None
    elif ds_name == "libretexts_filtered":
        meta_s = str(obj.get("metadata") or "").lower()
        if ".libretexts.org" in meta_s and not any(d in meta_s for d in LIBRETEXTS_ALLOWED_DOMAINS):
            return None
        raw_t = obj.get("text")
        txt = PAGEINDEX_RE.sub("", str(raw_t)) if raw_t else None
    elif ds_name == "us-crs-research-papers":
        raw_t = obj.get("text")
        txt = CRS_DISCLAIMER_RE.sub("", CRS_BOILERPLATE_RE.sub("", str(raw_t))) if raw_t else None
    elif ds_name == "cosmopedia":
        raw_t = str(obj.get("text") or "")
        if not raw_t or any(b in raw_t[:280].lower() for b in COSMO_BAD_TOPICS):
            return None
        txt = raw_t
    elif ds_name == "stackv2_edu_filtered":
        score = obj.get("int_score")
        if score is not None and int(score) < 3:
            return None
        meta = obj.get("metadata")
        ext = str(meta.get("extension", "") if isinstance(meta, dict) else "").lstrip(".").lower()
        if ext and ext not in ("py", "c", "cpp", "cc", "cxx", "h", "hpp", "rs"):
            return None
        raw_t = str(obj.get("text") or "")
        if not raw_t or sum(ord(ch) < 128 for ch in raw_t) / len(raw_t) < 0.96:
            return None
        txt = raw_t
    elif ds_name == "caselaw_access_project_filtered":
        raw_t = obj.get("text")
        txt = raw_t if (raw_t and len(raw_t) >= 32768) else None
    elif ds_name == "gsm8k":
        q, a = obj.get("question"), obj.get("answer")
        txt = f"Question:\n{q}\n\nReasoning:\n{a}" if (q and a) else None
    elif ds_name == "hendrycks_math":
        p, s = obj.get("problem"), obj.get("solution")
        txt = f"Problem:\n{p}\n\nSolution:\n{s}" if (p and s) else None
    elif ds_name == "OpenMathReasoning":
        if str(obj.get("pass_rate_72b_tir") or "").strip() in ("0", "0.0"):
            return None
        p, s = obj.get("problem"), obj.get("generated_solution")
        txt = f"Problem:\n{p}\n\n{s}" if (p and s) else None
    elif ds_name == "OpenCodeReasoning":
        inp, out = obj.get("input"), obj.get("output")
        txt = f"Problem:\n{inp}\n\n{out}" if (inp and out) else None
    elif ds_name == "OpenThoughts-114k":
        if str(obj.get("domain") or "").strip().lower() in ("math", "code"):
            return None
        p = obj.get("problem")
        r = obj.get("deepseek_reasoning") or ""
        s = obj.get("deepseek_solution") or ""
        txt = f"Problem:\n{p}\n\nReasoning:\n{r}\n\nSolution:\n{s}".strip() if (p and (r or s)) else None
    elif ds_name == "natural_reasoning":
        q = obj.get("question")
        ref = str(obj.get("reference_answer") or "").strip()
        if not q or len(ref) < 32:
            return None
        resps = obj.get("responses")
        ans = resps[0].get("response") if (isinstance(resps, list) and resps and isinstance(resps[0], dict)) else None
        txt = f"Question:\n{q}\n\nReasoning:\n{ans or ref}"
    elif ds_name == "OpenScienceReasoning-2":
        raw_t = obj.get("text")
        txt = OSR2_PROMPT_RE.sub("Problem:\n", str(raw_t)) if raw_t else None
    elif ds_name == "python_enhancement_proposals_filtered":
        raw_t = obj.get("text")
        txt = PEP_COPYRIGHT_RE.sub("", str(raw_t)) if raw_t else None
    else:
        if preferred_col and obj.get(preferred_col):
            txt = str(obj[preferred_col])
        else:
            for c in TEXT_COLUMN_CANDIDATES:
                if obj.get(c):
                    txt = str(obj[c])
                    break

    if not txt:
        return None
    if "\x0c" in txt:
        txt = txt.replace("\x0c", "\n")
    txt = BAD_CHARS_RE.sub("", txt)
    if ("<think>" in txt) != ("</think>" in txt):
        return None
    if "<think>" in txt and (txt.find("<think>") > txt.find("</think>") or not txt.split("</think>", 1)[1].strip()):
        return None
    if ds_name in ("doab_filtered", "regulations_filtered"):
        min_len = 4096 if ds_name == "doab_filtered" else 16384
        if len(txt) < min_len:
            return None
        smp = txt[:16384]
        toks = smp.split()
        if (
            sum(ord(ch) < 128 for ch in smp) / len(smp) < 0.94
            or len(toks) < 200
            or sum(any(ch.isalpha() for ch in w) for w in toks) / len(toks) < 0.68
            or len({tuple(toks[i:i + 5]) for i in range(len(toks) - 4)}) / max(1, len(toks) - 4) < 0.78
        ):
            return None
    return txt if txt.strip() else None

def iter_document_pieces(
    data_dir,
    split,
    text_column=None,
    parquet_batch_size=16,
    max_chars_per_piece=32768,
    max_epochs=None,
    start_state=None,
):
    """
    Yields batches of (text_piece, is_doc_start) tuples plus progress state.
    Uses pyarrow iter_batches() so giant PG-19 row groups never blow up RAM.
    """
    root = Path(data_dir).expanduser().resolve()
    ds_name = root.name
    files = resolve_split_files(root, split)
    num_files = len(files)
    use_row_split = (ds_name in ROW_SPLIT_DATASETS) or (
        num_files == 1 and files == resolve_split_files(root, "val" if split == "train" else "train")
    )
    epoch = int(start_state["epoch"]) if start_state else 1
    start_pq = int(start_state["pq_idx"]) if start_state else 0
    start_rg = int(start_state["rg_idx"]) if start_state else 0

    def calc_progress(ep, f_idx, f_frac):
        ep_prog = (f_idx + f_frac) / num_files
        return ((ep - 1) + ep_prog) / max_epochs if max_epochs else ep_prog

    while max_epochs is None or epoch <= max_epochs:
        yielded_in_epoch = False
        kept_idx = 0
        for file_idx, filepath in enumerate(files):
            if start_state and epoch == start_state["epoch"] and file_idx < start_pq:
                continue
            suffix = filepath.suffix.lower()
            batch_idx = 0

            if suffix == ".parquet":
                pf = pq.ParquetFile(filepath)
                total_rows = max(1, pf.metadata.num_rows)
                rows_done = 0
                schema_names = set(pf.schema_arrow.names)
                wanted_cols = [
                    c for c in (
                        "text", "article", "content", "markdown", "body", "code",
                        "book_key", "title", "problem", "solution", "collection",
                        "question", "answer", "generated_solution", "pass_rate_72b_tir",
                        "input", "output", "deepseek_reasoning", "deepseek_solution", "domain",
                        "metadata", "responses", "reference_answer",
                    )
                    if c in schema_names
                ]
                if text_column and text_column in schema_names and text_column not in wanted_cols:
                    wanted_cols.append(text_column)
                if not wanted_cols:
                    raise KeyError(f"Could not find supported text columns in {filepath}: {pf.schema.names}")
                for rg_i in range(pf.num_row_groups):
                    rg_rows = pf.metadata.row_group(rg_i).num_rows
                    if ds_name == "Telco-Common-Corpus" and "collection" in schema_names:
                        if "IETF-RFCs" not in pf.read_row_group(rg_i, columns=["collection"]).column(0).to_pylist():
                            rows_done += rg_rows
                            batch_idx += (rg_rows + parquet_batch_size - 1) // parquet_batch_size
                            continue
                    elif ds_name == "olympiad-books-open-source" and "book_key" in schema_names:
                        if not any(v in ("napkin", "openlogic") for v in pf.read_row_group(rg_i, columns=["book_key"]).column(0).to_pylist()):
                            rows_done += rg_rows
                            batch_idx += (rg_rows + parquet_batch_size - 1) // parquet_batch_size
                            continue
                    elif ds_name == "OpenThoughts-114k" and "domain" in schema_names:
                        if not any(str(v or "").strip().lower() not in ("math", "code") for v in pf.read_row_group(rg_i, columns=["domain"]).column(0).to_pylist()):
                            rows_done += rg_rows
                            batch_idx += (rg_rows + parquet_batch_size - 1) // parquet_batch_size
                            continue
                    for record_batch in pf.iter_batches(batch_size=parquet_batch_size, row_groups=[rg_i], columns=wanted_cols):
                        rows_done += record_batch.num_rows
                        skip_resume = (
                            start_state and epoch == start_state["epoch"] and file_idx == start_pq and batch_idx <= start_rg
                        )
                        if ds_name == "Telco-Common-Corpus" and "collection" in record_batch.schema.names:
                            keep_rows = [i for i, v in enumerate(record_batch.column("collection").to_pylist()) if v == "IETF-RFCs"]
                            if not keep_rows:
                                batch_idx += 1
                                continue
                            record_batch = record_batch.take(keep_rows)
                        elif ds_name == "olympiad-books-open-source" and "book_key" in record_batch.schema.names:
                            keep_rows = [i for i, v in enumerate(record_batch.column("book_key").to_pylist()) if v in ("napkin", "openlogic")]
                            if not keep_rows:
                                batch_idx += 1
                                continue
                            record_batch = record_batch.take(keep_rows)
                        elif ds_name == "OpenThoughts-114k" and "domain" in record_batch.schema.names:
                            keep_rows = [i for i, v in enumerate(record_batch.column("domain").to_pylist()) if str(v or "").strip().lower() not in ("math", "code")]
                            if not keep_rows:
                                batch_idx += 1
                                continue
                            record_batch = record_batch.take(keep_rows)
                        pieces = []
                        for row_obj in record_batch.to_pylist():
                            text = _extract_record_text(row_obj, ds_name, text_column)
                            if not text:
                                continue
                            is_val_doc = is_row_split_val(str(text)) if use_row_split else False
                            take = (not use_row_split) or (is_val_doc if split in ("val", "test") else (not is_val_doc))
                            kept_idx += 1
                            if not take or skip_resume:
                                continue
                            sub_texts = _split_long_text(str(text), max_chars=max_chars_per_piece)
                            for idx, sub in enumerate(sub_texts):
                                pieces.append((sub, idx == 0))
                        if pieces:
                            yielded_in_epoch = True
                            yield pieces, {
                                "epoch": epoch,
                                "pq_idx": file_idx,
                                "rg_idx": batch_idx,
                                "progress": calc_progress(epoch, file_idx, rows_done / total_rows),
                            }
                        batch_idx += 1

            elif filepath.name.lower().endswith((".jsonl", ".ndjson", ".json.gz", ".jsonl.gz")):
                is_gz = filepath.name.lower().endswith(".gz")
                fsize = max(1, filepath.stat().st_size)
                pieces = []
                with (gzip.open(filepath, "rb") if is_gz else filepath.open("rb")) as f:
                    raw_f = f.fileobj if is_gz else f
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        if ds_name == "caselaw_access_project_filtered" and len(line) < 32768:
                            continue
                        if ds_name == "stackv2_edu_filtered" and b'"int_score"' in line and not any(
                            tag in line for tag in (b'"int_score":3', b'"int_score":4', b'"int_score":5', b'"int_score": 3', b'"int_score": 4', b'"int_score": 5')
                        ):
                            continue
                        obj = json.loads(line)
                        text = _extract_record_text(obj, ds_name, text_column)
                        if not text:
                            continue
                        is_val_doc = is_row_split_val(str(text)) if use_row_split else False
                        take = (not use_row_split) or (is_val_doc if split in ("val", "test") else (not is_val_doc))
                        kept_idx += 1
                        if not take:
                            continue
                        sub_texts = _split_long_text(str(text), max_chars=max_chars_per_piece)
                        for idx, sub in enumerate(sub_texts):
                            pieces.append((sub, idx == 0))
                        if len(pieces) >= (16 if split == "train" else 4):
                            if not (start_state and epoch == start_state["epoch"] and file_idx == start_pq and batch_idx <= start_rg):
                                yielded_in_epoch = True
                                yield pieces, {
                                    "epoch": epoch,
                                    "pq_idx": file_idx,
                                    "rg_idx": batch_idx,
                                    "progress": calc_progress(epoch, file_idx, min(1.0, raw_f.tell() / fsize)),
                                }
                            pieces = []
                            batch_idx += 1
                if pieces and not (start_state and epoch == start_state["epoch"] and file_idx == start_pq and batch_idx <= start_rg):
                    yielded_in_epoch = True
                    yield pieces, {
                        "epoch": epoch,
                        "pq_idx": file_idx,
                        "rg_idx": batch_idx,
                        "progress": calc_progress(epoch, file_idx, 1.0),
                    }

            elif suffix == ".txt":
                text = filepath.read_text(encoding="utf-8", errors="ignore")
                sub_texts = _split_long_text(text, max_chars=max_chars_per_piece)
                pieces = [(sub, idx == 0) for idx, sub in enumerate(sub_texts)]
                for start in range(0, len(pieces), parquet_batch_size):
                    yielded_in_epoch = True
                    yield pieces[start:start + parquet_batch_size], {
                        "epoch": epoch,
                        "pq_idx": file_idx,
                        "rg_idx": batch_idx,
                    }
                    batch_idx += 1

        if not yielded_in_epoch and not (start_state and epoch == start_state["epoch"] and (start_pq > 0 or start_rg > 0)):
            return
        epoch += 1

def parse_data_specs(spec_str):
    """
    Parse "path1:weight1,path2:weight2" or single "path1".
    """
    specs = []
    for raw in spec_str.split(","):
        item = raw.strip()
        if not item:
            continue
        if ":" in item:
            path_part, weight_part = item.rsplit(":", 1)
            try:
                weight = float(weight_part)
                specs.append((path_part.strip(), weight))
                continue
            except ValueError:
                pass
        p = Path(item).expanduser().resolve()
        if p.is_dir() and p.name not in DEFAULT_DATASET_WEIGHTS:
            subdirs = sorted(c for c in p.iterdir() if c.is_dir() and not c.name.startswith("."))
            if any(c.name in DEFAULT_DATASET_WEIGHTS for c in subdirs):
                for c in subdirs:
                    if c.name not in DEFAULT_DATASET_WEIGHTS:
                        continue
                    try:
                        _discover_files(c)
                    except RuntimeError:
                        continue
                    specs.append((str(c), DEFAULT_DATASET_WEIGHTS[c.name]))
                continue
        specs.append((item, 1.0))
    if not specs:
        raise ValueError("Empty --data-dir specification")
    total_w = sum(w for _, w in specs)
    return [(p, w / total_w) for p, w in specs]


def universal_bestfit_dataloader(
    data_spec,
    tokenizer,
    batch_size,
    sequence_len,
    split,
    text_column=None,
    tokenizer_threads=4,
    parquet_batch_size=16,
    buffer_size=256,
    seed=42,
    max_epochs=None,
    start_state=None,
):
    """
    Lossless long-document chunking + BOS-aligned best-fit packing:
      - Short docs (<= sequence_len + 1): identical to nanochat best-fit packing.
      - Long docs / books (PG-19): full-row windows are emitted losslessly without
        dropping 99% of the book, and leftover tails enter doc_buffer for best-fit packing.
    """
    row_capacity = sequence_len + 1
    parsed_specs = parse_data_specs(data_spec)
    num_sources = len(parsed_specs)
    saved_sources = start_state.get("sources") if isinstance(start_state, dict) else None
    sources = [
        iter_document_pieces(
            data_dir=path,
            split=split,
            text_column=text_column,
            parquet_batch_size=parquet_batch_size,
            max_epochs=max_epochs,
            start_state=(
                saved_sources[idx]
                if (saved_sources and idx < len(saved_sources))
                else (start_state if num_sources == 1 else None)
            ),
        )
        for idx, (path, _) in enumerate(parsed_specs)
    ]
    weights = np.array([w for _, w in parsed_specs], dtype=np.float64)
    rng = np.random.default_rng(seed if split == "train" else seed + 1)

    full_queues = [[] for _ in range(num_sources)]
    doc_buffers = [[] for _ in range(num_sources)]
    eof_flags = [False] * num_sources
    src_states = [
        (saved_sources[i].copy() if (saved_sources and i < len(saved_sources)) else {"epoch": 1, "pq_idx": 0, "rg_idx": 0, "progress": 0.0})
        for i in range(num_sources)
    ]
    max_progress = float(start_state.get("progress", 0.0)) if isinstance(start_state, dict) else 0.0
    row_buffer = np.empty((batch_size, row_capacity), dtype=np.int32)

    def refill(src_idx):
        nonlocal max_progress
        if eof_flags[src_idx]:
            return
        try:
            pieces, st = next(sources[src_idx])
            src_states[src_idx] = st
            max_progress = max(max_progress, float(st.get("progress", 0.0)))
        except StopIteration:
            eof_flags[src_idx] = True
            return
        texts = [t for t, _ in pieces]
        is_starts = [s for _, s in pieces]
        encoded_list = tokenizer.encode_batch(texts, num_threads=tokenizer_threads)

        fq = full_queues[src_idx]
        db = doc_buffers[src_idx]
        for tokens, is_start in zip(encoded_list, is_starts):
            if not tokens:
                continue
            seq = ([tokenizer.bos_id] + tokens) if is_start else tokens
            pos = 0
            n = len(seq)
            while n - pos >= row_capacity:
                fq.append(seq[pos:pos + row_capacity])
                pos += row_capacity
            if pos < n:
                db.append(seq[pos:])

    def pop_full_row(src_idx):
        fq = full_queues[src_idx]
        if split != "train":
            return fq.pop(0)
        idx = int(rng.integers(len(fq)))
        row = fq[idx]
        fq[idx] = fq[-1]
        fq.pop()
        return row

    eff_buf = buffer_size if split == "train" else min(buffer_size, 4)
    active_weights = weights.copy()
    last_src = 0
    while True:
        for row_idx in range(batch_size):
            while True:
                w_sum = float(active_weights.sum())
                if w_sum <= 0.0:
                    return
                probs = active_weights / w_sum
                src_idx = 0 if num_sources == 1 else int(rng.choice(num_sources, p=probs))
                fq = full_queues[src_idx]
                db = doc_buffers[src_idx]
                while not eof_flags[src_idx] and len(fq) < eff_buf and len(db) < eff_buf:
                    refill(src_idx)
                if fq or db:
                    break
                active_weights[src_idx] = 0.0
            last_src = src_idx
            if fq and (eof_flags[src_idx] or len(db) < eff_buf):
                row_buffer[row_idx, :] = pop_full_row(src_idx)
                continue

            position = 0
            while position < row_capacity:
                while not eof_flags[src_idx] and len(db) < eff_buf and not fq:
                    refill(src_idx)

                if position == 0 and fq:
                    row_buffer[row_idx, :] = pop_full_row(src_idx)
                    position = row_capacity
                    break

                if not db and fq:
                    db.append(pop_full_row(src_idx))

                if not db:
                    active_weights[src_idx] = 0.0
                    if float(active_weights.sum()) <= 0.0:
                        return
                    row_buffer[row_idx, position:] = tokenizer.bos_id
                    position = row_capacity
                    break

                remaining = row_capacity - position
                best_idx = -1
                best_len = 0
                for idx, tokens in enumerate(db):
                    tlen = len(tokens)
                    if best_len < tlen <= remaining:
                        best_idx = idx
                        best_len = tlen

                if best_idx >= 0:
                    tokens = db.pop(best_idx)
                    row_buffer[row_idx, position:position + best_len] = tokens
                    position += best_len
                else:
                    shortest_idx = min(range(len(db)), key=lambda i: len(db[i]))
                    tokens = db.pop(shortest_idx)
                    row_buffer[row_idx, position:position + remaining] = tokens[:remaining]
                    tail = tokens[remaining:]
                    if len(tail) >= 32:
                        db.append(tail)
                    position += remaining

        st_out = src_states[last_src].copy()
        st_out["progress"] = float(
            sum(weights[i] * (1.0 if eof_flags[i] else float(src_states[i].get("progress", 0.0))) for i in range(num_sources))
        )
        st_out["sources"] = [s.copy() for s in src_states]
        x = row_buffer[:, :-1].copy()
        y = row_buffer[:, 1:].copy()
        yield x, y, st_out
