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

PRINT_LOCK = threading.Lock()
CHUNK_SIZE = 1024 * 1024  # 1 MB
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
                        schema_names = set(pf.schema.names)
                        if repo_id == "PleIAs/Telco-Common-Corpus":
                            cols = [c for c in ("text", "collection") if c in schema_names]
                        else:
                            cols = [c for c in ("problem", "deepseek_reasoning", "deepseek_solution", "domain") if c in schema_names]
                        out_schema = pa.schema([pf.schema_arrow.field(c) for c in cols])
                        writer = None
                        try:
                            for rg_i in range(pf.num_row_groups):
                                if repo_id == "PleIAs/Telco-Common-Corpus" and "collection" in schema_names:
                                    if "IETF-RFCs" not in pf.read_row_group(rg_i, columns=["collection"]).column(0).to_pylist():
                                        continue
                                elif repo_id == "open-thoughts/OpenThoughts-114k" and "domain" in schema_names:
                                    if not any(str(v or "").strip().lower() not in ("math", "code") for v in pf.read_row_group(rg_i, columns=["domain"]).column(0).to_pylist()):
                                        continue
                                for rb in pf.iter_batches(batch_size=2048, row_groups=[rg_i], columns=cols):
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
                                    if writer is None:
                                        writer = pq.ParquetWriter(filt_tmp, out_schema, compression="zstd")
                                    writer.write_batch(rb.take(keep_idx))
                                    kept_cnt += len(keep_idx)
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
                                    tag in raw_line for tag in (b'"int_score":4', b'"int_score":5', b'"int_score": 4', b'"int_score": 5')
                                ):
                                    continue
                                if repo_id == "common-pile/stackexchange_filtered" and (
                                    len(raw_line) < 1500 or not any(d in raw_line for d in STEM_SE_BYTES)
                                ):
                                    continue
                                obj = json.loads(raw_line)
                                text = obj.get("text")
                                if not isinstance(text, str) or not text:
                                    continue
                                meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
                                if repo_id == "common-pile/doab_filtered":
                                    lang = str(meta.get("language") or "en").strip().lower()
                                    if not lang.startswith("en") or len(text) < 4096:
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
                                elif repo_id == "common-pile/caselaw_access_project_filtered":
                                    if len(text) < 32768:
                                        continue
                                elif repo_id == "common-pile/stackv2_edu_filtered":
                                    score = obj.get("int_score")
                                    if score is not None and int(score) < 4:
                                        continue
                                    ext = str(meta.get("extension", "")).lstrip(".").lower()
                                    if ext and ext not in ("py", "c", "cpp", "cc", "cxx", "h", "hpp", "rs"):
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
        ("abisee/cnn_dailymail", "main", "3.0.0"),
        ("yoonholee/olympiad-books-open-source", "main", "data"),
        ("avewright/proofwiki-math", "refs%2Fconvert%2Fparquet", "default/train"),
        ("malteos/philpapers-2023-10-28", "main", ""),
        ("AiresPucrs/stanford-encyclopedia-philosophy", "main", ""),
        ("common-pile/stackv2_edu_filtered", "main", ""),
        ("common-pile/python_enhancement_proposals_filtered", "main", ""),
        ("common-pile/libretexts_filtered", "main", ""),
        ("common-pile/public_domain_review_filtered", "main", ""),
        ("incrediblecrab/us-crs-research-papers", "main", "data"),
        ("common-pile/caselaw_access_project_filtered", "main", ""),
        ("common-pile/arxiv_papers_filtered", "main", ""),
        ("PleIAs/Telco-Common-Corpus", "refs%2Fconvert%2Fparquet", "default/train"),
        ("openai/gsm8k", "main", "socratic"),
        ("EleutherAI/hendrycks_math", "main", ""),
        ("nvidia/OpenMathReasoning", "main", "data"),
        ("nvidia/OpenCodeReasoning", "main", "split_0"),
        ("open-thoughts/OpenThoughts-114k", "main", "metadata"),
        ("facebook/natural_reasoning", "main", ""),
        ("allenai/dolmino-mix-1124", "main", "data/flan"),
        ("common-pile/doab_filtered", "main", ""),
        ("common-pile/pubmed_filtered", "main", ""),
        ("common-pile/uk_hansard_filtered", "main", ""),
        ("common-pile/regulations_filtered", "main", ""),
        ("common-pile/stackexchange_filtered", "main", ""),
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
        except Exception as e:
            log(f"获取文件列表失败 ({repo_id}): {e}")
            sys.exit(1)

        if not files:
            log(f"未找到任何数据文件 ({repo_id})，请检查仓库名或目录路径。")
            sys.exit(1)

        max(files, key=lambda x: x["path"])["is_last"] = True
        total_size = sum(f["size"] or 0 for f in files)
        log(f"[{repo_id}] 共发现 {len(files)} 个数据文件，总大小约 {format_size(total_size)}，保存目录: {output_dir}\n")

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