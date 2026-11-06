#!/usr/bin/env python3
"""Pin ScienceQA sources and freeze image-only test100/validation8 without model calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common.alfworld_runs import append_once, directory, digest, now, write
from scripts.multimodal_transfer.stage2_runs import archive, launch, seal
from sdbench.multimodal_stage2 import scienceqa_message, OUTPUT_INSTRUCTION

OFFICIAL = "2cbf8318e07b9ece895bb2ae605e71e38d623264"
HF = "f18b0a70359ebfb41f658fd564208d0355b013f4"
REPO = "derek-thomas/ScienceQA"
FILES = {
    "test": {"path": "data/test-00000-of-00001-f0e719df791966ff.parquet", "size": 122386007,
             "sha256": "235e92d1f30155266df76bc9f28fc6e4fcb6bec2c6a8c7d67f9086ea6b392a84"},
    "validation": {"path": "data/validation-00000-of-00001-6c7328ff6c84284c.parquet", "size": 126235086,
                   "sha256": "e66b5215ce71e748ade4ee629bc14fbf86762071d355a4fcd831581cc04d72d8"},
}


class RangeReader(io.RawIOBase):
    """Read selected official ZIP members with bounded, ETag-locked HTTP ranges."""
    def __init__(self, url):
        self.url, self.position, self.cache, self.receipts = url, 0, {}, []
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            self.size = int(r.headers["Content-Length"])
            self.etag = r.headers["ETag"]
            self.modified = r.headers.get("Last-Modified")

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else (self.position + offset if whence == 1 else self.size + offset)
        if not 0 <= self.position <= self.size:
            raise ValueError("Invalid remote ZIP offset")
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        size = self.size - self.position if size < 0 else min(size, self.size - self.position)
        if size > 2 << 20:
            raise ValueError("Requested ZIP member/range exceeds 2 MiB budget")
        chunks = []
        while size:
            block = self.position // (256 << 10)
            begin, end = block * (256 << 10), min((block + 1) * (256 << 10), self.size) - 1
            if block not in self.cache:
                request = urllib.request.Request(self.url, headers={"Range": f"bytes={begin}-{end}", "If-Match": self.etag})
                with urllib.request.urlopen(request, timeout=30) as r:
                    if r.status != 206 or r.headers.get("Content-Range") != f"bytes {begin}-{end}/{self.size}":
                        raise ValueError("Official ZIP server did not honor bounded range")
                    data = r.read((256 << 10) + 1)
                if len(data) != end - begin + 1:
                    raise ValueError("Incomplete official ZIP range")
                self.cache[block] = data
                self.receipts.append(dict(start=begin, end=end, sha256=hashlib.sha256(data).hexdigest()))
            count = min(size, end + 1 - self.position)
            chunks.append(self.cache[block][self.position - begin:self.position - begin + count])
            self.position += count
            size -= count
        return b"".join(chunks)


def official_member(split, pid, opened):
    if split not in opened:
        remote = RangeReader(f"https://scienceqa.s3.us-west-1.amazonaws.com/images/{'val' if split == 'validation' else split}.zip")
        opened[split] = remote, zipfile.ZipFile(remote)
    remote, archive = opened[split]
    matches = [n for n in archive.namelist() if n.endswith("/" + pid + "/image.png")]
    if len(matches) != 1 or archive.getinfo(matches[0]).file_size > 2 << 20:
        raise ValueError("Official ZIP ID is ambiguous or image exceeds budget")
    return archive.read(matches[0]), dict(url=remote.url, etag=remote.etag, last_modified=remote.modified, member=matches[0])


def download(item, raw, tmp, repo=REPO, revision=HF):
    target = raw / Path(item["path"]).name
    if target.exists():
        if target.stat().st_size != item["size"] or digest(target) != item["sha256"]:
            raise ValueError("Reused parquet failed publisher SHA-256")
        return target
    part = tmp / target.name
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{item['path']}"
    command = ["aria2c", "--split=8", "--max-connection-per-server=8", "--min-split-size=1M",
        "--max-tries=3", "--retry-wait=10", "--connect-timeout=30", "--timeout=120",
        "--file-allocation=none", "--auto-file-renaming=false", "--allow-overwrite=false",
        "--continue=true", "--console-log-level=warn", "--summary-interval=60",
        "--download-result=hide", "--checksum=sha-256=" + item["sha256"],
        "--dir", str(tmp), "--out", part.name, url]
    print("Downloading pinned parquet:", target.name, flush=True)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as child:
        for line in child.stdout:
            safe = re.sub(r"https?://[^\s]+", "<redacted-url>", line)
            for key, value in os.environ.items():
                if len(value) >= 6 and any(k in key.upper() for k in ("PROXY", "TOKEN", "PASSWORD", "SECRET")):
                    safe = safe.replace(value, "<redacted-secret>")
            print(safe, end="", flush=True)
        if child.wait():
            raise RuntimeError("Pinned parquet download failed; partial files retained")
    if part.stat().st_size != item["size"] or digest(part) != item["sha256"]:
        raise ValueError("Parquet size/SHA-256 mismatch")
    if target.exists():
        raise FileExistsError(target)
    part.rename(target)
    return target


def key(row):
    # Include scoring-side fields only for identity; never copy them to prompts.
    fields = ("question", "choices", "answer", "hint", "task", "grade", "subject", "topic", "category", "skill", "lecture", "solution")
    return json.dumps({k: row.get(k) for k in fields}, sort_keys=True, ensure_ascii=False)


def execute(out):
    run = json.loads((out / "run.json").read_text())
    code, error, manifests = 1, None, {}
    data = Path(run["data_dir"])
    try:
        if digest(__file__) != run["source_sha256"]:
            raise ValueError("Data preparation source changed")
        for name, sha in run.get("reuse_hashes", {}).items():
            if digest(name) != sha:
                raise ValueError("Reused official source changed")
        for name in ("problems.json", "pid_splits.json"):
            if run.get("reuse_raw"):
                continue
            url = f"https://raw.githubusercontent.com/lupantech/ScienceQA/{OFFICIAL}/data/scienceqa/{name}"
            with urllib.request.urlopen(url, timeout=60) as response:
                raw = response.read((64 << 20) + 1)
            if len(raw) > 64 << 20:
                raise ValueError("Official metadata exceeds bounded size")
            json.loads(raw)
            with (data / "raw" / name).open("xb") as f:
                f.write(raw)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {split: pool.submit(download, item, data / "raw", Path(run["tmp_dir"])) for split, item in FILES.items()}
            paths = {split: future.result() for split, future in futures.items()}
        import pyarrow.parquet as pq
        from PIL import Image
        problems = json.loads((data / "raw/problems.json").read_text())
        splits = json.loads((data / "raw/pid_splits.json").read_text())
        official_archives = {}
        for split, count in [("test", 100), ("validation", 8)]:
            ids = splits["val" if split == "validation" else split]
            if len(ids) != len(set(ids)):
                raise ValueError("Official split contains duplicate IDs")
            rows = pq.read_table(paths[split]).to_pylist()
            index = defaultdict(list)
            for i, row in enumerate(rows):
                index[key(row)].append(i)
            if len(rows) != len(ids):
                raise ValueError("HF row count differs from official split")
            candidates = sorted((pid for pid in ids if problems[pid].get("image")), key=int)
            selected = sorted(random.Random(1234).sample(candidates, count), key=int)
            # Every selected official ID must have a unique complete metadata match.
            # Ambiguous matches fail, never substitute another easier/known sample.
            matched, prompt_rows, scores = [], [], []
            for pid in selected:
                problem = problems[pid]
                matches = index[key(problem)]
                official_source = None
                if len(matches) > 1:
                    original, official_source = official_member(split, pid, official_archives)
                    with (data / "source-image-verification" / (split + "-" + pid + ".png")).open("xb") as f:
                        f.write(original)
                    matches = [i for i in matches if rows[i]["image"] and rows[i]["image"].get("bytes") == original]
                if not matches:
                    raise ValueError(f"Official ID {pid} could not be matched to its exact image")
                row_index = matches[0]
                row = rows[row_index]
                blob = row["image"]
                if not blob or not blob.get("bytes"):
                    raise ValueError("Selected official image is missing in pinned parquet")
                image_path = data / (split + "-images") / (pid + ".png")
                with Image.open(io.BytesIO(blob["bytes"])) as image:
                    image.convert("RGB").save(image_path)
                message, labels = scienceqa_message(problem, image_path=str(image_path))
                matched.append(dict(official_id=pid, parquet_row=row_index, image_sha256=digest(image_path),
                    source_image_bytes_sha256=hashlib.sha256(blob["bytes"]).hexdigest(),
                    official_image_source=official_source, identical_matches=len(matches)))
                prompt_rows.append(dict(task_id="scienceqa-" + pid, official_id=pid, split=split,
                    allowed_values=labels, messages=[{"role": "system", "content": OUTPUT_INSTRUCTION}, message]))
                scores.append(dict(official_id=pid, answer=labels[int(problem["answer"])], lecture=problem.get("lecture"), solution=problem.get("solution")))
            write(data / (split + "-inputs.json"), prompt_rows, exclusive=True)
            write(data / (split + "-scoring.json"), scores, exclusive=True)
            write(data / (split + "-identity.json"), matched, exclusive=True)
            manifests[split] = dict(count=count, candidate_images=len(candidates), official_ids=selected,
                inputs=str(data / (split + "-inputs.json")), scoring=str(data / (split + "-scoring.json")),
                identity=str(data / (split + "-identity.json")))
            print("Frozen", split, count, "official IDs", flush=True)
        write(data / "source-image-verification/ranges.json", {split: dict(url=r.url, etag=r.etag,
            size=r.size, ranges=r.receipts) for split, (r, z) in official_archives.items()}, exclusive=True)
        for r, z in official_archives.values():
            z.close()
            r.close()
        receipt = dict(official_commit=OFFICIAL, huggingface_revision=HF, seed=1234, sampling="numeric-ID sort then Random(1234).sample; independent split draws; no model selection",
            manifests=manifests, files={str(p.relative_to(data)): digest(p) for p in data.rglob("*") if p.is_file() and p.name != "README.md"})
        write(data / "manifest.json", receipt, exclusive=True)
        write(out / "results/data-receipt.json", receipt, exclusive=True)
        code = 0
    except Exception as exc:
        # Raw download diagnostics can contain signed redirects; retain sanitized errors.
        error = {"type": type(exc).__name__, "message": re.sub(r"https?://[^\s]+", "<redacted-url>", str(exc))}
        print(json.dumps(error), flush=True)
    write(out / "summary.json", dict(run_tag=out.name, run_type="smoke", state="completed" if code == 0 else "failed",
        check_passed=code == 0, exit_code=code, finished_at=now(), logs=run["logs"],
        data_dir=str(data), manifests=manifests, error=error, gpu_calls=0,
        scope="Versioned reusable dataset preparation only; no formal model results"))
    return code


def prepare(reuse_raw=None):
    out, run = archive("smoke", "scienceqa-data-freeze", purpose="data")
    directory(out / "results", "# Results\n\nSource hashes, official-ID identity joins and frozen task manifests.")
    parent = directory(ROOT / "outputs/data/scienceqa", "# ScienceQA\n\nVersioned raw sources and derived inputs. Each preparation version has its own provenance and scoring separation.")
    data = parent / ("stage2-" + HF[:12] + "-" + out.name.split("-")[-1])
    directory(data, "# ScienceQA stage two\n\nPinned [raw sources](raw/README.md), [test images](test-images/README.md) and [validation images](validation-images/README.md). After validation, manifest.json records hashes. *-inputs.json contains only public model inputs; *-scoring.json is exclusively for scoring and must never be included in prompts.")
    for name, desc in [("raw", "Pinned official JSON metadata and SHA-verified HF parquet. Retained unchanged after download."),
                       ("test-images", "PNG images for 100 official test IDs sampled without model feedback."),
                       ("validation-images", "PNG images for eight independent validation IDs for finite protocol checks."),
                       ("source-image-verification", "Official ID-addressed ZIP images disambiguate identical question text; HTTP ranges are locked by the source ETag.")]:
        directory(data / name, "# " + name + "\n\n" + desc)
    if reuse_raw:
        source = reuse_raw.absolute()
        paths = [source / name for name in ("problems.json", "pid_splits.json")]
        paths += [source / Path(item["path"]).name for item in FILES.values()]
        run["reuse_raw"] = str(source)
        run["reuse_hashes"] = {str(p): digest(p) for p in paths}
        for p in paths:
            (data / "raw" / p.name).symlink_to(p)
        append_once(data / "raw/README.md", "Raw sources are read-only references to the prior verified download: " + str(source))
    append_once(parent / "README.md", f"- [{data.name}]({data.name}/README.md): experiment-two test100 and validation8.")
    append_once(ROOT / "outputs/data/README.md", "- [ScienceQA](scienceqa/README.md): pinned official IDs and separate prompt/scoring manifests.")
    run.update(purpose="Download pinned ScienceQA test/validation sources and freeze image-only test100 plus validation8 with official-ID verification; zero model calls",
        data_dir=str(data), source_sha256=digest(__file__), official_commit=OFFICIAL, huggingface_revision=HF,
        parquet_files=FILES, seed=1234, budget=dict(gpu_count=0, test_questions=100, validation_questions=8,
            parquet_bytes=sum(x["size"] for x in FILES.values()), segment_attempts=3, concurrent_files=2,
            connections_per_file=8, official_member_limit_bytes=2 << 20, formal_wall_clock_limit=None),
        acceptance="Publisher SHA checks, unique official metadata joins, exact frozen sample counts, no answer/lecture/solution fields in prompt construction")
    seal(out, run, [ROOT / "envs/qwen-msd/bin/python", "-B", "-u", __file__, "execute", "--run-dir", out])
    launch(out, run)
    print(json.dumps(dict(run_dir=str(out), data_dir=str(data), tmux_session=run["tmux_session"], logs=run["logs"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "execute"])
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--reuse-raw", type=Path)
    args = parser.parse_args()
    raise SystemExit(prepare(args.reuse_raw) if args.action == "prepare" else execute(args.run_dir))
