"""Download pinned public samples. No dialogue media in the experiment report."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SOURCES = {
    "hive": (
        "datahiveai/en-us-conversations-sample",
        "25b2acb386968b67b373c663d537a8fc527a3a52",
        ("ogg", "jsonl"),
    ),
    "perit": (
        "perit-ai/perit-duplex-support-en",
        "2b280ef137530d682212d33916c3b6986d0d72ab",
        ("wav", "csv"),
    ),
    "yap": (
        "TheAgenticDataCompany/open-yap-1k",
        "b4b4a69af6ede56b387487bfc1404216e21a1748",
        ("tar",),
    ),
}


def download(item):
    key, repo, rev, filename, sha, size = item
    path = Path("audio", key, Path(filename).name)
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists() or path.stat().st_size != size:
        tmp = path.with_suffix(".partial")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "900",
                "--retry",
                "3",
                "-o",
                str(tmp),
                f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{filename}",
            ],
            check=True,
        )
        tmp.replace(path)
    with path.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    if size != path.stat().st_size or sha and sha != digest:
        raise ValueError(f"checksum mismatch {filename}")
    print(key, path.name, size, flush=True)
    return dict(
        source=repo,
        revision=rev,
        file=filename,
        size=size,
        sha256=digest,
        license="CC-BY-4.0",
    )


if __name__ == "__main__":
    jobs = []
    for key, (repo, rev, suffix) in SOURCES.items():
        entries = json.loads(
            subprocess.check_output(
                [
                    "curl",
                    "--retry",
                    "3",
                    "-fsSL",
                    f"https://huggingface.co/api/datasets/{repo}/tree/{rev}?recursive=true",
                ]
            )
        )
        for x in entries:
            name = x["path"]
            if name.split(".")[-1] in suffix and (
                key != "yap" or name.startswith("shard-")
            ):
                jobs.append(
                    (key, repo, rev, name, x.get("lfs", {}).get("oid"), x["size"])
                )
    with ThreadPoolExecutor(10) as pool:
        results = list(pool.map(download, sorted(jobs, key=lambda x: -x[-1])))
    Path("sources.json").write_text(json.dumps(results, indent=2) + "\n")
