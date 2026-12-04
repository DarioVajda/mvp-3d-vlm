"""Upload the exported repos (mvp.release.build) as Hugging Face model repos and add them to the collection.

  HF_TOKEN=... python -m mvp.release.upload [--only README.md LICENSE "examples/*" --] data/release/SpaceTimeVLM-2B [...]

The token is read from HF_TOKEN by huggingface_hub; it is never printed. New repos are created private; existing
repos are updated in place and keep their visibility. --only uploads just the files matching those patterns.
Afterwards the Hub's file list and LFS sha256 are checked against the local files, and the result is written to
<folder>/../upload_<name>.json.
"""
import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi

OWNER = "DarioVajda"
COLLECTION_TITLE = "SpaceTimeVLM"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def collection_slug(api):
    hits = [c for c in api.list_collections(owner=OWNER, limit=100) if c.slug.split("/")[-1].startswith("spacetimevlm")]
    assert len(hits) == 1, [c.slug for c in hits]
    return hits[0].slug


def check(api, repo, folder):
    """Every local file on the Hub, same size; LFS files with the same sha256 (small files: same bytes)."""
    info = api.model_info(repo, files_metadata=True)
    remote = {s.rfilename: s for s in info.siblings if s.rfilename != ".gitattributes"}  # created by the Hub
    local = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*") if p.is_file() and ".cache" not in p.parts}
    problems = sorted(set(local) ^ set(remote))
    for name, p in local.items():
        r = remote.get(name)
        if r is None:
            continue
        if r.size != p.stat().st_size:
            problems.append(f"{name}: size {r.size} != {p.stat().st_size}")
        elif r.lfs is not None and r.lfs.sha256 != sha256(p):
            problems.append(f"{name}: sha256 differs")
        elif r.lfs is None:
            from huggingface_hub import hf_hub_download
            import tempfile
            with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                got = hf_hub_download(repo, name, local_dir=tmp)
                if Path(got).read_bytes() != p.read_bytes():
                    problems.append(f"{name}: bytes differ")
    return {"repo": repo, "private": info.private, "sha": info.sha, "files": len(local),
            "lfs_files": sum(r.lfs is not None for r in remote.values()), "problems": problems}


def main():
    api = HfApi()
    assert api.whoami()["name"] == OWNER
    slug = collection_slug(api)
    print("collection", slug, flush=True)
    args = sys.argv[1:]
    only = None
    if args[0] == "--only":
        only = args[1:args.index("--")] if "--" in args else None
        assert only, "--only PATTERN... -- FOLDER..."
        args = args[args.index("--") + 1:]
    for folder in map(Path, args):
        repo = f"{OWNER}/{folder.name}"
        if not api.repo_exists(repo, repo_type="model"):
            api.create_repo(repo, repo_type="model", private=True)
        message = f"Add {folder.name}" if only is None else "Update " + ", ".join(only)
        api.upload_folder(repo_id=repo, folder_path=str(folder), repo_type="model", commit_message=message,
                          allow_patterns=only, ignore_patterns=[".cache/*"])
        coll = api.get_collection(slug)
        if repo not in {i.item_id for i in coll.items}:
            api.add_collection_item(slug, item_id=repo, item_type="model")
        res = check(api, repo, folder)
        res["in_collection"] = repo in {i.item_id for i in api.get_collection(slug).items}
        json.dump(res, open(folder.parent / f"upload_{folder.name}.json", "w"), indent=1)
        print(json.dumps(res), flush=True)
        assert not res["problems"] and res["in_collection"], res


if __name__ == "__main__":
    main()
