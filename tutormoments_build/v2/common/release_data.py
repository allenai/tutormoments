"""Which release build the v2 research code reads, and a record of what it read.

``release.json``, beside this file, pins the build by its ``build_id`` and the sha256
of its manifest. Changing builds means changing that file in a PR, so every commit
says which data it ran on. ``tutormoments-build release pull`` fetches the pinned
build into ``temp/release/builds/<build_id>/``. To try another build first, point
``TUTORMOMENTS_V2_RELEASE`` at its folder.

Scripts stamp their outputs with ``provenance``: the build ID, whether it is the
pinned one, and the sha256 of each input. Files inside a build are checked against
its manifest, so an edited local copy can't pass as the release.
"""

import hashlib
import json
import logging
import os

logger = logging.getLogger("tutormoments_build.v2.common.release_data")

POINTER_PATH = os.path.join(os.path.dirname(__file__), "release.json")
LOCAL_ROOT = os.path.join("temp", "release")
RELEASE_ENV = "TUTORMOMENTS_V2_RELEASE"
MANIFEST_FILE = "manifest.json"

PULL_HINT = "run `tutormoments-build release pull` to fetch it"

_CHUNK = 8 * 1024 * 1024


class ReleaseDataError(ValueError):
    """An input doesn't match the release build it claims to come from."""


def pinned_build(pointer_path: str = POINTER_PATH) -> dict:
    """``{"build_id", "manifest_sha256"}`` from the committed pointer."""
    with open(pointer_path, encoding="utf-8") as fh:
        return json.load(fh)


def default_build_dir(
    pointer_path: str = POINTER_PATH, local_root: str = LOCAL_ROOT
) -> str:
    """``$TUTORMOMENTS_V2_RELEASE`` if set, else the pinned build's local folder."""
    override = os.environ.get(RELEASE_ENV)
    if override:
        return override
    return os.path.join(local_root, "builds", pinned_build(pointer_path)["build_id"])


def build_path(*parts: str) -> str:
    """A path inside the default build, e.g. ``build_path("benchmark")``."""
    return os.path.join(default_build_dir(), *parts)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _build_root(path: str) -> str | None:
    """The ``.../builds/<build_id>`` folder ``path`` sits in, if any.

    Matched by folder name, so a missing or half-pulled build is still recognised.
    """
    parts = os.path.normpath(os.path.abspath(path)).split(os.sep)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "builds" and i + 1 < len(parts):
            return os.sep.join(parts[: i + 2]) or os.sep
    return None


def require_local(paths) -> None:
    """Fail clearly if any input is missing, saying how to fetch a missing build."""
    for path in map(str, paths):
        root = _build_root(path)
        if root and not os.path.isfile(os.path.join(root, MANIFEST_FILE)):
            raise FileNotFoundError(
                f"release build {os.path.basename(root)} is not local "
                f"(no {MANIFEST_FILE} in {root}); {PULL_HINT}"
            )
        if not os.path.exists(path):
            raise FileNotFoundError(f"no such input: {path}")


def _load_manifest(root: str) -> dict:
    manifest_path = os.path.join(root, MANIFEST_FILE)
    if not os.path.isfile(manifest_path):
        raise ReleaseDataError(f"{root} has no {MANIFEST_FILE}; {PULL_HINT}")
    with open(manifest_path, encoding="utf-8") as fh:
        return json.load(fh)


def provenance(paths, pointer_path: str = POINTER_PATH) -> dict:
    """``{"build_id", "pinned", "files": {path: sha256}}`` for the inputs read.

    A file inside a build is keyed by its release path (``benchmark/dev.jsonl``) and
    must match the build's manifest. Any other file (e.g. ``student_state.jsonl``) is
    keyed by the path given. Raises if the inputs come from two different builds.
    """
    build_id = None
    files: dict[str, str] = {}
    manifests: dict[str, dict] = {}
    for path in map(str, paths):
        sha = _sha256(path)
        root = _build_root(path)
        if root is None:
            files[path] = sha
            continue
        if root not in manifests:
            manifests[root] = _load_manifest(root)
        manifest = manifests[root]
        if build_id is not None and manifest["build_id"] != build_id:
            raise ReleaseDataError(
                f"inputs come from two builds: {build_id} and {manifest['build_id']}"
            )
        build_id = manifest["build_id"]
        release_path = os.path.relpath(os.path.abspath(path), root).replace(os.sep, "/")
        entry = manifest["files"].get(release_path)
        if entry is None:
            raise ReleaseDataError(
                f"{release_path} is not in build {build_id}'s {MANIFEST_FILE}"
            )
        if entry["sha256"] != sha:
            raise ReleaseDataError(
                f"{path}: sha256 does not match build {build_id}'s {MANIFEST_FILE}; "
                f"the local copy was changed. {PULL_HINT}"
            )
        files[release_path] = sha

    pinned = pinned_build(pointer_path)["build_id"]
    if build_id is not None and build_id != pinned:
        logger.warning(
            "reading build %s, not the pinned build %s (%s)",
            build_id,
            pinned,
            os.path.basename(pointer_path),
        )
    return {
        "build_id": build_id,
        "pinned": build_id is not None and build_id == pinned,
        "files": files,
    }


# ===========================================================================
# Build checks: do records come from the build they are compared against?
# ===========================================================================


def record_builds(records) -> list[str | None]:
    """The release builds ``records`` name, in first-seen order.

    None stands for records that name no build.
    """
    seen: dict[str | None, None] = {}
    for record in records:
        seen.setdefault((record.get("release") or {}).get("build_id"))
    return list(seen)


def build_mismatch(records, build_id: str | None) -> list:
    """Builds named by ``records`` other than ``build_id`` (None included)."""
    return [b for b in record_builds(records) if b != build_id]


def split_files(ground_truth_dir: str, stems) -> list[str]:
    """The ``<stem>.jsonl`` files present in ``ground_truth_dir``."""
    paths = (os.path.join(ground_truth_dir, f"{stem}.jsonl") for stem in stems)
    return [p for p in paths if os.path.exists(p)]
