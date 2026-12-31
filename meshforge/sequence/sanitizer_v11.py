"""Fail-closed release inspection. Diagnostics never quote matched content.

The base gate uses the standard library. Install the data extra for Parquet.
JSON Lines files in a release are public manifests, including inside archives.
Keep project-specific literal and regex rules outside the release tree.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import stat
import struct
import subprocess
import tarfile
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

FORBIDDEN_PATTERNS = (
    (
        r"(?<!\d)(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}(?!\d)",
        "private RFC1918 address",
    ),
    (
        (
            r"\b[\w-]+\.(?:internal|intranet|corp|lan|local)\b(?!\.\w)"
            r"|\b[a-z]{2,8}int\.(?:com|cn)\b|\b[\w-]+\.(?:feishu|larkoffice)\.(?:cn|com)\b"
        ),
        "internal domain",
    ),
    (r"\b(?:[a-z0-9]+-){1,5}(?:proxy|pro\d{4})\b", "private proxy host"),
    (
        (
            r"(?<![\w.+-])[\w.+-]{1,128}@(?!users\.noreply\.github\.com(?![\w.-]))"
            r"(?:[a-z0-9-]+\.)+[a-z]{2,63}\b"
        ),
        "non-public email",
    ),
    (
        (
            r"(?:^|/)(?:users|home|root|private/var/folders)/[^/\s]+"
            r"|(?<![\w.])/(?:[a-z]{2,8}prod|data-[a-z]+|[a-z]+-engineering|[a-z]+tion-hl)\b"
            r"|(?<![\w.])/[a-z]{5,10}tion(?:/|$)"
        ),
        "private filesystem path",
    ),
    (r"(?<![\w.])[a-z]{5,20}\.(?!mp[34]\b)[a-z]{2,3}\d\b(?!\s*[(,.])", "account identifier"),
)
LICENSES = frozenset({"CC0-1.0", "CC-BY-4.0", "Apache-2.0", "MIT"})
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_FILE = 256 << 20
MAX_EXPANDED = 512 << 20
MAX_MEMBERS = 10000
MAX_DEPTH = 5


def load_denylist(path):
    """One literal per line, or re: followed by a trusted regular expression."""
    rules = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rules.append(line[3:] if line.startswith("re:") else re.escape(line))
    return rules


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON key")
    return obj


def _rights_valid(rights):
    return (
        isinstance(rights, dict)
        and rights.get("export_allowed") is True
        and isinstance(rights.get("license_id"), str)
        and rights["license_id"] in LICENSES
    )


def _restricted(value):
    if isinstance(value, dict):
        if "rights" in value and not _rights_valid(value["rights"]):
            return True
        if "export_allowed" in value and value["export_allowed"] is not True:
            return True
        if "license_id" in value and (
            not isinstance(value["license_id"], str) or value["license_id"] not in LICENSES
        ):
            return True
        return any(_restricted(k) or _restricted(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(_restricted(item) for item in value)
    return isinstance(value, str) and "private_restricted" in value.casefold()


def public_record_allowed(row):
    """Validate the record and embedded lineage, including nested ancestor rights."""
    return isinstance(row, dict) and _rights_valid(row.get("rights")) and not _restricted(row)


def _clean_png(data):
    if not data.startswith(PNG_SIGNATURE):
        return False
    pos, count, pixels = 8, 0, False
    while pos + 12 <= len(data):
        length, tag = struct.unpack_from(">I4s", data, pos)
        end = pos + 8 + length
        if end + 4 > len(data):
            return False
        if zlib.crc32(data[pos + 4 : end]) != struct.unpack_from(">I", data, end)[0]:
            return False
        if count == 0:
            if tag != b"IHDR" or length != 13:
                return False
        elif tag == b"IEND":
            return pixels and length == 0 and end + 4 == len(data)
        elif tag == b"IDAT":
            pixels |= length > 0
        elif pixels or {b"pHYs": 9, b"sRGB": 1, b"gAMA": 4}.get(tag) != length:
            return False
        count += 1
        pos = end + 4
    return False


def _clean_jpeg(data):
    """Allow JFIF without embedded thumbnails, reject APP metadata and comments."""
    if not data.startswith(b"\xff\xd8"):
        return False
    pos, image = 2, False
    while pos < len(data):
        if data[pos] != 255:
            return False
        pos += 1
        while data[pos] == 255:
            pos += 1
        tag = data[pos]
        pos += 1
        if tag == 0xD9:
            return image and pos == len(data)
        if tag == 0xFE or 0xE1 <= tag <= 0xEF:
            return False
        size = struct.unpack_from(">H", data, pos)[0]
        if size < 2 or pos + size > len(data):
            return False
        if tag == 0xE0 and (size != 16 or data[pos + 2 : pos + 7] != b"JFIF\0"):
            return False
        pos += size
        if tag == 0xDA:
            image = True
            # Skip byte-stuffed scan data and restart markers, including progressive scans.
            while True:
                pos = data.find(b"\xff", pos)
                if pos < 0:
                    return False
                if data[pos + 1] not in (0, *range(0xD0, 0xD8)):
                    break
                pos += 2
    return False


def _clean_mp4(data, pos=0, end=None, depth=0):
    """Reject user metadata, location boxes, XMP and private extension boxes."""
    if depth > 12:
        return False
    end = len(data) if end is None else end
    tags = set()
    while pos < end:
        size, tag = struct.unpack_from(">I4s", data, pos)
        header = 8
        if size == 1:
            size = struct.unpack_from(">Q", data, pos + 8)[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            return False
        if tag in (b"udta", b"meta", b"ilst", b"uuid", b"loci", b"XMP_") or tag.startswith(b"\xa9"):
            return False
        containers = (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"moof", b"traf")
        if tag in containers and not _clean_mp4(data, pos + header, pos + size, depth + 1):
            return False
        tags.add(tag)
        pos += size
    return depth > 0 or {b"ftyp", b"moov", b"mdat"} <= tags


class Audit:
    """Collect deduplicated path/reason diagnostics without extracting untrusted members."""

    def __init__(self, extra_rules=()):
        rules = (*FORBIDDEN_PATTERNS, *((rule, "extra denylist") for rule in extra_rules))
        self.rules = [
            (re.compile(rule, re.IGNORECASE | re.MULTILINE), reason) for rule, reason in rules
        ]
        self.findings = set()
        self.files = self.commits = 0
        self._seen = set()

    def _check(self, text, source):
        canonical = unquote(text).replace("\\", "/")
        flagged = False
        for pattern, reason in self.rules:
            match = pattern.search(text)
            if not match and canonical != text:
                match = pattern.search(canonical)
            if match:
                line = match.string.count("\n", 0, match.start()) + 1
                self.findings.add(f"{source}:{line}: {reason}")
                flagged = True
        return flagged

    def _strings(self, data, source):
        if b"\0" not in data:
            self._check(data.decode("utf-8", "replace"), source)
            return
        for pattern in (rb"[\x20-\x7e]{4,}", rb"(?:[\x20-\x7e]\x00){4,}|(?:\x00[\x20-\x7e]){4,}"):
            strings = b"\n".join(re.findall(pattern, data))
            self._check(strings.replace(b"\0", b"").decode("ascii"), source)

    def _values(self, value, source):
        if isinstance(value, dict):
            for key, item in value.items():
                self._values(key, source)
                self._values(item, source)
        elif isinstance(value, (list, tuple)):
            for item in value:
                self._values(item, source)
        elif isinstance(value, str):
            self._check(value, source)
        elif isinstance(value, bytes):
            self._strings(value, source)

    def _record(self, row, source, required):
        self._values(row, source)
        has_rights = isinstance(row, dict) and "rights" in row
        if (required or has_rights) and not public_record_allowed(row):
            self.findings.add(f"{source}: invalid public rights or restricted ancestry")

    def _json(self, data, source, lines, manifest):
        if lines:
            records = [line for line in data.splitlines() if line.strip()]
            if not records:
                raise ValueError("empty manifest")
            for n, line in enumerate(records, 1):
                self._record(json.loads(line, object_pairs_hook=_unique), f"{source}#{n}", True)
        else:
            doc = json.loads(data, object_pairs_hook=_unique)
            rows = doc if isinstance(doc, list) else [doc]
            if manifest and not rows:
                raise ValueError("empty manifest")
            for row in rows:
                self._record(row, source, manifest)

    def _parquet(self, data, source, manifest):
        import pyarrow.parquet as pq

        table = pq.ParquetFile(io.BytesIO(data))
        meta = table.metadata
        self._values(meta.metadata, source)
        self._values(meta.to_dict(), source)
        self._check(str(table.schema), source)

        def inspect_field(field):
            self._check(field.name, source)
            self._values(field.metadata, source)
            for i in range(field.type.num_fields):
                inspect_field(field.type.field(i))

        for field in table.schema_arrow:
            inspect_field(field)
        if manifest and not meta.num_rows:
            raise ValueError("empty manifest")
        for batch in table.iter_batches(batch_size=1024, use_threads=False):
            for row in batch.to_pylist():
                self._record(row, source, manifest)

    def _archive(self, data, source, depth, zipped):
        def member(name, size, stream):
            self._members += 1
            self._expanded += size
            if size > MAX_FILE or self._members > MAX_MEMBERS or self._expanded > MAX_EXPANDED:
                raise ValueError("archive exceeds inspection budget")
            path = PurePosixPath(name.replace("\\", "/"))
            location = f"{source}!member{self._members}"
            self._check(name, location)
            if ".." in path.parts or path.is_absolute() or re.match(r"^\w:", name):
                self.findings.add(f"{location}: unsafe archive path")
            if stream is not None:
                content = stream.read(size + 1)
                if len(content) != size:
                    raise ValueError("truncated archive member")
                self._inspect(name, content, location, depth + 1)

        if zipped:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                self._strings(archive.comment, source)
                for entry in archive.infolist():
                    if stat.S_ISLNK(entry.external_attr >> 16) or entry.flag_bits & 1:
                        raise ValueError("link or encrypted entry")
                    self._strings(entry.comment, source)
                    self._strings(entry.extra, source)
                    with archive.open(entry) as stream:
                        member(entry.orig_filename, entry.file_size, stream)
        else:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r|*") as archive:
                for entry in archive:
                    if not (entry.isfile() or entry.isdir()):
                        raise ValueError("unsafe TAR entry")
                    if entry.uname not in ("", "root", "nobody") or entry.gname not in (
                        "",
                        "root",
                        "nobody",
                        "nogroup",
                        "wheel",
                    ):
                        self.findings.add(f"{source}: named archive owner")
                    self._values([entry.uname, entry.gname, entry.pax_headers], source)
                    member(
                        entry.name,
                        entry.size,
                        archive.extractfile(entry) if entry.isfile() else None,
                    )

    def _inspect(self, name, data, source, depth=0):
        if depth > MAX_DEPTH or len(data) > MAX_FILE:
            raise ValueError("inspection budget exceeded")
        self._strings(data, source)
        name = name.lower()
        manifest = "manifest" in Path(name).stem
        if name.endswith(".png") or data.startswith(PNG_SIGNATURE):
            if not _clean_png(data):
                self.findings.add(f"{source}: invalid PNG or disallowed chunk")
        elif name.endswith((".jpeg", ".jpg")) or data.startswith(b"\xff\xd8"):
            if not _clean_jpeg(data):
                self.findings.add(f"{source}: invalid JPEG or metadata")
        elif name.endswith((".mp4", ".mov", ".m4v")) or data[4:8] == b"ftyp":
            if not _clean_mp4(data):
                self.findings.add(f"{source}: invalid MP4 or metadata")
        elif name.endswith((".jsonl", ".ndjson", ".json")):
            self._json(data, source, not name.endswith(".json"), manifest)
        elif name.endswith(".parquet") or data.startswith(b"PAR1"):
            self._parquet(data, source, manifest)
        elif name.endswith((".zip", ".whl")) or data.startswith(b"PK\x03\x04"):
            self._archive(data, source, depth, True)
        elif (
            name.endswith((".tar", ".tgz", ".tar.gz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz"))
            or data[257:262] == b"ustar"
        ):
            self._archive(data, source, depth, False)

    def blob(self, name, data, origin="tree"):
        """Audit a working file or Git blob once per distinct name and content."""
        identity = name, hashlib.sha256(data).digest()
        if identity in self._seen:
            return
        self._seen.add(identity)
        self._members = self._expanded = 0
        source = f"{origin}/{name}"
        if self._check(name, f"{origin} filename") or not name.isprintable():
            source = f"{origin}/[redacted]"
        try:
            self._inspect(name, data, source)
        except Exception as exc:  # noqa: BLE001
            # Parsers can raise format-specific exceptions containing private input.
            self.findings.add(f"{source}: inspection failed ({type(exc).__name__})")

    def _git_versions(self, root, since):
        objects = {}
        for line in _git(root, "ls-files", "--stage", "-z").split(b"\0"):
            if line:
                header, name = line.split(b"\t", 1)
                mode, oid, stage = header.split()
                if stage != b"0" or mode not in (b"100644", b"100755"):
                    raise ValueError("unmerged index or non-regular file")
                objects[oid, name] = "index"

        if _git(root, "rev-list", "--all", "--max-count=1").strip():
            revision = "HEAD"
            if since:
                base = _git(root, "rev-parse", "--verify", "--end-of-options", since + "^{commit}")
                revision = base.decode().strip() + "..HEAD"
            # Read every version introduced by each diff, including merges,
            # deleted-later artifacts, metadata-only commits and binary blobs.
            log = _git(root, "log", "--format=%H%x00%an <%ae>%n%cn <%ce>%n%B", "-z", revision)
            records = log.split(b"\0")[:-1]
            for sha, message in zip(records[::2], records[1::2], strict=True):
                self.commits += 1
                commit = sha.decode()
                source = "commit " + commit[:12]
                self._strings(message, source)
                raw = _git(
                    root,
                    "diff-tree",
                    "--root",
                    "-m",
                    "--no-commit-id",
                    "-r",
                    "-z",
                    "--no-renames",
                    "--no-abbrev",
                    commit,
                )
                entries = raw.split(b"\0")[:-1]
                for header, name in zip(entries[::2], entries[1::2], strict=True):
                    _, mode, _, oid, status = header.split()
                    if status == b"D":
                        continue
                    if mode not in (b"100644", b"100755"):
                        raise ValueError("non-regular git entry")
                    objects[oid, name] = source
        # One request at a time keeps memory bounded even for a large history.
        with subprocess.Popen(
            ["git", "cat-file", "--batch"],
            cwd=root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as process:
            for (oid, name), origin in objects.items():
                process.stdin.write(oid + b"\n")
                process.stdin.flush()
                actual, kind, size = process.stdout.readline().split()
                if actual != oid or kind != b"blob" or int(size) > MAX_FILE:
                    raise ValueError("invalid Git object")
                data = process.stdout.read(int(size))
                if len(data) != int(size) or process.stdout.read(1) != b"\n":
                    raise ValueError("incomplete Git object")
                self.blob(os.fsdecode(name), data, origin)
            process.stdin.close()
            if process.wait():
                raise ValueError("failed to read all objects")

    def scan(self, root, *, deep=False, since=None):
        root = Path(root)
        try:
            for path in iter_files(root):
                self.files += 1
                if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_FILE:
                    self.findings.add(f"file {self.files}: non-regular or oversized file")
                    continue
                name = path.name if root.is_file() else path.relative_to(root).as_posix()
                self.blob(name, path.read_bytes())
            if deep and (root / ".git").exists():
                self._git_versions(root, since)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            self.findings.add(f"incomplete audit ({type(exc).__name__})")
        return sorted(self.findings)


def _git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.DEVNULL)


def iter_files(root):
    """All tracked and unignored additions, or every file in a standalone export."""
    root = Path(root)
    if root.is_file() or root.is_symlink():
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(root)
    if (root / ".git").exists():
        names = _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
        paths = [root / os.fsdecode(name) for name in names.split(b"\0") if name]
        return [p for p in paths if p.is_symlink() or p.exists()]
    return [
        p
        for p in root.rglob("*")
        if (p.is_symlink() or not p.is_dir()) and ".git" not in p.relative_to(root).parts
    ]
