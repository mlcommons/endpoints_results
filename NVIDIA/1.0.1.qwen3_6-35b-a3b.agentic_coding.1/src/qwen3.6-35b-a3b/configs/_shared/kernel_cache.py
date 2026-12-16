"""Persistent kernel build cache for the Dynamo vLLM workers.

Every start otherwise compiles the same kernels again: Triton, Inductor, FlashInfer JIT modules (nvcc) and the vLLM
cpp_extension kernels, about 14 minutes per VR-NVL72 start. QWEN_KERNEL_CACHE names a directory on shared storage;
below it, one directory per compiler toolchain holds complete snapshots of the workers' cache directories and a
`current` link to the newest.

The toolchain key covers only what compiles the kernels (torch, Triton, FlashInfer, nvcc), not vLLM: vLLM changes,
including Python-only ones in a new image or a runtime overlay, keep the cache. Each cache decides per entry
whether an entry still matches its inputs: Triton hashes each kernel's source, vLLM's torch.compile cache hashes the
traced model code, cpp_extension hashes its sources and flags, and the ninja builds of FlashInfer JIT modules
rebuild what is newer than its outputs. A vLLM change therefore rebuilds only the kernels whose inputs it changed.

The four workers share one local cache directory at a fixed path: FlashInfer JIT and cpp_extension builds are ninja
builds that record absolute paths, so a cached build only hits at the path it was built in. These caches are made
for concurrent processes (FlashInfer and cpp_extension build under file locks; Triton, Inductor and vLLM's AOT
artifacts are written atomically), so one worker builds a kernel and the others load it.

A start copies `current` into the local directory. Once the server is ready, the files the start added or rebuilt
are published: the new snapshot is the then-current snapshot (hard links: snapshots are never modified) with those
files written over it, so concurrent starts that built different kernels keep each other's builds. Snapshots are
written to a temporary name and renamed, and `current` is replaced atomically, so a start never sees a partial
snapshot.
"""
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import uuid

LOCAL_ROOT = Path(f'/tmp/qwen-kernel-cache-{os.getuid()}')
PACKAGES = ('torch', 'triton', 'flashinfer-python', 'flashinfer-cubin', 'flashinfer-jit-cache')
# Snapshots kept per toolchain besides `current`'s target.
KEEP_SNAPSHOTS = 2
# Abandoned temporary snapshots (a launcher killed while publishing) older than this are removed.
STALE_INCOMING_SECONDS = 24 * 3600


def skipped(name):
    # Lock files are never published: cpp_extension waits for a stale `lock` baton forever.
    return name == 'lock' or name.endswith('.lock')


def ignore_locks(directory, names):
    return {name for name in names if skipped(name)}


def files(root):
    """Relative path -> (size, mtime) of every publishable file; a rebuild in place changes the stamp."""
    return {str(path.relative_to(root)): (stat.st_size, stat.st_mtime_ns)
            for path in root.rglob('*')
            if not skipped(path.name) and not path.is_symlink() and path.is_file()
            for stat in [path.stat()]}


def replace_copy(source, destination):
    # The destination may be a hard link into an older snapshot: replace it, never write through it.
    if os.path.lexists(destination):
        os.unlink(destination)
    return shutil.copy2(source, destination, follow_symlinks=False)


def toolchain():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    try:
        versions['nvcc'] = subprocess.run(['nvcc', '--version'], capture_output=True, text=True,
                                          check=True).stdout.strip().splitlines()[-1]
    except (OSError, subprocess.CalledProcessError, IndexError):
        versions['nvcc'] = os.environ.get('CUDA_VERSION', '')
    return versions


class KernelCache:
    def __init__(self, root, say, local=LOCAL_ROOT, versions=None):
        self.versions = toolchain() if versions is None else versions
        key = hashlib.sha256(json.dumps(self.versions, sort_keys=True).encode()).hexdigest()[:16]
        self.root = Path(root) / key
        self.say = say
        self.local = local
        self.seeded = {}

    def prepare(self):
        """Create the workers' local cache directory, seeded from the current snapshot if there is one."""
        shutil.rmtree(self.local, ignore_errors=True)
        current = self.root / 'current'
        if current.exists():
            snapshot = current.resolve()
            began = time.monotonic()
            try:
                shutil.copytree(snapshot, self.local, symlinks=True, ignore=ignore_locks)
                self.seeded = files(self.local)
                self.say(f'Kernel cache: seeded {len(self.seeded)} files from {snapshot} '
                         f'in {time.monotonic() - began:.1f} s')
            except OSError as error:
                self.say(f'Kernel cache: cannot seed from {snapshot} ({error}); building every kernel')
                shutil.rmtree(self.local, ignore_errors=True)
                self.seeded = {}
        else:
            self.say(f'Kernel cache: no snapshot in {self.root}; building every kernel')
        self.local.mkdir(parents=True, exist_ok=True)
        return self.local

    def publish(self):
        """Publish the files this start added or rebuilt over the current snapshot; never raises."""
        try:
            changed = [path for path, stamp in files(self.local).items() if self.seeded.get(path) != stamp]
            if not changed:
                self.say('Kernel cache: no new or rebuilt files; snapshot unchanged')
                return
            began = time.monotonic()
            snapshots = self.root / 'snapshots'
            snapshots.mkdir(parents=True, exist_ok=True)
            (self.root / 'toolchain.json').write_text(json.dumps(self.versions, indent=2, sort_keys=True) + '\n')
            # Sorts by creation time; the random suffix keeps concurrent publishers apart.
            name = (f'{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%S%fZ}-{socket.gethostname()}-'
                    f'{uuid.uuid4().hex[:8]}')
            incoming = self.root / f'.incoming-{name}'
            current = self.root / 'current'
            if current.exists():
                # The newest snapshot, which another start may have published since this one was seeded, plus the
                # files this start added or rebuilt.
                shutil.copytree(current.resolve(), incoming, symlinks=True, copy_function=os.link)
                for path in changed:
                    target = incoming / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    replace_copy(self.local / path, target)
            else:
                shutil.copytree(self.local, incoming, symlinks=True, ignore=ignore_locks)
            os.rename(incoming, snapshots / name)
            link = self.root / f'.current-{name}'
            link.symlink_to(Path('snapshots') / name)
            os.replace(link, current)
            self.say(f'Kernel cache: published {len(changed)} new or rebuilt files as {snapshots / name} '
                     f'in {time.monotonic() - began:.1f} s')
            self.prune()
        except Exception as error:
            self.say(f'Kernel cache: publish failed ({error!r}); the server is unaffected')

    def prune(self):
        snapshots = self.root / 'snapshots'
        current = (self.root / 'current').resolve()
        for old in sorted(snapshots.iterdir())[:-KEEP_SNAPSHOTS]:
            if old.resolve() != current:
                shutil.rmtree(old, ignore_errors=True)
        for incoming in self.root.glob('.incoming-*'):
            if time.time() - incoming.stat().st_mtime > STALE_INCOMING_SECONDS:
                shutil.rmtree(incoming, ignore_errors=True)
