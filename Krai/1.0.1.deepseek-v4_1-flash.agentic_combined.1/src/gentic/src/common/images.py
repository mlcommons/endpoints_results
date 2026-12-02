"""images: the serving image GPU work runs in: a tag, or one built from a local vLLM source folder.

    --image TAG        ($GENTIC_IMAGE)       use this image
    --image-src PATH   ($GENTIC_IMAGE_SRC)   build it (once per source state) from a vLLM source folder, and use it
    --pin NAME         ($GENTIC_PIN)         a named engine build of the platform (common.platforms: nightly, v0.30.0,
                                             SGLang's builds); configs name theirs with launch.vllm_pin
    none of them                             the platform's default pin (nightly)

    benchmarking image --src PATH [--full] [--tag T]      build explicitly

A build from a source is fast by default: the platform's serving image with the source's vllm/ Python package copied
over the installed one. The compiled kernels (.so) stay the image's, so that is right when the source's csrc/ matches
the image's (a private copy with Python / Triton / config changes). --full builds with the source's own
docker/Dockerfile instead (everything compiled: hours). The image is tagged gentic-vllm:<source state> and labelled
with the source folder and commit; while the source does not change, the build is reused. When the kernel tools use
the same folder as their vLLM source (--image-src sets it), its commit is the pin.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess

from .platforms import platform

LABEL_SRC, LABEL_COMMIT = "gentic.vllm.src", "gentic.vllm.commit"
FAST_DOCKERFILE = """\
FROM {base}
COPY . {site}/vllm/
LABEL {label_src}="{src}" {label_commit}="{commit}"
"""


def add_arguments(p, default="the config's pin, else the platform's default pin"):
    g = p.add_argument_group(f"serving image (default: {default})")
    g.add_argument("--image", help="an image tag ($GENTIC_IMAGE)")
    g.add_argument("--image-src", metavar="PATH",
                   help="build the image from this vLLM source folder ($GENTIC_IMAGE_SRC); it is then also the vLLM "
                        "source the kernel tools edit")
    g.add_argument("--pin", help="a named engine build of the platform (vLLM or SGLang), e.g. nightly (default) or v0.30.0 ($GENTIC_PIN; "
                                 "configs: launch.vllm_pin)")
    return g


def chosen(args):
    """Whether the command line picks the image (--image, --image-src or --pin)."""
    return any(getattr(args, k, None) for k in ("image", "image_src", "pin"))


def pin_commit(pin):
    """The engine commit of a Pin: its own, else its Dockerfile's (ARG VLLM_COMMIT), else None."""
    from .paths import SRC_DIR, dockerfile_commit
    if pin.commit:
        return pin.commit
    return pin.dockerfile and dockerfile_commit(os.path.join(SRC_DIR, "benchmarking", "docker", pin.dockerfile)) or None


def commit_of(image):
    """The vLLM commit of an image: its pin's Dockerfile, else the gentic.vllm.commit label of an image built here,
    else None."""
    plat = platform()
    name = plat.pin_of(image)
    commit = name and pin_commit(plat.pins[name])
    if commit:
        return commit
    try:
        out = subprocess.run(["docker", "image", "inspect", image, "--format",
                              "{{index .Config.Labels \"%s\"}}" % LABEL_COMMIT], capture_output=True, text=True)
    except OSError:  # no docker here (login node)
        return None
    commit = out.stdout.strip() if out.returncode == 0 else ""
    return commit if re.fullmatch(r"[0-9a-f]{40}", commit) else None


def git(src, *args):
    out = subprocess.run(["git", "-C", src, *args], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def source_state(src):
    """(commit or None, a short hash of the source's current state, including uncommitted changes)."""
    commit = git(src, "rev-parse", "HEAD")
    h = hashlib.sha1()
    if commit:
        h.update(commit.encode())
        h.update((git(src, "status", "--porcelain", "--untracked-files=no", "--", "vllm") or "").encode())
        h.update((git(src, "diff", "HEAD", "--", "vllm") or "").encode())
    else:  # not a git checkout: the vllm/ tree's file names, sizes and times
        for dirpath, _, files in sorted(os.walk(os.path.join(src, "vllm"))):
            for f in sorted(files):
                if not f.endswith(".pyc"):
                    st = os.stat(os.path.join(dirpath, f))
                    h.update(f"{dirpath}/{f}:{st.st_size}:{int(st.st_mtime)}".encode())
    return commit, h.hexdigest()[:12]


def image_env(image, name):
    """An environment variable as the image sets it (e.g. its PYTHONPATH, to extend rather than replace), or ""."""
    try:
        out = subprocess.run(["docker", "image", "inspect", "-f", "{{range .Config.Env}}{{println .}}{{end}}", image],
                             capture_output=True, text=True)
    except FileNotFoundError:  # no docker here (CI): the image's own value cannot be read
        return ""
    for line in out.stdout.splitlines():
        if line.startswith(name + "="):
            return line[len(name) + 1:]
    return ""


def exists(tag):
    return subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0


def build(src, full=False, tag=None, log=print):
    """Build (or reuse) the serving image of a vLLM source folder; returns its tag."""
    src = os.path.abspath(src)
    if not os.path.isdir(os.path.join(src, "vllm")):
        raise FileNotFoundError(f"{src} is not a vLLM source folder (no vllm/ in it)")
    commit, state = source_state(src)
    tag = tag or f"gentic-vllm:{'full-' if full else ''}{state}"
    if exists(tag):
        log(f"[image] {tag} (built before from {src})")
        return tag
    plat = platform()
    if full:
        cmd = ["docker", "build", "-f", os.path.join(src, "docker", "Dockerfile"), "--target", "vllm-openai",
               "--label", f"{LABEL_SRC}={src}", "--label", f"{LABEL_COMMIT}={commit or ''}", "-t", tag, src]
        stdin = None
    else:
        cmd = ["docker", "build", "-f", "-", "-t", tag, os.path.join(src, "vllm")]
        stdin = FAST_DOCKERFILE.format(base=plat.serving_image, site=plat.site_packages, label_src=LABEL_SRC,
                                       label_commit=LABEL_COMMIT, src=src, commit=commit or "")
    log(f"[image] building {tag} from {src} ({'full' if full else 'fast: vllm/ over ' + plat.serving_image})")
    subprocess.run(cmd, input=stdin, text=True, check=True)
    return tag


def resolve(image=None, image_src=None, pin=None, log=print, plat=None, engine="vllm", pinned=None, pinned_image=None):
    """The image to run. The command line first (--image, else built from --image-src: vLLM only, else --pin's), then
    what the run pins (`pinned_image`: a preset's own image; `pinned`: a config's or preset's pin), and only then the
    environment ($GENTIC_IMAGE, $GENTIC_IMAGE_SRC, $GENTIC_PIN: a value left from another session never replaces a pin;
    the log says when one that would pick another image is ignored), else the engine's default pin on the platform."""
    from .engines import require_vllm
    plat = plat or platform()
    if image:
        return image
    if image_src:
        require_vllm(engine, "--image-src")
        return build(image_src, log=log)
    env = {k: os.environ.get(k) for k in ("GENTIC_IMAGE", "GENTIC_IMAGE_SRC", "GENTIC_PIN") if os.environ.get(k)}
    if pin or pinned_image or pinned:
        chosen = plat.image(pin, engine=engine) if pin else pinned_image or plat.image(pinned, engine=engine)
        name = pin or (None if pinned_image else pinned)
        other = [k for k, v in env.items() if v not in (chosen, name)]  # an equal value is not overridden
        if other:
            log(f"{', '.join('$' + k for k in other)} ignored: the run is pinned to {name or chosen} "
                f"({'--pin' if pin else 'its config'}; --image overrides)")
        return chosen
    if env.get("GENTIC_IMAGE"):
        log(f"image from $GENTIC_IMAGE: {env['GENTIC_IMAGE']}")
        return env["GENTIC_IMAGE"]
    if env.get("GENTIC_IMAGE_SRC"):
        require_vllm(engine, "$GENTIC_IMAGE_SRC")
        log(f"image built from $GENTIC_IMAGE_SRC: {env['GENTIC_IMAGE_SRC']}")
        return build(env["GENTIC_IMAGE_SRC"], log=log)
    return plat.image(env.get("GENTIC_PIN"), engine=engine)


def use_source(image_src):
    """--image-src also makes that folder the kernel tools' vLLM source (and its commit the pin)."""
    if image_src:
        os.environ["GENTIC_IMAGE_SRC"] = os.path.abspath(image_src)
