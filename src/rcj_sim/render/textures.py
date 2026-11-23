"""Procedural PBR material textures, 4K disk/memory cache, and 2027 RCJ victim card generators."""

from __future__ import annotations
from dataclasses import dataclass
import hashlib
import os
import threading
from pathlib import Path
from typing import Any, Callable
import numpy as np
import OpenEXR
from PIL import Image, ImageDraw
from ..core.maze_schema import VictimSpec

_ROOT_DIR = Path(__file__).resolve().parents[3]
_PBR_CACHE_DIR = _ROOT_DIR / ".cache" / "pbr_cache"

# In-memory cache of decoded raw 4K plywood maps so white_painted=True/False never decode EXRs twice
_RAW_PLYWOOD_CACHE: dict[
    tuple[str, int, tuple[tuple[str, int, int], ...]],
    tuple[np.ndarray, np.ndarray, np.ndarray],
] = {}


@dataclass
class PBRTextureSet:
    albedo: np.ndarray     # (H, W, 4) uint8 RGBA
    roughness: np.ndarray  # (H, W) uint8
    normal: np.ndarray     # (H, W, 3) uint8 RGB tangent-space


class PBRMaterialCache:
    """Lazy GPU material preset cache so unused 4K presets avoid startup CPU/VRAM cost."""

    def __init__(self) -> None:
        self._factories: dict[Any, tuple[Callable[[], PBRTextureSet], float, bool]] = {}
        self._materials: dict[Any, Any] = {}
        self._prefetched: dict[Any, PBRTextureSet] = {}
        self._lock = threading.Lock()

    def register(
        self,
        key: Any,
        loader: Callable[[], PBRTextureSet],
        metallic: float = 0.0,
        repeat: bool = True,
    ) -> None:
        self._factories[key] = (loader, metallic, repeat)

    def get(self, key: Any, renderer: Any) -> Any:
        mat = self._materials.get(key)
        if mat is not None:
            return mat
        loader, metallic, repeat = self._factories[key]
        with self._lock:
            pbr = self._prefetched.pop(key, None)
        if pbr is None:
            pbr = loader()
        mat = renderer.upload_material(pbr, metallic=metallic, repeat=repeat)
        self._materials[key] = mat
        return mat

    def prefetch(self, key: Any) -> None:
        """Run the (CPU-only) loader ahead of :meth:`get` on any thread, so ``get`` only uploads."""
        with self._lock:
            if key in self._materials or key in self._prefetched or key not in self._factories:
                return
            loader = self._factories[key][0]
        pbr = loader()
        with self._lock:
            self._prefetched.setdefault(key, pbr)

    def is_registered(self, key: Any) -> bool:
        return key in self._factories

    def is_loaded(self, key: Any) -> bool:
        return key in self._materials

    def release(self) -> None:
        for mat in self._materials.values():
            try:
                mat.release()
            except Exception:
                pass
        self._materials.clear()
        self._prefetched.clear()


def _source_signature(paths: list[Path]) -> tuple[tuple[str, int, int], ...]:
    sig: list[tuple[str, int, int]] = []
    for p in paths:
        if p.exists():
            st = p.stat()
            sig.append((p.name, int(st.st_mtime_ns), int(st.st_size)))
    return tuple(sig)


def _pbr_cache_path(tag: str, sig: tuple[tuple[str, int, int], ...], extra: str) -> Path:
    h = hashlib.sha256()
    h.update(tag.encode("utf-8"))
    h.update(extra.encode("utf-8"))
    for name, mtime_ns, size in sig:
        h.update(f"|{name}:{mtime_ns}:{size}".encode("utf-8"))
    return _PBR_CACHE_DIR / f"{tag}_{h.hexdigest()[:16]}.npz"


def _load_pbr_cache(cache_path: Path) -> PBRTextureSet | None:
    if not cache_path.exists():
        return None
    try:
        with np.load(cache_path) as data:
            return PBRTextureSet(
                albedo=np.ascontiguousarray(data["albedo"], dtype=np.uint8),
                roughness=np.ascontiguousarray(data["roughness"], dtype=np.uint8),
                normal=np.ascontiguousarray(data["normal"], dtype=np.uint8),
            )
    except Exception:
        return None


def _save_pbr_cache(cache_path: Path, pbr: PBRTextureSet) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(".tmp.npz")
        with open(tmp_path, "wb") as f:
            np.savez(f, albedo=pbr.albedo, roughness=pbr.roughness, normal=pbr.normal)
        os.replace(tmp_path, cache_path)
    except Exception:
        pass


def _height_to_normal(height: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """Convert a 2D float32 heightmap [0..1] into a tangent-space RGB normal map."""
    gx = np.gradient(height, axis=1) * strength
    gy = np.gradient(height, axis=0) * strength
    nx = -gx
    ny = -gy
    nz = np.ones_like(height)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx /= norm
    ny /= norm
    nz /= norm
    rgb = np.stack([(nx * 0.5 + 0.5), (ny * 0.5 + 0.5), (nz * 0.5 + 0.5)], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


_NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "black": (30, 30, 30),
    "red": (211, 47, 47),
    "yellow": (251, 192, 45),
    "green": (56, 142, 60),
    "blue": (25, 118, 210),
    "white": (245, 245, 245),
}


def _hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    key = hex_str.strip().lower()
    if key in _NAMED_COLORS:
        return _NAMED_COLORS[key]
    h = key.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) >= 6:
        try:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        except ValueError:
            pass
    return (40, 40, 40)


def _decode_raw_plywood_4k(
    textures_dir: Path, max_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    diff_path = textures_dir / "plywood_diff_4k.jpg"
    nor_path = textures_dir / "plywood_nor_gl_4k.exr"
    rough_path = textures_dir / "plywood_rough_4k.exr"
    if not (diff_path.exists() and nor_path.exists() and rough_path.exists()):
        return None

    sig = _source_signature([diff_path, nor_path, rough_path])
    mem_key = (str(textures_dir.resolve()), max_size, sig)
    cached = _RAW_PLYWOOD_CACHE.get(mem_key)
    if cached is not None:
        return cached

    with Image.open(diff_path) as im_d:
        diff_img = im_d.convert("RGBA")
        if max(diff_img.width, diff_img.height) > max_size:
            diff_img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        albedo = np.array(diff_img, dtype=np.uint8)

    with OpenEXR.File(str(nor_path)) as f:
        nor_f = f.channels()["RGB"].pixels.astype(np.float32)
    nor_u8 = np.clip(nor_f * 255.0, 0, 255).astype(np.uint8)
    nor_img = Image.fromarray(nor_u8, mode="RGB")
    if nor_img.width > max_size:
        nor_img = nor_img.resize((max_size, max_size), Image.Resampling.BILINEAR)
    normal = np.array(nor_img, dtype=np.uint8)

    with OpenEXR.File(str(rough_path)) as f:
        rough_f = f.channels()["Y"].pixels.astype(np.float32)
    rough_u8 = np.clip(rough_f * 255.0, 20, 255).astype(np.uint8)
    rough_img = Image.fromarray(rough_u8, mode="L")
    if rough_img.width > max_size:
        rough_img = rough_img.resize((max_size, max_size), Image.Resampling.BILINEAR)
    roughness = np.array(rough_img, dtype=np.uint8)

    _RAW_PLYWOOD_CACHE[mem_key] = (albedo, normal, roughness)
    return albedo, normal, roughness


def load_plywood_4k_pbr(
    textures_dir: Path, white_painted: bool = True, max_size: int = 2048
) -> PBRTextureSet:
    """Load 4K plywood PBR maps (JPG diffuse + EXR GL normal & roughness) with disk & RAM caching.

    When white_painted=True, applies a matte/satin white competition paint coat
    while preserving the real 4K wood grain relief and subtle grain bleed-through.
    """
    diff_path = textures_dir / "plywood_diff_4k.jpg"
    nor_path = textures_dir / "plywood_nor_gl_4k.exr"
    rough_path = textures_dir / "plywood_rough_4k.exr"
    if not (diff_path.exists() and nor_path.exists() and rough_path.exists()):
        return generate_white_wall_pbr(size=512)

    sig = _source_signature([diff_path, nor_path, rough_path])
    cache_path = _pbr_cache_path(
        "plywood_4k", sig, f"wp={int(white_painted)}:sz={max_size}"
    )
    disk_hit = _load_pbr_cache(cache_path)
    if disk_hit is not None:
        return disk_hit

    raw = _decode_raw_plywood_4k(textures_dir, max_size)
    if raw is None:
        return generate_white_wall_pbr(size=512)
    raw_albedo, raw_normal, raw_roughness = raw
    albedo = raw_albedo.copy()
    normal = raw_normal.copy()
    roughness = raw_roughness.copy()

    if white_painted:
        # White competition paint over real plywood: preserve subtle luminance grain
        lum = (
            0.299 * albedo[..., 0].astype(np.float32)
            + 0.587 * albedo[..., 1].astype(np.float32)
            + 0.114 * albedo[..., 2].astype(np.float32)
        ) / 255.0
        lum_centered = lum - float(np.mean(lum))
        painted = np.clip(234.0 + lum_centered * 34.0, 200, 246)
        r_ch = painted.copy()
        g_ch = np.clip(painted + 1.0, 200, 247)
        b_ch = np.clip(painted - 2.0, 198, 244)

        # Non-periodic wall impurities: sparse Gaussian smudge patches + subtle scuffs
        rng = np.random.default_rng(77)
        h_sz, w_sz = albedo.shape[:2]
        yy, xx = np.mgrid[0:h_sz, 0:w_sz].astype(np.float32)

        # 1. Sparse, non-repeating soft smudge / grime patches
        rough_f = roughness.astype(np.float32)
        for _ in range(18):
            cx = float(rng.uniform(0.08, 0.92)) * w_sz
            cy = float(rng.uniform(0.12, 0.88)) * h_sz
            rx = float(rng.uniform(90.0, 260.0))
            ry = float(rng.uniform(60.0, 180.0))
            d2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
            patch = np.exp(-d2 * 1.8)
            tint = float(rng.uniform(3.0, 9.0))
            r_ch -= patch * tint
            g_ch -= patch * (tint * 1.04)
            b_ch -= patch * (tint * 1.12)
            rough_f += patch * float(rng.uniform(-18.0, 28.0))

        # 2. Sparse bumper scuff streaks (mainly lower half)
        for _ in range(14):
            cx = float(rng.uniform(0.06, 0.94)) * w_sz
            cy = float(rng.uniform(0.45, 0.94)) * h_sz
            rx = float(rng.uniform(22.0, 95.0))
            ry = float(rng.uniform(3.0, 10.0))
            ang = float(rng.uniform(-0.22, 0.22))
            dx = xx - cx
            dy = yy - cy
            ux = dx * np.cos(ang) + dy * np.sin(ang)
            uy = -dx * np.sin(ang) + dy * np.cos(ang)
            dist = np.sqrt((ux / rx) ** 2 + (uy / ry) ** 2)
            scuff = np.clip(1.0 - dist, 0.0, 1.0) ** 2.0
            strength = float(rng.uniform(8.0, 20.0))
            r_ch -= scuff * strength
            g_ch -= scuff * strength * 1.03
            b_ch -= scuff * strength * 1.08
            rough_f += scuff * float(rng.uniform(-28.0, 38.0))

        albedo[..., 0] = np.clip(r_ch, 160, 250).astype(np.uint8)
        albedo[..., 1] = np.clip(g_ch, 160, 250).astype(np.uint8)
        albedo[..., 2] = np.clip(b_ch, 158, 248).astype(np.uint8)
        roughness = np.clip(rough_f * 0.72 + 42.0, 35, 240).astype(np.uint8)

    result = PBRTextureSet(albedo=albedo, roughness=roughness, normal=normal)
    _save_pbr_cache(cache_path, result)
    return result


def load_plywood_4k_pair(
    textures_dir: Path, max_size: int = 2048
) -> tuple[PBRTextureSet, PBRTextureSet]:
    """Load both white-painted and raw 4K plywood PBR sets with a single EXR decode."""
    painted = load_plywood_4k_pbr(textures_dir, white_painted=True, max_size=max_size)
    raw = load_plywood_4k_pbr(textures_dir, white_painted=False, max_size=max_size)
    return painted, raw


def generate_white_wall_pbr(size: int = 256, seed: int = 42) -> PBRTextureSet:
    """Realistic white painted/melamine MDF wall PBR texture with subtle micro-grain."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size

    low_freq = 0.5 + 0.5 * (
        0.6 * np.sin(x * 2.0 * np.pi * 3.0 + 0.4) * np.cos(y * 2.0 * np.pi * 2.0)
        + 0.4 * np.sin(y * 2.0 * np.pi * 9.0)
    )
    fine_noise = rng.normal(0.0, 0.022, (size, size)).astype(np.float32)
    h = np.clip(0.55 + 0.12 * low_freq + fine_noise, 0.0, 1.0)

    base_rgb = np.array([234, 235, 232], dtype=np.float32)
    rgb = base_rgb[None, None, :] * (0.94 + 0.06 * h[..., None])

    edge_y = np.minimum(y, 1.0 - y)
    edge_ao = np.clip(edge_y / 0.05, 0.90, 1.0)
    rgb *= edge_ao[..., None]

    albedo = np.zeros((size, size, 4), dtype=np.uint8)
    albedo[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    albedo[..., 3] = 255

    roughness = np.clip((0.52 + 0.16 * (1.0 - h) + fine_noise * 0.4) * 255.0, 60, 255).astype(
        np.uint8
    )
    normal = _height_to_normal(h, strength=0.9)
    return PBRTextureSet(albedo=albedo, roughness=roughness, normal=normal)


def generate_plaster_wall_pbr(size: int = 512, seed: int = 99) -> PBRTextureSet:
    """Textured white plaster/foamboard competition wall PBR."""
    rng = np.random.default_rng(seed)
    coarse = rng.normal(0.0, 1.0, (size // 4, size // 4)).astype(np.float32)
    coarse_up = np.array(
        Image.fromarray(np.clip((coarse * 0.25 + 0.5) * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
            (size, size), Image.Resampling.BICUBIC
        ),
        dtype=np.float32,
    ) / 255.0
    fine = rng.normal(0.0, 0.03, (size, size)).astype(np.float32)
    h = np.clip(coarse_up * 0.75 + 0.15 + fine, 0.0, 1.0)

    rgb = np.full((size, size, 3), 232.0, dtype=np.float32) * (0.93 + 0.07 * h[..., None])
    albedo = np.zeros((size, size, 4), dtype=np.uint8)
    albedo[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    albedo[..., 3] = 255
    roughness = np.clip((0.78 + 0.15 * (1.0 - h)) * 255.0, 120, 250).astype(np.uint8)
    normal = _height_to_normal(h, strength=1.8)
    return PBRTextureSet(albedo=albedo, roughness=roughness, normal=normal)


def generate_alu_extrusion_pbr(
    size: int = 256, seed: int = 19, dark: bool = False
) -> PBRTextureSet:
    """Brushed anodized aluminum (silver or black) PBR texture for 2020 extrusion profiles."""
    rng = np.random.default_rng(seed)

    col_noise = rng.normal(0.0, 0.028, (1, size)).astype(np.float32)
    fine_noise = rng.normal(0.0, 0.010, (size, size)).astype(np.float32)
    h = np.clip(0.65 + col_noise + fine_noise, 0.0, 1.0)

    base = (42.0, 44.0, 48.0) if dark else (202.0, 206.0, 212.0)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    rgb[..., 0] = base[0] + col_noise * 130.0 + fine_noise * 35.0
    rgb[..., 1] = base[1] + col_noise * 130.0 + fine_noise * 35.0
    rgb[..., 2] = base[2] + col_noise * 130.0 + fine_noise * 35.0

    albedo = np.zeros((size, size, 4), dtype=np.uint8)
    albedo[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    albedo[..., 3] = 255

    base_r = 0.34 if dark else 0.27
    rough_arr = np.full((size, size), base_r, dtype=np.float32) + col_noise * 0.45
    roughness = np.clip(rough_arr * 255.0, 35, 190).astype(np.uint8)
    normal = _height_to_normal(h, strength=1.1)
    return PBRTextureSet(albedo=albedo, roughness=roughness, normal=normal)


def load_alu_4k_pbr(root_dir: Path, max_size: int = 2048) -> PBRTextureSet:
    """Load 4K aluminum PBR maps (diffuse, AO, normal, specular->roughness) with disk cache."""
    diff_p = root_dir / "4K-aluminium_1-diffuse.jpg"
    ao_p = root_dir / "4K-aluminium_1-ao.jpg"
    nrm_p = root_dir / "4K-aluminium_1-normal.jpg"
    spec_p = root_dir / "4K-aluminium_1-specular.jpg"
    if not (diff_p.exists() and nrm_p.exists() and spec_p.exists()):
        return generate_alu_extrusion_pbr()

    sig = _source_signature([diff_p, ao_p, nrm_p, spec_p])
    cache_path = _pbr_cache_path("alu_4k", sig, f"sz={max_size}")
    disk_hit = _load_pbr_cache(cache_path)
    if disk_hit is not None:
        return disk_hit

    def load_resized(p: Path, mode: str) -> np.ndarray:
        with Image.open(p) as im:
            img = im.convert(mode)
            if max(img.width, img.height) > max_size:
                img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            return np.array(img)

    albedo = load_resized(diff_p, "RGBA")
    if ao_p.exists():
        ao = load_resized(ao_p, "L").astype(np.float32) / 255.0
        ao_factor = (0.50 + 0.50 * ao)[..., None]
        albedo[..., :3] = np.clip(albedo[..., :3].astype(np.float32) * ao_factor, 0, 255).astype(
            np.uint8
        )

    normal = load_resized(nrm_p, "RGB")
    spec = load_resized(spec_p, "L").astype(np.float32) / 255.0
    roughness = np.clip((0.78 - spec * 0.56) * 255.0, 28, 225).astype(np.uint8)
    result = PBRTextureSet(albedo=albedo, roughness=roughness, normal=normal)
    _save_pbr_cache(cache_path, result)
    return result


def load_alu_metal009_4k_pbr(root_dir: Path, max_size: int = 2048) -> PBRTextureSet:
    """Load 4K Metal009 PBR maps (Color, NormalGL, Roughness) from aluminium2/ with disk cache."""
    col_p = root_dir / "Metal009_4K-JPG_Color.jpg"
    nrm_p = root_dir / "Metal009_4K-JPG_NormalGL.jpg"
    rgh_p = root_dir / "Metal009_4K-JPG_Roughness.jpg"
    if not (col_p.exists() and nrm_p.exists() and rgh_p.exists()):
        return generate_alu_extrusion_pbr()

    sig = _source_signature([col_p, nrm_p, rgh_p])
    cache_path = _pbr_cache_path("alu_metal009_4k", sig, f"sz={max_size}")
    disk_hit = _load_pbr_cache(cache_path)
    if disk_hit is not None:
        return disk_hit

    def load_resized(p: Path, mode: str) -> np.ndarray:
        with Image.open(p) as im:
            img = im.convert(mode)
            if max(img.width, img.height) > max_size:
                img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            return np.array(img)

    albedo = load_resized(col_p, "RGBA")
    normal = load_resized(nrm_p, "RGB")
    roughness = load_resized(rgh_p, "L")
    result = PBRTextureSet(albedo=albedo, roughness=roughness, normal=normal)
    _save_pbr_cache(cache_path, result)
    return result


def generate_floor_tile_pbr(floor_type: str, size: int = 256, seed: int = 7) -> PBRTextureSet:
    """Matte competition floor tile PBR texture with subtle seams and surface micro-texture."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 0.015, (size, size)).astype(np.float32)

    palette = {
        "white": (np.array([236, 238, 240], dtype=np.float32), 0.52),
        "white_gloss": (np.array([240, 242, 244], dtype=np.float32), 0.22),
        "white_scuffed": (np.array([228, 229, 227], dtype=np.float32), 0.64),
        "silver": (np.array([196, 203, 212], dtype=np.float32), 0.22),
        "blue": (np.array([42, 104, 198], dtype=np.float32), 0.45),
        "red": (np.array([196, 46, 46], dtype=np.float32), 0.46),
        "black": (np.array([20, 22, 26], dtype=np.float32), 0.85),
        "ramp": (np.array([214, 216, 219], dtype=np.float32), 0.62),
    }
    base_rgb, base_rough = palette.get(floor_type, palette["white"])

    h = np.full((size, size), 0.6, dtype=np.float32) + noise

    seam = 4
    seam_mask = np.zeros((size, size), dtype=bool)
    seam_mask[:seam, :] = True
    seam_mask[-seam:, :] = True
    seam_mask[:, :seam] = True
    seam_mask[:, -seam:] = True
    h[seam_mask] -= 0.28

    rgb = np.broadcast_to(base_rgb, (size, size, 3)).copy()
    rgb += noise[..., None] * 60.0
    rgb[seam_mask] *= 0.78

    if floor_type == "ramp":
        y = np.arange(size, dtype=np.float32)[:, None]
        ridges = 0.06 * np.sin(y / size * 2.0 * np.pi * 24.0)
        h += ridges
        rgb += ridges[..., None] * 45.0

    if floor_type == "silver":
        sparkle = rng.uniform(-12.0, 12.0, (size, size, 1)).astype(np.float32)
        rgb += sparkle

    albedo = np.zeros((size, size, 4), dtype=np.uint8)
    albedo[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    albedo[..., 3] = 255

    rough_arr = np.full((size, size), base_rough, dtype=np.float32) + noise * 0.8
    rough_arr[seam_mask] = min(0.95, base_rough + 0.25)
    roughness = np.clip(rough_arr * 255.0, 15, 255).astype(np.uint8)
    normal = _height_to_normal(h, strength=1.8)
    return PBRTextureSet(albedo=albedo, roughness=roughness, normal=normal)


def generate_victim_pbr(victim: VictimSpec, size: int = 256) -> PBRTextureSet:
    """Render a crisp supersampled 2027 Smiley or 5-ring Cognitive Target victim card."""
    ss = size * 2

    if victim.type == "cognitive":
        img = Image.new("RGBA", (ss, ss), (245, 245, 245, 255))
        draw = ImageDraw.Draw(img)
        cx, cy = ss // 2, ss // 2
        max_r = int(ss * 0.44)
        n_rings = 4 if victim.subtype == "fake_4ring" else (max(1, min(5, len(victim.rings))) if victim.rings else 5)
        rings = victim.rings[:n_rings] if victim.rings else [
            "#d32f2f", "#fbc02d", "#388e3c", "#1976d2", "#212121"
        ][:n_rings]
        step = max_r / max(n_rings, 1)
        for i, hex_col in enumerate(rings):
            r = max(3, int(round(max_r - i * step)))
            col = _hex_to_rgb(hex_col)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col + (255,))
    else:
        st = victim.style
        bg = _hex_to_rgb(st.bg_color)
        fg = _hex_to_rgb(st.stroke_color)
        sw = max(2, int(round(st.stroke_width * (ss / 128.0))))

        is_valid_smiley = not victim.subtype.startswith("fake")
        card_bg = (245, 245, 245) if is_valid_smiley else bg
        img = Image.new("RGBA", (ss, ss), card_bg + (255,))
        draw = ImageDraw.Draw(img)
        cx, cy = ss // 2, ss // 2
        r = int(ss * 0.38)

        if victim.subtype == "fake_tape":
            draw.line([cx - r, cy - r, cx + r, cy + r], fill=fg + (255,), width=sw * 2)
            draw.line([cx - r, cy + r, cx + r, cy - r], fill=fg + (255,), width=sw * 2)
        elif victim.subtype == "fake_scribble":
            pts = [
                (cx - r, cy - r // 2), (cx - r // 3, cy + r // 2),
                (cx, cy - r // 2), (cx + r // 2, cy + r // 3), (cx + r, cy - r // 4),
            ]
            draw.line(pts, fill=fg + (255,), width=sw)
        elif victim.subtype in ("fake_letter_H", "fake_letter_S", "fake_letter_U", "fake_letter_A", "fake_letter_X"):
            letter = victim.subtype[-1]
            lw = max(sw * 2, int(ss * 0.08))
            lx0, lx1 = cx - int(r * 0.55), cx + int(r * 0.55)
            ly0, ly1 = cy - int(r * 0.70), cy + int(r * 0.70)
            if letter == "H":
                draw.line([(lx0, ly0), (lx0, ly1)], fill=fg + (255,), width=lw)
                draw.line([(lx1, ly0), (lx1, ly1)], fill=fg + (255,), width=lw)
                draw.line([(lx0, cy), (lx1, cy)], fill=fg + (255,), width=lw)
            elif letter == "U":
                draw.line([(lx0, ly0), (lx0, cy + int(r * 0.2))], fill=fg + (255,), width=lw)
                draw.line([(lx1, ly0), (lx1, cy + int(r * 0.2))], fill=fg + (255,), width=lw)
                draw.arc([lx0, cy - int(r * 0.35), lx1, ly1], start=0, end=180, fill=fg + (255,), width=lw)
            elif letter == "A":
                draw.line([(cx, ly0), (lx0, ly1)], fill=fg + (255,), width=lw)
                draw.line([(cx, ly0), (lx1, ly1)], fill=fg + (255,), width=lw)
                draw.line([(cx - int(r * 0.32), cy + int(r * 0.15)), (cx + int(r * 0.32), cy + int(r * 0.15))], fill=fg + (255,), width=lw)
            elif letter == "X":
                draw.line([(lx0, ly0), (lx1, ly1)], fill=fg + (255,), width=lw)
                draw.line([(lx0, ly1), (lx1, ly0)], fill=fg + (255,), width=lw)
            else:  # S
                mid_y = cy
                draw.arc([lx0, ly0, lx1, mid_y + lw // 2], start=110, end=340, fill=fg + (255,), width=lw)
                draw.arc([lx0, mid_y - lw // 2, lx1, ly1], start=290, end=160, fill=fg + (255,), width=lw)
        elif victim.subtype == "fake_triangle":
            pts = [(cx, cy - r), (cx + r, cy + int(r * 0.8)), (cx - r, cy + int(r * 0.8))]
            draw.polygon(pts, outline=fg + (255,), width=sw)
        elif victim.subtype == "fake_square":
            draw.rectangle([cx - r, cy - r, cx + r, cy + r], outline=fg + (255,), width=sw)
        elif victim.subtype == "fake_diamond":
            pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
            draw.polygon(pts, fill=fg + (255,))
        elif victim.subtype == "fake_rect_grid":
            draw.rectangle([cx - r, cy - r, cx + r, cy + r], outline=fg + (255,), width=sw)
            draw.rectangle([cx - int(r * 0.55), cy - int(r * 0.55), cx + int(r * 0.55), cy + int(r * 0.55)], outline=fg + (255,), width=max(2, sw // 2))
            draw.line([cx - r, cy, cx + r, cy], fill=fg + (255,), width=max(2, sw // 2))
        elif victim.subtype == "fake_multi_dots":
            prng = np.random.default_rng(sum(ord(c) for c in victim.id) + 17)
            for _ in range(9):
                dx = int(prng.integers(-int(r * 0.75), int(r * 0.75)))
                dy = int(prng.integers(-int(r * 0.75), int(r * 0.75)))
                dr = int(prng.integers(max(4, r // 10), max(8, r // 4)))
                draw.ellipse([cx + dx - dr, cy + dy - dr, cx + dx + dr, cy + dy + dr], fill=fg + (255,))
        elif victim.subtype == "fake_noise":
            prng = np.random.default_rng(sum(ord(c) for c in victim.id) + 99)
            for _ in range(14):
                x0 = int(cx + prng.integers(-r, r))
                y0 = int(cy + prng.integers(-r, r))
                x1 = int(cx + prng.integers(-r, r))
                y1 = int(cy + prng.integers(-r, r))
                draw.line([(x0, y0), (x1, y1)], fill=fg + (255,), width=max(2, int(prng.integers(2, max(4, sw)))))
            for _ in range(18):
                bx = int(cx + prng.integers(-r, r))
                by = int(cy + prng.integers(-r, r))
                br = int(prng.integers(2, max(4, r // 8)))
                draw.ellipse([bx - br, by - br, bx + br, by + br], fill=fg + (255,))
        elif victim.subtype == "fake_ring_noise":
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=fg + (255,), width=sw)
            r2 = int(r * 0.56)
            draw.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], outline=fg + (255,), width=max(2, sw // 2))
            draw.line([cx - r, cy, cx + r, cy], fill=fg + (255,), width=max(2, sw // 2))
        else:
            fill_col = (bg + (255,)) if is_valid_smiley else None
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill_col, outline=fg + (255,), width=sw)

            if victim.subtype == "fake_empty":
                pass
            elif victim.subtype == "fake_x_eyes":
                ex_off = int(r * 0.36)
                ey = cy - int(r * 0.22)
                er = max(5, int(r * 0.14))
                for sign in (-1, 1):
                    ex = cx + sign * ex_off
                    draw.line([ex - er, ey - er, ex + er, ey + er], fill=fg + (255,), width=sw)
                    draw.line([ex - er, ey + er, ex + er, ey - er], fill=fg + (255,), width=sw)
                draw.line([cx - int(r * 0.4), cy + int(r * 0.32), cx + int(r * 0.4), cy + int(r * 0.32)], fill=fg + (255,), width=sw)
            else:
                ex_off = int(r * 0.34)
                ey = cy - int(r * 0.24)
                er = max(4, int(r * 0.13))
                for sign in (-1, 1):
                    ex = cx + sign * ex_off
                    if st.eye_shape == "oval":
                        ew = max(4, int(r * 0.125))
                        eh = max(6, int(r * 0.23))
                        draw.ellipse([ex - ew, ey - eh, ex + ew, ey + eh], fill=fg + (255,))
                    elif st.eye_shape == "arc":
                        draw.arc([ex - er, ey - er, ex + er, ey + er], start=190, end=350, fill=fg + (255,), width=sw)
                    elif st.eye_shape == "dot":
                        dr = max(3, int(er * 0.65))
                        draw.ellipse([ex - dr, ey - dr, ex + dr, ey + dr], fill=fg + (255,))
                    else:
                        draw.ellipse([ex - er, ey - er, ex + er, ey + er], fill=fg + (255,))

                mr_x = int(r * 0.62)
                if victim.subtype == "happy":
                    draw.arc([cx - mr_x, cy - int(r * 0.50), cx + mr_x, cy + int(r * 0.58)], start=30, end=150, fill=fg + (255,), width=sw)
                elif victim.subtype == "sad":
                    draw.arc([cx - mr_x, cy + int(r * 0.12), cx + mr_x, cy + int(r * 1.16)], start=210, end=330, fill=fg + (255,), width=sw)
                else:
                    draw.line([cx - int(r * 0.52), cy + int(r * 0.34), cx + int(r * 0.52), cy + int(r * 0.34)], fill=fg + (255,), width=sw)

        if abs(victim.rotation_deg) > 0.1:
            img = img.rotate(-victim.rotation_deg, resample=Image.Resampling.BICUBIC, fillcolor=card_bg + (255,))

    draw_border = ImageDraw.Draw(img)
    draw_border.rectangle([0, 0, ss - 1, ss - 1], outline=(180, 180, 180, 255), width=4)

    img = img.resize((size, size), Image.Resampling.LANCZOS)
    albedo = np.array(img, dtype=np.uint8)
    rough_val = 0.24 + (sum(ord(c) for c in victim.id) % 31) * 0.01
    roughness = np.full((size, size), int(rough_val * 255), dtype=np.uint8)
    normal = np.zeros((size, size, 3), dtype=np.uint8)
    normal[..., 0] = 128
    normal[..., 1] = 128
    normal[..., 2] = 255
    return PBRTextureSet(albedo=albedo, roughness=roughness, normal=normal)
