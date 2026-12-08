"""LSB Steganography with optional AES-256-GCM payload encryption for clinical records.

Implements lossless Red-channel Least Significant Bit (LSB) steganography faithful to
the project's notebook design, upgraded with:
- Structured binary header (magic bytes + flags + payload length) for exact UTF-8 integrity
- Optional AES-256-GCM authenticated encryption derived from a user passphrase (PBKDF2-SHA256)
- Explicit capacity verification prior to embedding
- Image fidelity metrics (PSNR, max pixel delta, modified pixel count)
- Backward-compatible decoding for legacy `[END]`-delimited payloads from the notebook
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import struct
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from PIL import Image

MAGIC_HEADER = b"ALZ2"  # 4 bytes
FLAG_PLAINTEXT = 0
FLAG_AES256_GCM = 1
HEADER_STRUCT = struct.Struct(">4sBI")  # magic (4B), flag (1B), payload_len (4B) = 9 bytes
SALT_LEN = 16
NONCE_LEN = 12
PBKDF2_ITERATIONS = 200_000


@dataclass
class EncodeResult:
    stego_image: Image.Image
    stego_png_bytes: bytes
    encrypted: bool
    payload_bytes: int
    capacity_bytes: int
    utilization_pct: float
    modified_pixels: int
    max_pixel_diff: int
    psnr_db: float


@dataclass
class DecodeResult:
    message: str
    encrypted: bool
    format_version: str


def _derive_aes256_key(passphrase: str, salt: bytes) -> bytes:
    """Derive a 256-bit symmetric key from a passphrase using PBKDF2-HMAC-SHA256."""
    return hashlib.pbkdf2_hmac(
        "sha256",
        passphrase.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
        dklen=32,
    )


def encrypt_payload(plaintext: str, passphrase: str) -> bytes:
    """Encrypt UTF-8 text with AES-256-GCM. Returns salt || nonce || ciphertext+tag."""
    salt = os.urandom(SALT_LEN)
    nonce = os.urandom(NONCE_LEN)
    key = _derive_aes256_key(passphrase, salt)
    aesgcm = AESGCM(key)
    ciphertext = aesgcm.encrypt(nonce, plaintext.encode("utf-8"), associated_data=MAGIC_HEADER)
    return salt + nonce + ciphertext


def decrypt_payload(blob: bytes, passphrase: str) -> str:
    """Decrypt salt || nonce || ciphertext+tag using AES-256-GCM."""
    if len(blob) < SALT_LEN + NONCE_LEN + 16:
        raise ValueError("Payload terenkripsi rusak atau tidak lengkap.")
    salt = blob[:SALT_LEN]
    nonce = blob[SALT_LEN : SALT_LEN + NONCE_LEN]
    ciphertext = blob[SALT_LEN + NONCE_LEN :]
    key = _derive_aes256_key(passphrase, salt)
    aesgcm = AESGCM(key)
    try:
        plaintext_bytes = aesgcm.decrypt(nonce, ciphertext, associated_data=MAGIC_HEADER)
    except InvalidTag as exc:
        raise ValueError("Passphrase salah atau data steganografi telah termodifikasi/rusak.") from exc
    return plaintext_bytes.decode("utf-8")


def get_image_capacity_bytes(image: Image.Image) -> int:
    """Return usable payload capacity (in bytes) using 1 LSB per pixel on the Red channel."""
    width, height = image.size
    total_bytes = (width * height) // 8
    return max(0, total_bytes - HEADER_STRUCT.size)


def create_synthetic_brain_scan(size: Tuple[int, int] = (256, 256)) -> Image.Image:
    """Generate a clean synthetic axial brain-phantom RGB image for clinical PoC demos."""
    width, height = size
    yy, xx = np.mgrid[0:height, 0:width]
    nx = (xx - width / 2.0) / (width / 2.0)
    ny = (yy - height / 2.0) / (height / 2.0)

    # Dark MRI background
    canvas = np.full((height, width), 14.0, dtype=np.float64)

    # Outer skull ellipse
    skull_r = (nx / 0.72) ** 2 + (ny / 0.84) ** 2
    brain_r = (nx / 0.63) ** 2 + (ny / 0.74) ** 2
    canvas = np.where((skull_r <= 1.0) & (brain_r > 1.0), 195.0, canvas)

    # Brain parenchyma with subtle cortical texture
    cortex_wave = 14.0 * np.sin(nx * 14.0) * np.cos(ny * 14.0)
    cortex_intensity = 122.0 + cortex_wave - 18.0 * brain_r
    canvas = np.where(brain_r <= 1.0, cortex_intensity, canvas)

    # Central longitudinal fissure
    fissure = (np.abs(nx) < 0.018) & (brain_r < 0.92)
    canvas = np.where(fissure, 36.0, canvas)

    # Bilateral ventricles (butterfly-like dark structures)
    vent_l = ((nx + 0.11) / 0.07) ** 2 + ((ny + 0.02) / 0.19) ** 2 <= 1.0
    vent_r = ((nx - 0.11) / 0.07) ** 2 + ((ny + 0.02) / 0.19) ** 2 <= 1.0
    canvas = np.where(vent_l | vent_r, 30.0, canvas)

    # Subtle radial vignette & clip
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    rgb = np.stack([canvas, canvas, canvas], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def _compute_psnr(orig_arr: np.ndarray, stego_arr: np.ndarray) -> float:
    mse = float(np.mean((orig_arr.astype(np.float64) - stego_arr.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def encode_message_to_image(
    cover_image: Image.Image,
    message: str,
    passphrase: Optional[str] = None,
) -> EncodeResult:
    """Embed text message into the Red-channel LSB of a lossless RGB PNG image.

    If `passphrase` is provided (non-empty), payload is encrypted with AES-256-GCM
    before LSB embedding.
    """
    if not message:
        raise ValueError("Pesan klinis tidak boleh kosong.")

    rgb_img = cover_image.convert("RGB")
    orig_arr = np.array(rgb_img, dtype=np.uint8)
    capacity_bytes = get_image_capacity_bytes(rgb_img)

    use_encryption = bool(passphrase and passphrase.strip())
    if use_encryption:
        payload = encrypt_payload(message, passphrase.strip())
        flag = FLAG_AES256_GCM
    else:
        payload = message.encode("utf-8")
        flag = FLAG_PLAINTEXT

    if len(payload) > capacity_bytes:
        raise ValueError(
            f"Ukuran payload ({len(payload)} byte) melebihi kapasitas gambar "
            f"({capacity_bytes} byte). Gunakan gambar beresolusi lebih besar."
        )

    packet = HEADER_STRUCT.pack(MAGIC_HEADER, flag, len(payload)) + payload
    bits = np.unpackbits(np.frombuffer(packet, dtype=np.uint8))

    stego_arr = orig_arr.copy()
    red_flat = stego_arr[:, :, 0].reshape(-1)
    red_flat[: len(bits)] = (red_flat[: len(bits)] & np.uint8(0xFE)) | bits
    stego_arr[:, :, 0] = red_flat.reshape(orig_arr.shape[:2])

    diff = np.abs(stego_arr.astype(np.int16) - orig_arr.astype(np.int16))
    modified_pixels = int(np.count_nonzero(diff[:, :, 0]))
    max_diff = int(diff.max())
    psnr_db = _compute_psnr(orig_arr, stego_arr)

    stego_image = Image.fromarray(stego_arr, mode="RGB")
    buf = io.BytesIO()
    stego_image.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    utilization_pct = (len(payload) / capacity_bytes * 100.0) if capacity_bytes > 0 else 0.0

    return EncodeResult(
        stego_image=stego_image,
        stego_png_bytes=png_bytes,
        encrypted=use_encryption,
        payload_bytes=len(payload),
        capacity_bytes=capacity_bytes,
        utilization_pct=round(utilization_pct, 2),
        modified_pixels=modified_pixels,
        max_pixel_diff=max_diff,
        psnr_db=round(psnr_db, 2) if math.isfinite(psnr_db) else float("inf"),
    )


def decode_message_from_image(
    stego_image: Image.Image,
    passphrase: Optional[str] = None,
) -> DecodeResult:
    """Extract clinical message from Red-channel LSB (supports ALZ2 + legacy [END])."""
    rgb_img = stego_image.convert("RGB")
    arr = np.array(rgb_img, dtype=np.uint8)
    red_lsb = (arr[:, :, 0].reshape(-1) & np.uint8(1)).astype(np.uint8)

    n_full_bytes = len(red_lsb) // 8
    raw_bytes = np.packbits(red_lsb[: n_full_bytes * 8]).tobytes()

    # Check modern ALZ2 structured header first
    if len(raw_bytes) >= HEADER_STRUCT.size and raw_bytes[:4] == MAGIC_HEADER:
        _, flag, payload_len = HEADER_STRUCT.unpack(raw_bytes[: HEADER_STRUCT.size])
        end_idx = HEADER_STRUCT.size + payload_len
        if end_idx > len(raw_bytes):
            raise ValueError("Header steganografi rusak: panjang payload melebihi ukuran gambar.")

        payload = raw_bytes[HEADER_STRUCT.size : end_idx]
        if flag == FLAG_AES256_GCM:
            if not passphrase or not passphrase.strip():
                raise ValueError(
                    "Payload ini terenkripsi dengan AES-256-GCM. Masukkan passphrase dekripsi."
                )
            text = decrypt_payload(payload, passphrase.strip())
            return DecodeResult(message=text, encrypted=True, format_version="ALZ2 (AES-256-GCM)")
        elif flag == FLAG_PLAINTEXT:
            return DecodeResult(
                message=payload.decode("utf-8"),
                encrypted=False,
                format_version="ALZ2 (Plaintext UTF-8)",
            )
        else:
            raise ValueError(f"Flag format steganografi tidak dikenal: {flag}")

    # Backward-compatible fallback for original notebook `[END]` format
    marker = b"[END]"
    idx = raw_bytes.find(marker)
    if idx != -1:
        legacy_text = raw_bytes[:idx].decode("utf-8", errors="replace")
        return DecodeResult(
            message=legacy_text,
            encrypted=False,
            format_version="Legacy Notebook ([END])",
        )

    raise ValueError(
        "Tidak ditemukan pesan steganografi yang valid di dalam gambar ini. "
        "Pastikan file adalah PNG lossless hasil penyisipan aplikasi atau notebook."
    )
