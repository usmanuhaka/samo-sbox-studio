"""Custom-S-Box AES-128 Cipher (Vectorized CTR + Fast CBC) & Authenticated SAMOIMG2 Container."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import numpy as np

from .gf256 import gf_mul, inverse_sbox

MUL = {
    k: np.array([gf_mul(x, k) for x in range(256)], dtype=np.uint8)
    for k in (2, 3, 9, 11, 13, 14)
}
RCON = [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]
SHIFT_IDX = np.array([r + 4 * ((c + r) % 4) for c in range(4) for r in range(4)], dtype=np.intp)
INV_SHIFT_IDX = np.argsort(SHIFT_IDX)

MAGIC_V2 = b"SAMOIMG2"
MAGIC_V1 = b"SAMOIMG1"
MODE_CBC = 0
MODE_CTR = 1


def key_from_text(value: str) -> bytes:
    """Validate an exact 16-byte UTF-8 AES-128 key."""
    raw = value.encode("utf-8")
    if len(raw) != 16:
        raise ValueError(f"Kunci harus tepat 16 byte UTF-8. Saat ini: {len(raw)} byte.")
    return raw


def _derive_subkeys(master_key: bytes) -> tuple[bytes, bytes]:
    """Derive independent 16-byte encryption key and 32-byte HMAC key via domain-separated SHA-256."""
    enc_key = hashlib.sha256(b"SAMOIMG2-ENC|" + master_key).digest()[:16]
    mac_key = hashlib.sha256(b"SAMOIMG2-MAC|" + master_key).digest()
    return enc_key, mac_key


def expand_key(key: bytes, sbox: np.ndarray) -> np.ndarray:
    if len(key) != 16:
        raise ValueError("AES-128 key must be exactly 16 bytes.")
    w = [list(key[4 * i : 4 * i + 4]) for i in range(4)]
    for i in range(4, 44):
        t = list(w[i - 1])
        if i % 4 == 0:
            t = t[1:] + t[:1]
            t = [int(sbox[v]) for v in t]
            t[0] ^= RCON[i // 4]
        w.append([w[i - 4][j] ^ t[j] for j in range(4)])
    return np.array(w, dtype=np.uint8).reshape(11, 16)


def mix_columns(s: np.ndarray) -> np.ndarray:
    c = s.reshape(-1, 4, 4)
    a, b, d, e = c[:, :, 0], c[:, :, 1], c[:, :, 2], c[:, :, 3]
    out = np.empty_like(c)
    out[:, :, 0] = MUL[2][a] ^ MUL[3][b] ^ d ^ e
    out[:, :, 1] = a ^ MUL[2][b] ^ MUL[3][d] ^ e
    out[:, :, 2] = a ^ b ^ MUL[2][d] ^ MUL[3][e]
    out[:, :, 3] = MUL[3][a] ^ b ^ d ^ MUL[2][e]
    return out.reshape(-1, 16)


def inv_mix_columns(s: np.ndarray) -> np.ndarray:
    c = s.reshape(-1, 4, 4)
    a, b, d, e = c[:, :, 0], c[:, :, 1], c[:, :, 2], c[:, :, 3]
    out = np.empty_like(c)
    out[:, :, 0] = MUL[14][a] ^ MUL[11][b] ^ MUL[13][d] ^ MUL[9][e]
    out[:, :, 1] = MUL[9][a] ^ MUL[14][b] ^ MUL[11][d] ^ MUL[13][e]
    out[:, :, 2] = MUL[13][a] ^ MUL[9][b] ^ MUL[14][d] ^ MUL[11][e]
    out[:, :, 3] = MUL[11][a] ^ MUL[13][b] ^ MUL[9][d] ^ MUL[14][e]
    return out.reshape(-1, 16)


def encrypt_blocks(blocks: np.ndarray, rk: np.ndarray, sbox: np.ndarray, rounds: int = 10) -> np.ndarray:
    """Vectorized AES-128 block encryption for arbitrary batch size (N, 16)."""
    if not (1 <= rounds <= 10):
        raise ValueError("rounds must be between 1 and 10.")
    s = blocks ^ rk[0]
    for r in range(1, rounds):
        s = mix_columns(sbox[s][:, SHIFT_IDX]) ^ rk[r]
    return sbox[s][:, SHIFT_IDX] ^ rk[rounds]


def decrypt_blocks(blocks: np.ndarray, rk: np.ndarray, inv_sbox: np.ndarray, rounds: int = 10) -> np.ndarray:
    """Vectorized AES-128 block decryption for arbitrary batch size (N, 16)."""
    if not (1 <= rounds <= 10):
        raise ValueError("rounds must be between 1 and 10.")
    s = blocks ^ rk[rounds]
    for r in range(rounds - 1, 0, -1):
        s = inv_mix_columns(inv_sbox[s[:, INV_SHIFT_IDX]] ^ rk[r])
    return inv_sbox[s[:, INV_SHIFT_IDX]] ^ rk[0]


def pkcs7_pad(data: bytes) -> bytes:
    n = 16 - (len(data) % 16)
    return data + bytes([n]) * n


def pkcs7_unpad(data: bytes) -> bytes:
    if not data or len(data) % 16 != 0:
        raise ValueError("Panjang data tidak valid untuk unpadding PKCS#7.")
    n = data[-1]
    if not (1 <= n <= 16) or data[-n:] != bytes([n]) * n:
        raise ValueError("Kunci/S-box salah atau data terenkripsi rusak.")
    return data[:-n]


def _ctr_keystream(n_bytes: int, nonce16: bytes, rk: np.ndarray, sbox: np.ndarray) -> np.ndarray:
    """Fully vectorized AES-128-CTR keystream generation (processes all blocks in parallel)."""
    n_blocks = (n_bytes + 15) // 16
    if n_blocks == 0:
        return np.empty(0, dtype=np.uint8)
    # Build counter blocks: first 8 bytes fixed nonce, last 8 bytes big-endian 64-bit counter
    base_hi = np.frombuffer(nonce16[:8], dtype=np.uint8)
    base_ctr = int.from_bytes(nonce16[8:], "big")
    counters = (base_ctr + np.arange(n_blocks, dtype=np.uint64)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    ctr_bytes = counters.astype(">u8").view(np.uint8).reshape(n_blocks, 8)
    blocks = np.empty((n_blocks, 16), dtype=np.uint8)
    blocks[:, :8] = base_hi
    blocks[:, 8:] = ctr_bytes
    ks = encrypt_blocks(blocks, rk, sbox).ravel()
    return ks[:n_bytes]


def _encrypt_cbc_raw(data: bytes, rk: np.ndarray, iv16: bytes, sbox: np.ndarray) -> bytes:
    """Fast scalar-indexed AES-128-CBC encryption."""
    padded = pkcs7_pad(data)
    blocks = np.frombuffer(padded, dtype=np.uint8).reshape(-1, 16)
    n_blocks = len(blocks)
    out = np.empty_like(blocks)
    prev = np.frombuffer(iv16, dtype=np.uint8).copy()

    # Pre-unpack lookup arrays to avoid per-block dict/reshape overhead
    m2, m3 = MUL[2], MUL[3]
    sb = sbox
    sh = SHIFT_IDX
    rk_list = [rk[r] for r in range(11)]

    for i in range(n_blocks):
        s = (blocks[i] ^ prev) ^ rk_list[0]
        for r in range(1, 10):
            s = sb[s][sh]
            # MixColumns on 4 columns directly without np.stack
            a0, b0, d0, e0 = s[0], s[1], s[2], s[3]
            a1, b1, d1, e1 = s[4], s[5], s[6], s[7]
            a2, b2, d2, e2 = s[8], s[9], s[10], s[11]
            a3, b3, d3, e3 = s[12], s[13], s[14], s[15]
            s = np.array([
                m2[a0]^m3[b0]^d0^e0, a0^m2[b0]^m3[d0]^e0, a0^b0^m2[d0]^m3[e0], m3[a0]^b0^d0^m2[e0],
                m2[a1]^m3[b1]^d1^e1, a1^m2[b1]^m3[d1]^e1, a1^b1^m2[d1]^m3[e1], m3[a1]^b1^d1^m2[e1],
                m2[a2]^m3[b2]^d2^e2, a2^m2[b2]^m3[d2]^e2, a2^b2^m2[d2]^m3[e2], m3[a2]^b2^d2^m2[e2],
                m2[a3]^m3[b3]^d3^e3, a3^m2[b3]^m3[d3]^e3, a3^b3^m2[d3]^m3[e3], m3[a3]^b3^d3^m2[e3],
            ], dtype=np.uint8) ^ rk_list[r]
        prev = sb[s][sh] ^ rk_list[10]
        out[i] = prev
    return out.tobytes()


def _decrypt_cbc_raw(ctext: bytes, rk: np.ndarray, iv16: bytes, sbox: np.ndarray) -> bytes:
    """Vectorized AES-128-CBC decryption (all blocks decrypted in parallel)."""
    if len(ctext) < 16 or len(ctext) % 16 != 0:
        raise ValueError("Ciphertext CBC tidak valid.")
    blocks = np.frombuffer(ctext, dtype=np.uint8).reshape(-1, 16)
    inv = inverse_sbox(sbox)
    prev = np.vstack([np.frombuffer(iv16, dtype=np.uint8).reshape(1, 16), blocks[:-1]])
    plain = decrypt_blocks(blocks, rk, inv) ^ prev
    return pkcs7_unpad(plain.tobytes())


def encrypt_pixels(
    arr: np.ndarray,
    key: bytes,
    sbox: np.ndarray,
    mode: str = "CTR",
    iv: bytes | None = None,
) -> tuple[np.ndarray, bytes]:
    """Encrypt raw image pixel array (H, W) or (H, W, C) directly without file-header artifacts.

    Returns (cipher_image_same_shape, iv_or_nonce_16bytes).
    """
    arr_u8 = np.ascontiguousarray(arr, dtype=np.uint8)
    raw = arr_u8.tobytes()
    iv16 = iv if iv is not None else secrets.token_bytes(16)
    if len(iv16) != 16:
        raise ValueError("IV/Nonce harus tepat 16 byte.")
    rk = expand_key(key, sbox)
    m = mode.upper()
    if m == "CTR":
        ks = _ctr_keystream(len(raw), iv16, rk, sbox)
        cipher_bytes = np.bitwise_xor(np.frombuffer(raw, dtype=np.uint8), ks)
        return cipher_bytes.reshape(arr_u8.shape).copy(), iv16
    elif m == "CBC":
        ctext = _encrypt_cbc_raw(raw, rk, iv16, sbox)
        # Raw array length is always preserved in first len(raw) bytes (exact multiple of 16 for 512x512)
        view = np.frombuffer(ctext[: len(raw)], dtype=np.uint8).reshape(arr_u8.shape).copy()
        return view, iv16
    else:
        raise ValueError(f"Mode tidak didukung: {mode}. Gunakan 'CTR' atau 'CBC'.")


def decrypt_pixels(
    cipher_arr: np.ndarray,
    key: bytes,
    iv16: bytes,
    sbox: np.ndarray,
    mode: str = "CTR",
) -> np.ndarray:
    """Decrypt raw image pixel array produced by `encrypt_pixels`."""
    c_u8 = np.ascontiguousarray(cipher_arr, dtype=np.uint8)
    raw = c_u8.tobytes()
    rk = expand_key(key, sbox)
    m = mode.upper()
    if m == "CTR":
        ks = _ctr_keystream(len(raw), iv16, rk, sbox)
        plain = np.bitwise_xor(np.frombuffer(raw, dtype=np.uint8), ks)
        return plain.reshape(c_u8.shape).copy()
    elif m == "CBC":
        if len(raw) % 16 != 0:
            raise ValueError("CBC pixel decryption memerlukan jumlah byte kelipatan 16.")
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 16)
        inv = inverse_sbox(sbox)
        prev = np.vstack([np.frombuffer(iv16, dtype=np.uint8).reshape(1, 16), blocks[:-1]])
        plain = (decrypt_blocks(blocks, rk, inv) ^ prev).reshape(c_u8.shape).copy()
        return plain
    else:
        raise ValueError(f"Mode tidak didukung: {mode}.")


def encrypt_container(
    data: bytes,
    key: bytes,
    sbox: np.ndarray,
    mode: str = "CTR",
    ext: str = ".png",
) -> bytes:
    """Encrypt arbitrary bytes into authenticated `SAMOIMG2` container (Encrypt-then-MAC).

    Header: MAGIC(8) + mode(1) + ext_len(1) + ext + iv/nonce(16) + ciphertext + HMAC-SHA256(32).
    """
    m = mode.upper()
    if m not in ("CTR", "CBC"):
        raise ValueError("Mode harus 'CTR' atau 'CBC'.")
    ext_clean = (ext or ".png").strip()
    if not ext_clean.startswith("."):
        ext_clean = "." + ext_clean
    ext_bytes = ext_clean.encode("utf-8")[:16]

    enc_key, mac_key = _derive_subkeys(key)
    iv16 = secrets.token_bytes(16)
    rk = expand_key(enc_key, sbox)

    if m == "CTR":
        ks = _ctr_keystream(len(data), iv16, rk, sbox)
        ctext = np.bitwise_xor(np.frombuffer(data, dtype=np.uint8), ks).tobytes()
        mode_byte = bytes([MODE_CTR])
    else:
        ctext = _encrypt_cbc_raw(data, rk, iv16, sbox)
        mode_byte = bytes([MODE_CBC])

    body = MAGIC_V2 + mode_byte + bytes([len(ext_bytes)]) + ext_bytes + iv16 + ctext
    # Bind S-box hash into MAC tag so wrong S-box is rejected 100% deterministically!
    sbox_digest = hashlib.sha256(np.asarray(sbox, dtype=np.uint8).tobytes()).digest()
    tag = hmac.new(mac_key, sbox_digest + body, hashlib.sha256).digest()
    return body + tag


def decrypt_container(
    blob: bytes,
    key: bytes,
    sbox: np.ndarray,
) -> tuple[bytes, dict[str, str]]:
    """Verify & decrypt `SAMOIMG2` (authenticated) or legacy `SAMOIMG1` container.

    Returns (plaintext_bytes, metadata_dict).
    """
    if blob.startswith(MAGIC_V2):
        if len(blob) < 8 + 1 + 1 + 16 + 32:
            raise ValueError("File SAMOIMG2 terlalu pendek atau rusak.")
        body, tag = blob[:-32], blob[-32:]
        enc_key, mac_key = _derive_subkeys(key)
        sbox_digest = hashlib.sha256(np.asarray(sbox, dtype=np.uint8).tobytes()).digest()
        expected_tag = hmac.new(mac_key, sbox_digest + body, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected_tag):
            raise ValueError(
                "Autentikasi HMAC-SHA256 gagal: kunci salah, S-box salah, atau file telah dimodifikasi/rusak."
            )
        mode_id = body[8]
        ext_len = body[9]
        if 10 + ext_len + 16 > len(body):
            raise ValueError("Header SAMOIMG2 tidak valid.")
        ext = body[10 : 10 + ext_len].decode("utf-8", errors="replace")
        iv16 = body[10 + ext_len : 26 + ext_len]
        ctext = body[26 + ext_len :]
        rk = expand_key(enc_key, sbox)
        if mode_id == MODE_CTR:
            ks = _ctr_keystream(len(ctext), iv16, rk, sbox)
            plain = np.bitwise_xor(np.frombuffer(ctext, dtype=np.uint8), ks).tobytes()
            mode_str = "CTR"
        elif mode_id == MODE_CBC:
            plain = _decrypt_cbc_raw(ctext, rk, iv16, sbox)
            mode_str = "CBC"
        else:
            raise ValueError(f"Mode enkripsi tidak dikenal: {mode_id}.")
        return plain, {"version": "SAMOIMG2", "mode": mode_str, "ext": ext, "authenticated": "HMAC-SHA256"}

    if blob.startswith(MAGIC_V1):
        # Legacy backwards compatibility with SAMOIMG1 (no MAC)
        if len(blob) < 40 or (len(blob) - 24) % 16 != 0:
            raise ValueError("Format file SAMOIMG1 rusak.")
        iv16, ctext = blob[8:24], blob[24:]
        rk = expand_key(key, sbox)
        plain = _decrypt_cbc_raw(ctext, rk, iv16, sbox)
        return plain, {"version": "SAMOIMG1 (Legacy)", "mode": "CBC", "ext": ".png", "authenticated": "None"}

    raise ValueError("Format file bukan SAMOIMG2/SAMOIMG1 atau file rusak.")
