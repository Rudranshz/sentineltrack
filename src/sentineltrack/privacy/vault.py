"""AES-256-GCM encrypted vault for consented reference thumbnails."""

from __future__ import annotations

import base64
import os
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

NONCE_LEN = 12
KEY_LEN = 32


class PhotoVaultError(RuntimeError):
    """Raised when vault encryption, decryption, or key validation fails."""


class PhotoVault:
    """Encrypts reference identity photos at rest using AES-256-GCM.

    Raw face images are never kept unencrypted on disk or exposed to vision
    inference workers; decryption is gated behind audited incident report calls.
    """

    def __init__(self, vault_dir: Path | str, key_b64: str | None = None) -> None:
        self.vault_dir = Path(vault_dir)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self._key = self._load_or_create_key(key_b64)
        self._aes = AESGCM(self._key)

    def _load_or_create_key(self, key_b64: str | None) -> bytes:
        if key_b64:
            raw = base64.urlsafe_b64decode(key_b64.encode("ascii"))
            if len(raw) != KEY_LEN:
                raise PhotoVaultError(f"Vault key must decode to {KEY_LEN} bytes, got {len(raw)}")
            return raw

        key_file = self.vault_dir / ".vault.key"
        if key_file.exists():
            raw = base64.urlsafe_b64decode(key_file.read_text(encoding="ascii").strip())
            if len(raw) != KEY_LEN:
                raise PhotoVaultError(f"Stored vault key invalid length: {len(raw)}")
            return raw

        raw = AESGCM.generate_key(bit_length=256)
        encoded = base64.urlsafe_b64encode(raw).decode("ascii")
        key_file.write_text(encoded, encoding="ascii")
        try:
            os.chmod(key_file, 0o600)
        except OSError:
            pass
        return raw

    def encrypt_photo(self, person_id: str, raw_bytes: bytes) -> str:
        """Encrypt raw photo bytes bound to person_id via AAD and return stored path."""
        if not raw_bytes:
            raise PhotoVaultError("Cannot encrypt empty photo payload")
        nonce = os.urandom(NONCE_LEN)
        ciphertext = self._aes.encrypt(nonce, raw_bytes, person_id.encode("utf-8"))
        out_path = self.vault_dir / f"{person_id}.enc"
        out_path.write_bytes(nonce + ciphertext)
        return str(out_path)

    def decrypt_photo(self, person_id: str, vault_path: str | Path) -> bytes:
        """Decrypt an encrypted thumbnail verifying person_id AAD integrity."""
        path = Path(vault_path)
        if not path.exists():
            raise FileNotFoundError(f"Encrypted vault file missing: {path}")
        payload = path.read_bytes()
        if len(payload) <= NONCE_LEN:
            raise PhotoVaultError("Corrupt encrypted vault payload")
        nonce, ciphertext = payload[:NONCE_LEN], payload[NONCE_LEN:]
        return self._aes.decrypt(nonce, ciphertext, person_id.encode("utf-8"))

    def secure_delete(self, vault_path: str | Path | None) -> bool:
        """Overwrite encrypted file with zeros before unlinking."""
        if not vault_path:
            return False
        path = Path(vault_path)
        if not path.exists():
            return False
        try:
            resolved_vault = self.vault_dir.resolve()
            resolved_target = path.resolve()
            if resolved_vault not in resolved_target.parents:
                raise PhotoVaultError("Refusing to delete file outside vault_dir")
            size = resolved_target.stat().st_size
            with resolved_target.open("r+b") as fh:
                fh.write(b"\x00" * size)
                fh.flush()
                os.fsync(fh.fileno())
            resolved_target.unlink()
            return True
        except FileNotFoundError:
            return False
