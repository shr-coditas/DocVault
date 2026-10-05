"""Symmetric encryption for third-party secrets DocVault holds on a user's behalf.

This is the only module in the application that imports Fernet. Everything else
goes through ``TokenCipher``, so the algorithm, the key handling, and the
failure vocabulary all live in one reviewable place - and swapping the scheme
later (envelope encryption, a KMS) is a change to this file rather than a hunt
through every call site.

Two failure modes are deliberately distinguished:

* :class:`TokenEncryptionUnavailableError` - no key is configured at all. The
  integration was never set up; callers turn this into a 503.
* :class:`TokenDecryptionError` - a key is configured but this particular
  ciphertext will not open under it, which in practice means the key was
  rotated or lost. Callers must **not** treat this as a server fault: the
  stored secret is simply unrecoverable, and the user has to reconnect.
"""

from functools import lru_cache

from cryptography.fernet import Fernet, InvalidToken
from pydantic import SecretStr

from app.config import Settings


class TokenEncryptionUnavailableError(Exception):
    """No ``GOOGLE_TOKEN_ENCRYPTION_KEY`` is configured."""


class TokenDecryptionError(Exception):
    """Ciphertext will not open under the configured key.

    Raised for a rotated, truncated, or corrupted key as well as for tampered
    ciphertext - Fernet cannot tell those apart, and neither can we. The only
    honest recovery is to discard the stored secret and ask the user to
    reconnect.
    """


class TokenCipher:
    """Fernet over a single key.

    Fernet output is already urlsafe-base64 ASCII; it is stored as ``bytea``
    anyway so that nothing downstream is tempted to read a credential column as
    text, log it, or return it in a response by accident.
    """

    def __init__(self, key: str) -> None:
        try:
            self._fernet = Fernet(key)
        except (ValueError, TypeError) as exc:
            # A malformed key is a deployment error, but the message must not
            # quote the value that was rejected.
            raise TokenEncryptionUnavailableError(
                "GOOGLE_TOKEN_ENCRYPTION_KEY is not a valid Fernet key "
                "(expected 32 url-safe base64-encoded bytes)"
            ) from exc

    def encrypt(self, plaintext: SecretStr) -> bytes:
        return self._fernet.encrypt(plaintext.get_secret_value().encode())

    def decrypt(self, ciphertext: bytes) -> SecretStr:
        """Raises :class:`TokenDecryptionError`; never leaks the ciphertext."""
        try:
            return SecretStr(self._fernet.decrypt(ciphertext).decode())
        except (InvalidToken, ValueError, TypeError) as exc:
            raise TokenDecryptionError("stored secret could not be decrypted") from exc


@lru_cache(maxsize=1)
def _cipher_for(key: str) -> TokenCipher:
    return TokenCipher(key)


def get_token_cipher(settings: Settings) -> TokenCipher:
    """Raises :class:`TokenEncryptionUnavailableError` when the feature is unconfigured.

    Cached on the key itself rather than on ``settings``: ``Settings`` is not
    hashable, and the key is the only input that changes the cipher.
    """
    key = settings.google_token_encryption_key
    if key is None:
        raise TokenEncryptionUnavailableError("GOOGLE_TOKEN_ENCRYPTION_KEY is not configured")
    return _cipher_for(key.get_secret_value())
