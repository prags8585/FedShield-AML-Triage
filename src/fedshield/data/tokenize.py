"""Step 1.8: salted SHA-256 account tokens. Same (bank, account) -> same token; the original
id cannot be recovered from a token without the salt. The salt lives OUTSIDE Git (secrets/)."""
import hashlib
import secrets
from pathlib import Path

from fedshield.utils.config import REPO_ROOT

SALT_PATH = REPO_ROOT / "secrets" / "salt.txt"
TOKEN_LEN = 20  # hex chars = 80 bits


def load_or_create_salt(path: Path = SALT_PATH) -> str:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(32))
    return path.read_text().strip()


def salt_fingerprint(salt: str) -> str:
    """Public identifier of the salt (for the manifest) that does not reveal it."""
    return hashlib.sha256(("fp|" + salt).encode()).hexdigest()[:16]


def token(bank_id: str, account: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}|{bank_id}|{account}".encode()).hexdigest()[:TOKEN_LEN]
