import numpy as np

EOS_BYTE = 0xFF
VOCAB_SIZE = 256


def encode_text_with_eos(text: str, eos_byte: int = EOS_BYTE) -> np.ndarray:
    """Encode a UTF-8 string into uint8 bytes plus a document boundary marker."""
    raw = text.encode("utf-8")
    arr = np.frombuffer(raw, dtype=np.uint8)
    return np.concatenate([arr, np.array([eos_byte], dtype=np.uint8)])