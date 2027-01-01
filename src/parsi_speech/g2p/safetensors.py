"""A minimal reader for ``.safetensors`` files, so loading weights needs no PyTorch.

The format is an 8-byte little-endian header length, a JSON header that maps
each tensor name to its dtype, shape and byte range, then the raw data.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import numpy.typing as npt

_DTYPES = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    "BOOL": np.bool_,
}


def load_safetensors(path: str | Path) -> dict[str, npt.NDArray[np.generic]]:
    """Read every tensor in a ``.safetensors`` file into a numpy array.

    >>> import tempfile, os
    >>> path = os.path.join(tempfile.mkdtemp(), "t.safetensors")
    >>> header = b'{"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}'
    >>> _ = open(path, "wb").write(len(header).to_bytes(8, "little") + header
    ...                            + np.array([1, 2], dtype="<f4").tobytes())
    >>> load_safetensors(path)["w"].tolist()
    [1.0, 2.0]
    """
    data = Path(path).read_bytes()
    (header_len,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + header_len])
    base = 8 + header_len
    tensors: dict[str, npt.NDArray[np.generic]] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype = _DTYPES.get(meta["dtype"])
        if dtype is None:
            raise ValueError(f"{name}: unsupported dtype {meta['dtype']}")
        start, end = meta["data_offsets"]
        array: npt.NDArray[np.generic] = np.frombuffer(
            data,
            dtype=np.dtype(dtype).newbyteorder("<"),
            count=(end - start) // np.dtype(dtype).itemsize,
            offset=base + start,
        )
        tensors[name] = array.reshape(meta["shape"])
    return tensors
