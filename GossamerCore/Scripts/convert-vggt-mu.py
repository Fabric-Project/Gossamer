"""Turns the released weights of VGGT-mu, a PyTorch file, into the 16-bit safetensors file that Gossamer reads. Needs only numpy.

usage: python3 -I convert-vggt-mu.py vggtmu.pt vggt-mu-half.safetensors
"""
import collections, json, pickle, struct, sys, zipfile
import numpy as np


def read(path):
    """The arrays of a PyTorch file. Runs nothing that is in it."""
    file = zipfile.ZipFile(path)
    index = next(n for n in file.namelist() if n.endswith("data.pkl"))

    def rebuild(storage, offset, size, stride, *rest):
        values = np.frombuffer(file.read(index[: -len("data.pkl")] + "data/" + storage[2]), np.float32)[offset:]
        expected = tuple(int(np.prod(size[i + 1:])) for i in range(len(size)))
        assert storage[1] == "FloatStorage" and all(s == e or n == 1 for s, e, n in zip(stride, expected, size)), "unexpected layout"
        return values[: int(np.prod(size))].reshape(size)

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            allowed = {"_rebuild_tensor_v2": rebuild, "OrderedDict": collections.OrderedDict, "FloatStorage": "FloatStorage"}
            if name not in allowed: raise ValueError(f"unexpected {module}.{name}")
            return allowed[name]

        def persistent_load(self, place): return place

    return Reader(file.open(index)).load()


def keep(name):
    # Frequencies follow from formulas and are too small for 16 bits. Nothing is known about our cameras, so the conditioner adds zero.
    return not name.endswith((".bias_mask", ".freqs", ".periods")) and not name.startswith("conditioner.")


if __name__ == "__main__":
    arrays = {k: np.array(v) for k, v in read(sys.argv[1]).items() if keep(k)}
    for name, values in arrays.items():
        if name.endswith("attn.qkv.bias"): values[len(values) // 3: 2 * len(values) // 3] = 0  # What bias_mask does
    index, end, aligned = {}, 0, lambda n: (n + 255) // 256 * 256
    for name in sorted(arrays):
        length = arrays[name].size * 2
        index[name] = {"dtype": "F16", "shape": list(arrays[name].shape), "data_offsets": [end, end + length]}
        end = aligned(end + length)
    header = json.dumps(index, sort_keys=True).encode()
    header += b" " * (aligned(len(header) + 8) - 8 - len(header))
    with open(sys.argv[2], "wb") as output:
        output.write(struct.pack("<Q", len(header)) + header)
        for name in sorted(arrays):
            data = arrays[name].astype("<f2").tobytes()
            output.write(data + bytes(aligned(len(data)) - len(data)))
    worst = sorted(((np.linalg.norm(v - v.astype("<f2")) / max(np.linalg.norm(v), 1e-30), k) for k, v in arrays.items()), reverse=True)[:3]
    print(f"{len(arrays)} arrays, {end / 1e6:.0f} MB, largest rounding errors {worst}, largest value {max(np.abs(v).max() for v in arrays.values()):.1f}")
