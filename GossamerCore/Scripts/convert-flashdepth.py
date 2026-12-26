"""Turns FlashDepth-S's weights, as MPS-FlashDepth stores them, into the 16-bit safetensors file that Gossamer reads. Needs only numpy.

usage: python3 -I convert-flashdepth.py FlashDepthS_weights.bin FlashDepthS_weights.json flashdepth-s-half.safetensors
"""
import json, struct, sys
import numpy as np

if __name__ == "__main__":
    floats = np.fromfile(sys.argv[1], np.float32)
    arrays = {k: floats[v["offset"]: v["offset"] + v["count"]].reshape(v["shape"]) for k, v in json.load(open(sys.argv[2])).items() if "mask_token" not in k}
    index, end, aligned = {}, 0, lambda n: (n + 255) // 256 * 256
    for name in sorted(arrays):
        length = arrays[name].size * 2
        index[name] = {"dtype": "F16", "shape": list(arrays[name].shape), "data_offsets": [end, end + length]}
        end = aligned(end + length)
    header = json.dumps(index, sort_keys=True).encode()
    header += b" " * (aligned(len(header) + 8) - 8 - len(header))
    with open(sys.argv[3], "wb") as output:
        output.write(struct.pack("<Q", len(header)) + header)
        for name in sorted(arrays):
            data = arrays[name].astype("<f2").tobytes()
            output.write(data + bytes(aligned(len(data)) - len(data)))
    print(f"{len(arrays)} arrays, {end / 1e6:.0f} MB, largest value {max(np.abs(v).max() for v in arrays.values()):.1f}")
