import sys
import numpy as np

if len(sys.argv) != 3:
    print(f"Usage: {sys.argv[0]} .txt .bin")
    sys.exit(-1)

txt_file = sys.argv[1]
bin_file = sys.argv[2]

with open(txt_file, "r") as f:
    data = [
        int(line.strip())
        for line in f
        if line.strip()
    ]

print(data[:100])

data = np.array(data, dtype=np.int32)
data = data.reshape((-1, 1))

print(data.shape)

data.tofile(bin_file)
