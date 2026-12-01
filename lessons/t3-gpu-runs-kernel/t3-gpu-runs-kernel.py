# How a GPU runs a kernel (lesson 3.5a): sectors per warp, strided weight reads for Qwen3-8B, launch size, occupancy, divergence, banks. Standard library only.
WARP, SECTOR, BANKS = 32, 32, 32                  # CUDA guide and Hopper blog Table 4
SMS, MAX_THREADS_SM, MAX_BLOCKS_SM, SMEM_KB = 132, 2048, 32, 228
BW = 3.35e12                                      # bytes per second, NVIDIA H100 page, SXM column
WEIGHTS = 16381470720                             # Qwen3-8B safetensors index, bytes
HIDDEN, BLOCK, TILE = 4096, 256, 32               # hidden size from the Qwen3-8B config; block and tile sizes are our choice

def sectors(stride, word, off=0):
    seen = set()
    for t in range(WARP):
        a = (t * stride + off) * word
        seen.update(b // SECTOR for b in range(a, a + word))
    return len(seen)

def eff(stride, word, off=0):
    return WARP * word / (sectors(stride, word, off) * SECTOR)

def bank_degree(stride):
    per = [set() for _ in range(BANKS)]
    for t in range(WARP):
        per[(t * stride) % BANKS].add(t * stride)
    return max(len(s) for s in per)

def divergent(threads, cond):
    n = 0
    for w in range(threads // WARP):
        vals = {cond(w * WARP + l) for l in range(WARP)}
        n += len(vals) > 1
    return n

print(f"4-byte words: stride 1 -> {sectors(1, 4)} sectors, stride 2 -> {sectors(2, 4)}, stride {TILE} -> {sectors(TILE, 4)}; shifted by one word -> {sectors(1, 4, 1)}")
read = WEIGHTS / BW
for st in (1, 2, 4, 8, 16):
    print(f"BF16 stride {st}: {sectors(st, 2)} sectors, {eff(st, 2) * 100:.2f}% of the bytes moved are used, one weight read {read / eff(st, 2) * 1000:.2f} ms")

blocks = HIDDEN // BLOCK
print(f"launch: {blocks} blocks of {BLOCK} threads for {HIDDEN} elements; {SMS} SMs, at most {blocks / SMS * 100:.1f}% busy")

threads, smem = TILE * TILE, 2 * TILE * TILE * 4
by_threads, by_smem = MAX_THREADS_SM // threads, SMEM_KB * 1024 // smem
res = min(by_threads, by_smem, MAX_BLOCKS_SM)
print(f"occupancy: blocks of {threads} threads, {smem} bytes of shared memory: {by_threads} fit by threads, {by_smem} by shared memory; {res} resident = {res * threads // WARP} of 64 warps")

print(f"divergence in {threads // WARP} warps: thread even -> {divergent(threads, lambda t: t % 2 == 0)}, warp even -> {divergent(threads, lambda t: (t // WARP) % 2 == 0)}")
print(f"banks: stride {TILE} -> {bank_degree(TILE)}-way conflict, stride {TILE + 1} -> {bank_degree(TILE + 1)}-way; tile reuse {HIDDEN} -> {HIDDEN // TILE} global reads per element")
