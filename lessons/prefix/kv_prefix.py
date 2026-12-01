# A tiny prefix cache, keyed the way vLLM v0.34.0 keys its blocks (lesson 5.23). Standard library only.
# Each full block gets sha256(pickle((parent hash, its tokens, extra keys))); a new prompt walks its hashes from
# the first and stops at the first miss; the last prompt token is always computed. Token ids here are made up,
# and vLLM's own cache also counts users per block and evicts; this keeps only the lookup.
import hashlib
import pickle

BLOCK = 64                      # vLLM v0.34.0's default block size
SEED = "vllm-none-hash"         # vLLM's fixed seed for the first block's parent


def sha(x):
    # vllm/utils/hashing.py: pickle.dumps(input, protocol=pickle.HIGHEST_PROTOCOL), then SHA-256
    return hashlib.sha256(pickle.dumps(x, protocol=pickle.HIGHEST_PROTOCOL)).digest()


NONE_HASH = sha(SEED)


def block_hashes(tokens, salt=None, block=BLOCK):
    """One hash per FULL block; the salt goes into the first block only."""
    hashes, parent = [], NONE_HASH
    for start in range(0, len(tokens) - block + 1, block):
        extra = (("cache_salt", salt),) if (start == 0 and salt) else None   # extra keys are a tuple, or None
        parent = sha((parent, tuple(tokens[start:start + block]), extra))
        hashes.append(parent)
    return hashes


class PrefixCache:
    def __init__(self, block=BLOCK):
        self.block, self.known = block, set()

    def lookup(self, prompt, salt=None, skip=False):
        """Tokens the cache can give: whole blocks from the start, never the last token."""
        if skip:
            return 0
        limit = (len(prompt) - 1) // self.block
        hit = 0
        for h in block_hashes(prompt, salt, self.block)[:limit]:
            if h not in self.known:
                break                       # a miss means every later block misses too
            hit += 1
        return hit * self.block

    def serve(self, prompt, salt=None):
        """Look up, then compute the rest and keep the prompt's full blocks."""
        hit = self.lookup(prompt, salt)
        self.known.update(block_hashes(prompt, salt, self.block))
        return hit


system = list(range(1000, 1500))                       # a 500-token system prompt
question = lambda q: [20000 + 100 * q + i for i in range(100)]   # a different 100-token question each time

cache = PrefixCache()
hits = [cache.serve(system + question(q)) for q in range(3)]
P = len(system) + 100
print(f"bot: {hits[1]} from cache, {P - hits[1]} computed of {P} (hit rate {100 * hits[1] / P:.1f}%)")
print(f"three requests: {sum(P - h for h in hits)} tokens computed instead of {3 * P}")

dated = system[:70] + [99999] + system[71:]            # a date written in at token 70
print(f"date at token 70: {cache.lookup(dated + question(7))} from cache")
print(f"different salt: {cache.lookup(system + question(8), salt='customer-b')} from cache")
print(f"asks for prompt logprobs: {cache.lookup(system + question(9), skip=True)} from cache")

aligned = list(range(5000, 5640))                      # exactly 640 tokens: ten full blocks
cache.serve(aligned)
again = cache.serve(aligned)
print(f"same 640-token prompt again: {again} from cache, {len(aligned) - again} computed")

small = PrefixCache(block=16)                          # the PagedAttention paper's block size
small.serve(system + question(0))
print(f"blocks of 16: {small.lookup(system + question(1))} from cache")

doc = PrefixCache(block=4)                             # the design doc's example: request 0 has 15 tokens; request 1 has 14, first 10 the same
doc.serve(list(range(15)))
print(f"design doc example (blocks of 4): {doc.lookup(list(range(10)) + [90, 91, 92, 93])} from cache")
