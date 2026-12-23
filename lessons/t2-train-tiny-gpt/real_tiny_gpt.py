# Lesson 2.8, "run it for real": a one-block GPT in PyTorch, trained on a short text.
# NOTE: this file needs PyTorch (pip install torch; Google Colab already has it). Run on 23 Dec 2026 on a laptop:
# the loss fell at every printed step. Your numbers can differ a little with another PyTorch version.
# Shape follows Karpathy's nanoGPT (MIT licence), https://github.com/karpathy/nanoGPT, model.py and train.py.
# Written fresh for this lesson, small and char-level; only the overall layout comes from nanoGPT.
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
text = ("the model reads some letters and guesses the next letter. "
        "it is scored on the guess, and the scores nudge every number. ") * 40
chars = sorted(set(text))                      # the vocabulary: one id per distinct letter
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
cut = int(0.9 * len(data))                     # first part trains, last part only checks
train, held = data[:cut], data[cut:]

vocab, ctx, dim, heads, batch, lr, steps = len(chars), 32, 64, 4, 32, 3e-3, 300

def get_batch(d):
    # x is a window of text, y is the same window shifted by one letter (the answers)
    i = torch.randint(len(d) - ctx - 1, (batch,))
    x = torch.stack([d[j:j + ctx] for j in i])
    y = torch.stack([d[j + 1:j + 1 + ctx] for j in i])
    return x, y

class Block(nn.Module):
    """Attention, then an MLP, each with a residual connection and a layer norm."""
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)      # one matrix gives queries, keys and values
        self.proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.register_buffer("mask", torch.tril(torch.ones(ctx, ctx)).bool())  # causal mask

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(dim, dim=2)
        q, k, v = (t.view(B, T, heads, C // heads).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / (C // heads) ** 0.5
        att = att.masked_fill(~self.mask[:T, :T], float("-inf")).softmax(dim=-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.ln2(x))

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)     # letter id -> vector
        self.pos = nn.Embedding(ctx, dim)       # place in the window -> vector
        self.block = Block()
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab)       # vector -> one score per letter

    def forward(self, x, y=None):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1]))
        logits = self.head(self.ln(self.block(h)))
        loss = None if y is None else F.cross_entropy(logits.view(-1, vocab), y.view(-1))
        return logits, loss

model = TinyGPT()
opt = torch.optim.AdamW(model.parameters(), lr=lr)

@torch.no_grad()
def check(d):
    model.eval()
    loss = sum(model(*get_batch(d))[1].item() for _ in range(20)) / 20
    model.train()
    return loss

for step in range(steps + 1):
    if step % 50 == 0:
        print(f"step {step}: train {check(train):.3f}, held out {check(held):.3f}")
    x, y = get_batch(train)
    _, loss = model(x, y)                       # forward and loss
    opt.zero_grad()                             # clear old gradients
    loss.backward()                             # backward
    opt.step()                                  # update
