# Lesson 5.17: the engine landscape as data, from each engine's own README or docs at its latest release.
from datetime import date

TODAY = date(2026, 11, 25)                     # the day the sources were checked
RELEASES = {
    "vLLM": ("v0.34.0", date(2026, 11, 16)),
    "SGLang": ("v0.5.23", date(2026, 11, 2)),
    "TensorRT-LLM": ("v1.3.0", date(2026, 11, 20)),
    "llama.cpp": ("v1.0.0", date(2026, 11, 13)),
    "MLX": ("v0.32.4", date(2026, 10, 14)),
}
KINDS = ["NVIDIA GPU", "AMD GPU", "Intel GPU", "Apple silicon", "CPU", "Google TPU", "NPU"]
# "yes" = listed in its docs, "plugin" = through a hardware plugin; a missing kind = not listed in the saved docs
HARDWARE = {
    "vLLM": {"NVIDIA GPU": "yes", "AMD GPU": "yes", "Intel GPU": "yes", "Apple silicon": "plugin", "CPU": "yes", "Google TPU": "plugin", "NPU": "plugin"},
    "SGLang": {k: "yes" for k in KINDS},
    "TensorRT-LLM": {"NVIDIA GPU": "yes"},
    "llama.cpp": {k: "yes" for k in KINDS if k != "Google TPU"},
    "MLX": {"NVIDIA GPU": "yes", "Apple silicon": "yes", "CPU": "yes"},
}

for name, (tag, day) in RELEASES.items():
    plugins = sum(v == "plugin" for v in HARDWARE[name].values())
    direct = len(HARDWARE[name]) - plugins
    extra = f" + {plugins} via plugins" if plugins else ""
    print(f"{name:12} {tag:8} {(TODAY - day).days:3} days ago, lists {direct}{extra} of {len(KINDS)} kinds of hardware")
for kind in KINDS:
    engines = [n + (" (plugin)" if HARDWARE[n][kind] == "plugin" else "") for n in HARDWARE if kind in HARDWARE[n]]
    print(f"{kind:13}: {', '.join(engines)}")
