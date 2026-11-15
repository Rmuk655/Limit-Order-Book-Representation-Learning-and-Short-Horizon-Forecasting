import os

# pyarrow's default mimalloc pool crashes (access violation in pandas string_arrow) after torch
# training on Windows with pandas 3 / pyarrow 24. Use the system allocator; must be set before pyarrow loads.
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
