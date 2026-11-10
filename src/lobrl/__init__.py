"""lobrl: Limit-Order-Book Representation Learning and short-horizon forecasting.

Conventions used throughout the package
---------------------------------------
* A LOB snapshot with L levels is a row of 4L numbers ordered per level as
  [ask_price, ask_volume, bid_price, bid_volume] (same as FI-2010 and LOBSTER).
* Direction labels are encoded as 0 = up, 1 = stationary, 2 = down
  (FI-2010's native 1/2/3 minus one).
"""

import os

# pyarrow's default mimalloc pool crashes (access violation in pandas string_arrow) after torch training
# on Windows with pandas 3 / pyarrow 24. Use the system allocator; only effective if set before pyarrow loads.
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

__version__ = "0.1.0"
