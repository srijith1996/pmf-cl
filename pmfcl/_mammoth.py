"""Make the pinned Mammoth installation importable.

Mammoth (https://github.com/aimagelab/mammoth) is installed as a dependency, but
its modules import each other as top-level packages (``models``, ``utils``,
``datasets``, ``backbone``). This module puts the installed Mammoth source
directory on ``sys.path`` so those imports resolve, and re-exports the pieces
PMF-CL uses. Import Mammoth classes from here rather than from ``models.*``.
"""

import importlib.util
import os
import sys

_INSTALL_HINT = (
    "Mammoth is not installed. Install the pinned version with "
    "`pip install -r requirements.txt` (see README.md)."
)


def mammoth_root() -> str:
    """Return the directory that contains Mammoth's top-level packages."""
    spec = importlib.util.find_spec("mammoth")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError(_INSTALL_HINT)
    root = os.path.abspath(list(spec.submodule_search_locations)[0])
    if not os.path.isdir(os.path.join(root, "models", "utils")):
        raise ImportError(
            f"The `mammoth` package found at {root} is not the continual-learning "
            f"framework (the PyPI package of that name is unrelated). {_INSTALL_HINT}"
        )
    return root


_ROOT = mammoth_root()
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from models.utils.continual_model import ContinualModel  # noqa: E402
from models.der import Der  # noqa: E402
from models.er import Er  # noqa: E402
from models.ewc_on import EwcOn  # noqa: E402
from models.sgd import Sgd  # noqa: E402
from models.si import SI  # noqa: E402

__all__ = ["ContinualModel", "Der", "Er", "EwcOn", "Sgd", "SI", "mammoth_root"]
