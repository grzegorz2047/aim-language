"""Find the read-only example in a checkout, wheel or isolated zipapp."""
from functools import lru_cache
from pathlib import Path
import tempfile

_TEMP = None


@lru_cache(maxsize=1)
def example_model():
    import importlib.resources as resources
    from aim_text_model import FILES
    global _TEMP
    folder = Path(__file__).resolve().parent / "examples/text9/model"
    if folder.is_dir():
        return folder
    source = resources.files("aim_demo")
    if isinstance(source, Path):
        return source
    # zipapp uses immutable data. Extract just the named resources for Path users.
    _TEMP = tempfile.TemporaryDirectory(prefix="aim-text-")
    dest = Path(_TEMP.name)
    for name in (*FILES, "manifest.json"):
        (dest / name).write_bytes(source.joinpath(name).read_bytes())
    return dest
