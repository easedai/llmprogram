from collections.abc import Iterator
from pathlib import Path


def program_files(directory: str) -> Iterator[Path]:
    """Yield YAML programs in the same order for the web and MCP services."""
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"Directory {directory} does not exist")
    yield from sorted(root.glob("*.yaml"))
    yield from sorted(root.glob("*.yml"))
