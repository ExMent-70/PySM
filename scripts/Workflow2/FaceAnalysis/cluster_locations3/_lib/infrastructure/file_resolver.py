from pathlib import Path

from ..domain.models import ResolvedImage


class FileResolver:
    """Выбрать маску для каждого оригинала, иначе использовать оригинал."""

    def resolve(self, paths: list[Path], mask_dir: Path) -> list[ResolvedImage]:
        masks = {}
        if mask_dir.is_dir():
            for path in mask_dir.iterdir():
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    masks.setdefault(path.name.casefold(), []).append(path)

        result = []
        owners = {}
        for original in paths:
            candidates = set()
            for base in (original.stem, original.name):
                for suffix in ("_rmbg", "_BiRefNet-portrait_output.jpg", ""):
                    if suffix.lower().endswith((".jpg", ".jpeg", ".png")):
                        candidates.update(masks.get(f"{base}{suffix}".casefold(), ()))
                    for extension in (".jpg", ".jpeg", ".png"):
                        name = f"{base}{suffix}{extension}".casefold()
                        candidates.update(masks.get(name, ()))
            if len(candidates) > 1:
                names = ", ".join(sorted(path.name for path in candidates))
                raise ValueError(f"Несколько масок для {original.name}: {names}")
            selected = next(iter(candidates), original)
            if candidates:
                previous = owners.get(selected)
                if previous is not None:
                    raise ValueError(
                        f"Маска {selected.name} подходит нескольким оригиналам: "
                        f"{previous.name}, {original.name}"
                    )
                owners[selected] = original
            result.append(ResolvedImage(input_path=selected, original_path=original))
        return result
