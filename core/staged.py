"""Make a finished photo again without risking the one that is there.

The new files are written to a folder of their own beside the output. Only when every step has
worked does commit() put them in place; if that fails half-way, the old files are put back.
"""

import os
import shutil
from pathlib import Path
from uuid import uuid4

from core.image_io import existing_extra, extra_path, writing


class StagedOutput:
    def __init__(self, out_path):
        self.out_path = Path(out_path)
        self.folder = self.out_path.parent / f".update_{uuid4().hex}"
        self.path = self.folder / self.out_path.name        # write the new photo here

    def __enter__(self):
        with writing(self.out_path):
            self.folder.mkdir(parents=True)
        return self

    def __exit__(self, *_exc):
        shutil.rmtree(self.folder, ignore_errors=True)

    def _files(self, web_only):
        """(new file, the file it replaces) for the photo, its two backups and its web copy."""
        web = Path("web") / f"{self.path.stem}_web.jpg"         # as datashield.web_path()
        pairs = [(self.folder / web, self.out_path.parent / web)]
        if web_only:
            return pairs
        extras = [(extra_path(self.path, suffix), existing_extra(extra_path(self.out_path, suffix)))
                  for suffix in ("_nosky", "_untoned")]
        return extras + pairs + [(self.path, self.out_path)]

    def commit(self, web_only=False):
        """Replace the old files. One that was not made again is out of date, so it is removed."""
        undo = []
        with writing(self.out_path):
            try:
                for n, (new, old) in enumerate(self._files(web_only)):
                    backup = self.folder / f"old{n}"
                    if old.is_file():
                        shutil.copy2(old, backup)
                    if new.is_file():
                        old.parent.mkdir(parents=True, exist_ok=True)
                        undo.append((backup, old))
                        os.replace(new, old)
                    elif old.is_file():
                        undo.append((backup, old))
                        old.unlink()
            except OSError:
                for backup, old in reversed(undo):
                    if backup.is_file():
                        os.replace(backup, old)
                    else:
                        old.unlink(missing_ok=True)
                raise
