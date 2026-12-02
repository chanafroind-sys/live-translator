"""background(): your world for the translator, read from my_world.txt.

    .venv\\Scripts\\python -m unittest tests.test_background
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from livetranslator import background as bg


class Background(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.file = self.dir / "my_world.txt"
        patches = [mock.patch.object(bg, "FILE", self.file), mock.patch.object(bg, "EXAMPLE", self.dir / "none.txt"),
                   mock.patch.object(bg, "_cache", {"mtime": None, "text": ""})]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_comments_and_blank_lines_are_left_out(self):
        self.file.write_text("# הערה\n\nאני מפתחת תוכנה.\n  # עוד הערה\nJobMatch AI: תוסף כרום.\n", encoding="utf-8")
        self.assertEqual(bg.background(), "אני מפתחת תוכנה.\nJobMatch AI: תוסף כרום.")

    def test_no_file_means_no_background(self):
        self.assertEqual(bg.background(), "")

    def test_it_is_kept_short(self):
        self.file.write_text("א" * (bg.MAX_CHARS + 500), encoding="utf-8")
        self.assertEqual(len(bg.background()), bg.MAX_CHARS)


if __name__ == "__main__":
    unittest.main()
