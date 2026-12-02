"""their_world(): the other side's world; their_terms(): words for the recognizer.

    .venv\\Scripts\\python -m unittest tests.test_their_world
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from livetranslator import their_world as tw


class TheirWorld(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.file = self.dir / "their_world.txt"
        patches = [mock.patch.object(tw, "FILE", self.file), mock.patch.object(tw, "EXAMPLE", self.dir / "none.txt"),
                   mock.patch.object(tw, "_cache", {"mtime": None, "text": ""})]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_comments_are_left_out(self):
        self.file.write_text("# הערה\nהמראיין: Ryan.\n", encoding="utf-8")
        self.assertEqual(tw.their_world(), "המראיין: Ryan.")

    def test_terms_are_short_english_items_not_sentences(self):
        self.file.write_text(
            "התפקיד: AI security engineer. Using AI agents to find vulnerabilities in real code bases.\n"
            "מילים: Kubernetes, false positive, CI/CD, kubernetes, threat model.\n", encoding="utf-8")
        self.assertEqual(tw.their_terms(), ["Kubernetes", "false positive", "CI/CD", "threat model"])

    def test_no_file_no_terms(self):
        self.assertEqual(tw.their_terms(), [])

    def test_example_terms(self):
        with mock.patch.object(tw, "FILE", tw.ROOT / "their_world.example.txt"):
            self.assertIn("Kubernetes", tw.their_terms())


if __name__ == "__main__":
    unittest.main()
