import unittest

from slug import legacy_slug


class TestLegacySlug(unittest.TestCase):
    def test_existing_urls_keep_underscores(self):
        self.assertEqual(legacy_slug("Hello World"), "hello_world")
