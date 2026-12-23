import unittest
from unittest.mock import patch

import spacy
from final import summarizer


class TestSummaries(unittest.TestCase):
    def summarize(self, text):
        with patch('final.spacy.load', return_value=spacy.blank('en')):
            return summarizer(text)

    def test_short(self):
        self.assertEqual(self.summarize('Cloud jobs resumed.')[0], 'Cloud jobs resumed.')

    def test_word_counts(self):
        result = self.summarize('Cloud   jobs resumed.')
        self.assertEqual(result[2:], (3, 3))

    def test_no_content(self):
        for value in ('', '   ', '... !', 'the and a'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.summarize(value)

    def test_source_order(self):
        passage = 'Cloud cloud. Birds. Trees. Rain. Snow. Sun. Jobs jobs jobs.'
        self.assertEqual(self.summarize(passage)[0], 'Cloud cloud. Jobs jobs jobs.')
