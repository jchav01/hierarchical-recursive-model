import unittest

import torch

from analogy import DEV, EDGES, ROWS, forms, score


class AnalogyTests(unittest.TestCase):
    def test_sentences(self):
        rows = ROWS.splitlines()
        texts = [s for row in rows for s in forms(row)]
        self.assertEqual(len(set(texts)), 252)
        verbs = [r.split("|")[1].split()[0] for r in rows]
        self.assertEqual(len(set(verbs)), 36)
        self.assertEqual(forms(rows[0])[4], "The door is opened by John.")
        self.assertEqual(forms(rows[1])[6], "Mary did not buy the house.")

    def test_same_destination(self):
        self.assertEqual(EDGES["sameB_present"], (1, 0))
        self.assertEqual(EDGES["sameB_affirmative"], (2, 0))

    def test_perfect_additive_world(self):
        # Independent coordinates for content, tense, polarity and other changes.
        identity = torch.eye(36).reshape(1, 18, 2, 1, 36).expand(-1, -1, -1, 7, -1)
        change = torch.eye(7)
        change[0] = 0
        change[6] = change[1] + change[2]
        x = torch.cat((identity, change.expand(1, 18, 2, 7, 7)), -1)
        result = score(x)
        for key in ["shift", "dev_average", "ten_candidates"]:
            self.assertTrue(result[key][:, DEV:].all())
        for key in ["copy", "unchanged", "wrong", "reverse"]:
            self.assertFalse(result[key].any())

    def test_ties_are_failures(self):
        self.assertFalse(score(torch.ones(1, 18, 2, 7, 4))["shift"].any())
