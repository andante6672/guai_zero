from collections import Counter
import unittest

from guai_zero.game.hand_code import (
    compress_hand, decompress_hand, dense_count2sparse, dense_to_patch, patch_to_dense, subtract,
)

from tests.fixtures import cards


class HandCodeTests(unittest.TestCase):
    def test_dense_round_trip_retains_suits_and_jokers(self):
        hand = cards("S3 H3 H3 C3 D4 SJ SJ BJ")
        encoded = compress_hand(hand)
        self.assertIsInstance(encoded, bytes)
        self.assertEqual(len(encoded), 15)
        self.assertEqual(encoded[:2] + encoded[-2:], bytes.fromhex("49 10 02 01"))
        self.assertEqual(Counter(decompress_hand(encoded)), Counter(hand))

    def test_dense_counts_cover_full_unsigned_byte(self):
        hand = cards("S7 S7 S7 H7 H7 H7 D7 D7 D7 C7 C7 C7")
        self.assertEqual(compress_hand(hand)[4], 0xFF)
        for bad_hand in ("S7 S7 S7 S7", "BJ BJ BJ BJ"):
            with self.subTest(hand=bad_hand), self.assertRaises(ValueError):
                compress_hand(cards(bad_hand))

    def test_sparse_encoding_skips_empty_ranks_and_saturates_at_seven(self):
        hand = cards("S7 S7 S7 H7 H7 H7 D7 D7 D7 BJ")
        self.assertEqual(dense_count2sparse(compress_hand(hand)), bytes.fromhex("4E E2"))
        self.assertEqual(dense_count2sparse(compress_hand([])), b"")

    def test_sparse_natural_straight_is_marked_at_the_middle_rank(self):
        hand = compress_hand(cards("SA H2 D3 C4 S5"))
        self.assertEqual(dense_count2sparse(hand), bytes.fromhex("03 12 22 B2 C2"))
        with_joker = compress_hand(cards("SA H2 D3 C4 BJ"))
        self.assertTrue(all(not unit & 1 for unit in dense_count2sparse(with_joker)))

    def test_patch_round_trip_and_exact_deduction(self):
        hand = compress_hand(cards("S3 H3 H3 D5 BJ BJ"))
        remove = compress_hand(cards("H3 D5 BJ"))
        patch = dense_to_patch(remove)
        self.assertEqual(patch, bytes.fromhex("00 04 02 10 0E 01"))
        self.assertEqual(patch_to_dense(patch), remove)
        self.assertEqual(subtract(hand, patch), compress_hand(cards("S3 H3 BJ")))

    def test_deduction_cannot_borrow_from_other_suit(self):
        hand = compress_hand(cards("C7"))
        patch = dense_to_patch(compress_hand(cards("S7")))
        with self.assertRaisesRegex(ValueError, "Cards are not in hand"):
            subtract(hand, patch)

    def test_patch_rejects_malformed_records(self):
        for patch in ("00", "00 00", "00 01 00 02", "02 01 00 01", "0F 01", "0D 04"):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                patch_to_dense(bytes.fromhex(patch))
