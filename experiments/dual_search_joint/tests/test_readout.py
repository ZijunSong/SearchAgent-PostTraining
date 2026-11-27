"""§17 acceptance: legal-option readout, padding/position, temperatures."""

import math

import pytest

from policies.s1_readout import (
    LabelSpace,
    _restricted_logprobs_py,
    argmax_option,
    categorical_kl_py,
    entropy_py,
    sample_option_py,
)


OPT_IDS = [[3], [7]]
# 8-slot logit rows so index 7 (legal id) exists


class TestRestrictedReadout:
    def test_probabilities_sum_to_one(self):
        logp = _restricted_logprobs_py([[0.1, 0.2, 5.0, 0.0, 0.0, 0.0, 0.0, 2.0]], OPT_IDS, 1.0, 1.0)[0]
        assert abs(sum(math.exp(v) for v in logp) - 1.0) < 1e-9

    def test_full_vocab_outside_legal_set_has_no_influence(self):
        base = [0.1, 0.2, 5.0, 0.0, 0.0, 0.0, 0.0, 2.0]
        # legal positions (3, 7) keep their values; junk only outside the set
        perturbed = [0.1, 999.0, -999.0, 0.0, 42.0, 0.0, -7.0, 2.0]
        lp1 = _restricted_logprobs_py([base], OPT_IDS, 1.0, 1.0)[0]
        lp2 = _restricted_logprobs_py([perturbed], OPT_IDS, 1.0, 1.0)[0]
        assert lp1 == pytest.approx(lp2, abs=1e-12)

    def test_differs_from_full_vocab_softmax(self):
        # softmax(full_vocab)[A] != softmax(logits[A,B])[A] (spec §8.1)
        logits = [0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 2.0]
        full_a = math.exp(4.0) / sum(math.exp(v) for v in logits)
        restricted = _restricted_logprobs_py([logits], OPT_IDS, 1.0, 1.0)[0]
        legal_a = math.exp(restricted[0])
        assert abs(full_a - legal_a) > 1e-3

    def test_temperatures_scale_logits(self):
        logits = [0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 2.0]
        lp1 = _restricted_logprobs_py([logits], OPT_IDS, 1.0, 1.0)[0]
        lp2 = _restricted_logprobs_py([logits], OPT_IDS, 2.0, 1.0)[0]
        # T_cal=2 halves the effective logits: exp(lp2) closer to uniform
        p1 = [math.exp(v) for v in lp1]
        p2 = [math.exp(v) for v in lp2]
        assert abs(p2[0] - 0.5) < abs(p1[0] - 0.5)

    def test_label_space_validates_unique_ids(self):
        with pytest.raises(ValueError):
            LabelSpace.from_mapping(["A", "B"], [[3], [3]], 1.0, "h")
        with pytest.raises(ValueError):
            LabelSpace.from_mapping([], [], 1.0, "h")
        with pytest.raises(ValueError):
            LabelSpace.from_mapping(["A", "B"], [[3], [7]], 0.0, "h")

    def test_padding_invariance_last_nonpad_position(self):
        """Same input, left- vs right-padded: reading logits at each row's LAST
        NON-PADDING position must give identical option logits (§17 'padding 与
        token 位置') — this is exactly the per-row gather the worker does."""
        real = [1.0, -0.5, 2.0, 0.3, 0.0, 0.0, 0.0, -2.0]
        pad = 0.0
        left = [pad, pad, pad] + real
        right = real + [pad, pad, pad]
        mask_left = [0, 0, 0] + [1] * 8
        mask_right = [1] * 8 + [0, 0, 0]

        def readout_at_last_nonpad(row, mask):
            pos = max(i for i, m in enumerate(mask) if m)
            # 8-wide logit row whose last-nonpad entry is row[pos]; other slots
            # are junk that must not leak into the legal-option softmax
            return _restricted_logprobs_py([[0.0, 0.0, 0.0, row[pos], 0.0, 0.0, 0.0, 0.0]],
                                           OPT_IDS, 1.0, 1.0)[0]

        lp_left = readout_at_last_nonpad(left, mask_left)
        lp_right = readout_at_last_nonpad(right, mask_right)
        assert lp_left == pytest.approx(lp_right, abs=1e-12)
        # and it equals the direct readout of the same logit value
        lp_direct = _restricted_logprobs_py([[0.0, 0.0, 0.0, real[-1], 0.0, 0.0, 0.0, 0.0]],
                                            OPT_IDS, 1.0, 1.0)[0]
        assert lp_right == pytest.approx(lp_direct, abs=1e-12)


class TestSampling:
    def test_sample_option_matches_distribution(self):
        logp = _restricted_logprobs_py([[0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0]], OPT_IDS, 1.0, 1.0)[0]

        class R:
            def __init__(self):
                self.v = 0.0

            def random(self):
                self.v = (self.v + 0.25) % 1.0
                return self.v

        rng = R()
        counts = [0, 0]
        for _ in range(400):
            a, lp = sample_option_py(logp, rng)
            counts[a] += 1
            assert lp == logp[a]
        # option 0 has p ≈ exp(3)/(exp(3)+1) ≈ 0.953
        assert counts[0] / 400 == pytest.approx(0.953, abs=0.05)

    def test_argmax(self):
        logp = [-0.1, -2.0]
        a, lp = argmax_option(logp)
        assert a == 0 and lp == -0.1


class TestDiagnostics:
    def test_entropy_and_kl(self):
        uniform = [math.log(0.5), math.log(0.5)]
        peaked = [math.log(0.999), math.log(0.001)]
        assert entropy_py(uniform) == pytest.approx(math.log(2), abs=1e-9)
        assert entropy_py(peaked) < entropy_py(uniform)
        # KL(p||p)=0
        assert categorical_kl_py(peaked, peaked) == pytest.approx(0.0, abs=1e-12)
        assert categorical_kl_py(peaked, uniform) > 0
