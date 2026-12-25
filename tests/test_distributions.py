import math
import random
import unittest

from probabilistic_inference import Beta, Bernoulli, Categorical, Normal, Uniform


class DistributionTests(unittest.TestCase):
    def test_normal_log_density_at_mean(self):
        actual = Normal(0, 1).log_prob(0)
        self.assertAlmostEqual(actual, -0.5 * math.log(2 * math.pi))

    def test_normal_rejects_nonpositive_scale(self):
        with self.assertRaises(ValueError):
            Normal(0, 0)

    def test_bernoulli_boundaries(self):
        self.assertEqual(Bernoulli(1).log_prob(1), 0.0)
        self.assertEqual(Bernoulli(1).log_prob(0), -math.inf)

    def test_categorical_sampling(self):
        rng = random.Random(4)
        distribution = Categorical([0.0, 1.0])
        self.assertEqual(distribution.sample(rng), 1)

    def test_uniform_outside_support(self):
        self.assertEqual(Uniform(0, 1).log_prob(2), -math.inf)

    def test_beta_support(self):
        self.assertTrue(math.isfinite(Beta(2, 3).log_prob(0.5)))
        self.assertEqual(Beta(2, 3).log_prob(0), -math.inf)


if __name__ == "__main__":
    unittest.main()
