import unittest

from probabilistic_inference import Beta, Model, Normal, importance_sampling, metropolis_hastings


class InferenceTests(unittest.TestCase):
    def test_importance_sampling_beta_bernoulli(self):
        observations = [1, 1, 1, 0, 1]

        def likelihood(parameters, data):
            p = parameters["p"]
            if not 0 < p < 1:
                return float("-inf")
            import math
            return sum(math.log(p if value else 1 - p) for value in data)

        model = Model({"p": Beta(1, 1)}, likelihood, observations, "coin")
        result = importance_sampling(model, 12000, seed=7)
        # Beta(1,1) prior and four successes/one failure gives Beta(5,2), mean 5/7.
        self.assertAlmostEqual(result.summary()["p"]["mean"], 5 / 7, delta=0.035)
        self.assertGreater(result.diagnostics["effective_sample_size"], 0)
        self.assertEqual(result.status, "success")

    def test_metropolis_hastings_normal_mean(self):
        observations = [1.0, 1.1, 0.9, 1.2]

        def likelihood(parameters, data):
            return sum(Normal(parameters["mu"], 0.3).log_prob(x) for x in data)

        model = Model({"mu": Normal(0, 2)}, likelihood, observations, "normal-mean")
        result = metropolis_hastings(
            model, draws=6000, burn_in=1000, proposal_scales={"mu": 0.2}, seed=9
        )
        self.assertAlmostEqual(result.summary()["mu"]["mean"], 1.05, delta=0.12)
        self.assertGreater(result.diagnostics["acceptance_rate"], 0)
        self.assertLess(result.diagnostics["acceptance_rate"], 1)

    def test_result_is_json_compatible(self):
        import json
        model = Model({"x": Normal()}, lambda p, d: 0.0)
        result = metropolis_hastings(model, 10, seed=1)
        json.dumps(result.to_dict())


if __name__ == "__main__":
    unittest.main()
