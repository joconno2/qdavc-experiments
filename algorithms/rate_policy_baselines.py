"""
Rate-response-to-change baselines for the implicit-vs-explicit comparison.

All three share the entry's Shuffling base + asymmetric 1/5th rule. They differ
ONLY in what they do to the mutation rate when constraints change:

  - NoReset (= the entry, mvp24):   rate is never touched on change; it rides.
  - ResetOnChange:                  rate reset to the initial mutation_rate on change.
  - BoostOnChange:                  rate set to rate_max on change (force exploration).

This isolates the paper's actual claim: given you re-shuffle on a (freely-signalled)
constraint change, you should NOT also reset/boost the mutation rate. The change
signal itself is provided by the benchmark, so this is a response-policy ablation,
not a detection-vs-no-detection comparison.
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), os.pardir, "framework"))
from mvp24_asymmetric_adapt import AsymmetricAdaptElites


class ResetOnChangeElites(AsymmetricAdaptElites):
    """Explicit response: reset rate to the initial value when constraints change."""
    def run_one_generation(self, cons_changed):
        if cons_changed:
            self.current_rate = self.mutation_rate
        return super().run_one_generation(cons_changed)


class BoostOnChangeElites(AsymmetricAdaptElites):
    """Explicit response: jump rate to rate_max (max exploration) when constraints change."""
    def run_one_generation(self, cons_changed):
        if cons_changed:
            self.current_rate = self.rate_max
        return super().run_one_generation(cons_changed)
