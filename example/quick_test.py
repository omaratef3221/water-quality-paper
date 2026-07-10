"""Quick test: runs the calibration audit on the included 3-well sample
(Finnish GGMN wells, 65 held-out well-months) and checks the headline numbers.

Run from the repository root:
    python example/quick_test.py

Expected output ends with: QUICK TEST PASSED
Runtime: a few seconds; needs only numpy + pandas.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'calibration_audit'))
from run_calibration_audit import audit

here = os.path.dirname(os.path.abspath(__file__))
s = audit(os.path.join(here, 'sample_predictions_quantiles.csv'),
          os.path.join(here, 'sample_observations_monthly.csv'),
          os.path.join(here, 'quick_test_output'))

assert s['wells'] == 3, s
assert s['well_months'] == 65, s
assert abs(s['coverage_80'] - 0.908) < 0.01, s
assert abs(s['median_crps_m'] - 0.090) < 0.005, s
print('QUICK TEST PASSED')
