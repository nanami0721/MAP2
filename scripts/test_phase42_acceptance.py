#!/usr/bin/env python3
"""Manufactured phase clocks distinguish settling and post-stationarity time."""

import json
from pathlib import Path
import unittest

import numpy as np

from phase42_acceptance import SIGMA_SB, sampled_windows, settled_measurement, turnover_clock


class TurnoverAcceptanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[1]
        cls.settings=json.loads((root/"solver/inputs/phase4/phase42-acceptance-plan.json").read_text())["statistics"]

    def _windows(self, terminal):
        t=np.arange(terminal*10+1)/10
        speed=np.ones_like(t)
        upflow=.5*np.ones_like(t)
        mass=np.ones_like(t)
        thermal=10.*np.ones_like(t)
        p=SIGMA_SB*self.settings["nominal_teff_K"]**4
        rates=np.array([[0.,terminal,p,p]])
        return sampled_windows(t,speed,upflow,mass,thermal,turnover_clock(t,speed,1.),rates,1.,self.settings)

    def test_count_excludes_warmup(self):
        verdict=settled_measurement(self._windows(9),self.settings)
        self.assertEqual(verdict["status"],"pass")
        self.assertEqual(verdict["stationary_start_seconds"],3.)
        self.assertEqual(verdict["production_time_window_seconds"],[3.,8.])
        self.assertEqual(verdict["counted_turnovers"],5)

    def test_collected_window_failure_resets_count(self):
        windows=self._windows(10)
        windows[4]["stationary_within_window"]=False
        verdict=settled_measurement(windows,self.settings)
        self.assertEqual(verdict["status"],"collecting_after_stationarity")
        self.assertEqual(verdict["stationary_start_seconds"],8.)
        self.assertEqual(verdict["counted_turnovers"],2)

    def test_waits_for_all_five(self):
        verdict=settled_measurement(self._windows(7),self.settings)
        self.assertEqual(verdict["status"],"collecting_after_stationarity")
        self.assertEqual(verdict["counted_turnovers"],4)


if __name__=="__main__":
    unittest.main()
