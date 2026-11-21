#!/usr/bin/env python3
"""Manufactured phase clocks distinguish settling and post-stationarity time."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from phase42_acceptance import SIGMA_SB, physical_report, sampled_windows, settled_measurement, turnover_clock


class HybridFluxAcceptanceTest(unittest.TestCase):
    def report(self, use_weak=True, **changes):
        plan = json.loads((Path(__file__).resolve().parents[1] /
            "solver/inputs/phase4/phase42-acceptance-plan.json").read_text())
        role = {"cut_cells": 2, "overlap_cells": 1}
        hybrid = {"min_overlap_absorption_tau": 200., "max_diffusion_knudsen": .02,
                  "max_overlap_native_flux_error": .5, "max_overlap_native_flux_error_axis": [.5, .02, 0.],
                  "max_overlap_opacity_asymptote_error": .02,
                  "absolute_sc_defect_cgs": 0., "merged_flux_closure_cgs": 0.}
        if use_weak:
            role["overlap_flux_admission"] = "local_tangent_flux_and_cell_heating_v1"
            hybrid.update(max_overlap_strong_flux_error=.02, max_overlap_strong_flux_error_axis=[0., .02, 0.],
                          max_overlap_weak_flux_jump_ratio=1.e-5, max_overlap_weak_heating_ratio=.001,
                          weak_overlap_faces=4)
        hybrid.update(changes)
        stages = [{"stage": i, "absolute_source_cgs": 1., "absolute_boundary_flux_cgs": 1.,
                   "hybrid": hybrid} for i in range(2)]
        config = {"ndim": 2, "physics": "euler", "bounds": [0, 1, 0, 1], "unit_length": 1.,
                  "global_shape": [4, 4, 1], "radiation": {"hybrid": role}}
        summary = {"config": config, "new_accepted_steps": 1, "ndim": 2, "backend": "Serial",
                   "peak_process_memory_by_rank": [1.], "source_sha256": "", "binary_sha256": "",
                   "input_sha256": ""}
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "radiation_steps.jsonl").write_text(json.dumps({"stages": stages}) + "\n")
            return physical_report(run, summary, plan, None, True)

    def test_switch_uses_pinned_policy(self):
        self.assertEqual(self.report(False)["reasons"], ["maximum_native_flux_relative_error"])
        result = self.report()
        self.assertEqual(result["status"], "manufactured_pass")
        self.assertEqual(result["observed"]["maximum_native_flux_relative_error"], .5)

    def test_three_independent_limits(self):
        for key, value, reason in [
            ("max_overlap_strong_flux_error", .101, "maximum_strong_flux_relative_error"),
            ("max_overlap_weak_flux_jump_ratio", .000101, "maximum_weak_flux_jump_ratio"),
            ("max_overlap_weak_heating_ratio", .0101, "maximum_weak_heating_ratio"),
        ]:
            with self.subTest(key=key):
                self.assertEqual(self.report(**{key: value})["reasons"], [reason])

    def test_invalid_weak_metrics(self):
        for changes in [{"weak_overlap_faces": 0}, {"max_overlap_weak_heating_ratio": float("nan")}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.report(**changes)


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
