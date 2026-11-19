#!/usr/bin/env python3
"""Concrete recipes must stay unexecutable until real data are bound."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'solver/tools/rt_stage3'))
import formal_bindings_templates as ft
from final_qualification import read,sha


class TemplatesTest(unittest.TestCase):
    def test_recipe_expansion_and_missing_data_are_explicit(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);templates=root/'templates'
            ft.prepare(SimpleNamespace(plan=ROOT/'docs/RT_STAGE3_QUALIFICATION_PLAN.json',thermal_plan=ROOT/'docs/RT_STAGE3_THERMAL_CASE_PLAN.json',out=templates))
            record=read(templates/'recipes.json')
            self.assertEqual(sum(k.startswith('partition:') for k in record['recipes']),216)
            self.assertEqual(sum(k.startswith('restart:') for k in record['recipes']),12)
            self.assertEqual(sum(k.startswith('failure:') for k in record['recipes']),64)
            self.assertEqual(sum(k.startswith('failure_contract:') for k in record['recipes']),19)
            self.assertEqual(sum(k.startswith('performance:') for k in record['recipes']),10)
            for pin in record['input_templates']:self.assertEqual(sha(templates/pin['path']),pin['sha256'])
            out=root/'bound'
            ft.materialize(SimpleNamespace(templates=templates,values=templates/'values-template.json',source_root=ROOT,evidence_root=root/'native',out=out))
            bindings=read(out/'bindings.json');pending=read(out/'UNRESOLVED.json')
            self.assertGreater(len(bindings['tasks']),300)
            self.assertTrue(pending['pending_tokens'])
            self.assertIsNone(bindings['physical_data'])
            self.assertNotIn('real_EOS_thermal:solar-thermal-planck-dt0',bindings['tasks'])
            with self.assertRaises(ValueError):ft.materialize(SimpleNamespace(templates=templates,values=templates/'values-template.json',source_root=ROOT,evidence_root=root/'native',out=out))


if __name__=='__main__':unittest.main()
