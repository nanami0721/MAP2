#!/usr/bin/env python3
"""Concrete recipes must stay unexecutable until real data are bound."""
import os
import re
import copy
from unittest.mock import patch
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'solver/tools/rt_stage3'))
import formal_bindings_templates as ft
from final_qualification import read,sha,write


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
            self.assertEqual(sum(k.startswith('gate:opacity_') for k in record['recipes']),5)
            references=[r for key,r in record['recipes'].items() if key.startswith('flow_time_reference:')]
            self.assertEqual(len(references),96)
            for reference in references:
                argv=reference['commands'][0]['argv']
                self.assertEqual(argv[argv.index('--diagnostics')+1],'every-step')
            for pin in record['input_templates']:self.assertEqual(sha(templates/pin['path']),pin['sha256'])
            out=root/'bound'
            ft.materialize(SimpleNamespace(templates=templates,values=templates/'values-template.json',source_root=ROOT,evidence_root=root/'native',out=out))
            bindings=read(out/'bindings.json');pending=read(out/'UNRESOLVED.json')
            self.assertGreater(len(bindings['tasks']),300)
            self.assertTrue(pending['pending_tokens'])
            self.assertIsNone(bindings['physical_data'])
            self.assertNotIn('real_EOS_thermal:solar-thermal-planck-dt0',bindings['tasks'])
            final=root/'merged'
            ft.materialize(SimpleNamespace(templates=templates,values=templates/'values-template.json',source_root=ROOT,evidence_root=root/'native',out=final,suite_bindings=[out/'bindings.json']))
            self.assertEqual(read(final/'bindings.json')['tasks'],bindings['tasks'])
            self.assertFalse((final/'inputs').exists())
            with self.assertRaises(ValueError):ft.materialize(SimpleNamespace(templates=templates,values=templates/'values-template.json',source_root=ROOT,evidence_root=root/'native',out=out))


    def test_external_adapters_reject_stale_source_tokens_duplicates_and_changed_pins(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);input=root/'input';input.write_text('nx=4\n');path=root/'external.json'
            binding=dict(commands=[dict(argv=['python','adapter','--expected-source','actual'],expect=0,role='validate',timeout_seconds=10)],
                input=dict(path=str(input),sha256=sha(input)),raw_receipt_paths=[str(root/'future')])
            document=dict(expected_source_sha256='actual',tasks={'gate:example':binding})
            pattern=re.compile(r'__[A-Za-z0-9_:.\-]+__')
            def merge(d,paths=None):
                write(path,d)
                with patch.object(ft,'source_sha',return_value='actual'):
                    return ft.external_bindings(paths or [path],{'gate:example'},ROOT,lambda text:text,pattern)
            result,receipts=merge(document)
            self.assertEqual(result['gate:example'],binding);self.assertEqual(receipts[0]['sha256'],sha(path))
            for wrong in [dict(document,template_only=True),dict(document,expected_source_sha256='old'),dict(tasks={'unknown':binding})]:
                with self.assertRaises(ValueError):merge(wrong)
            wrong=copy.deepcopy(document);wrong['tasks']['gate:example']['commands'][0]['argv'][-1]='old'
            with self.assertRaisesRegex(ValueError,'stale'):merge(wrong)
            wrong=copy.deepcopy(document);wrong['tasks']['gate:example']['commands'][0]['argv'][-1]='__SOURCE__'
            with self.assertRaisesRegex(ValueError,'unresolved'):merge(wrong)
            with self.assertRaisesRegex(ValueError,'duplicate'):merge(document,[path,path])
            input.write_text('nx=8\n')
            with self.assertRaises(ValueError):merge(document)


if __name__=='__main__':unittest.main()
