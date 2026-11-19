"""No physical model: resource guards, forced failures and throttled atomic history."""
import json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from c1_tail_validate_streamed import TailProgress

class BookkeepingTests(unittest.TestCase):
    def fixture(self):
        state=dict(time=0.,rss=1,disk=0,scans=0);writes=[]
        def disk():state['scans']+=1;return state['disk']
        ledger=TailProgress(dict(max_wall_seconds=10,max_RSS_bytes=100,max_disk_bytes=1000),lambda:state['time'],lambda:state['rss'],disk,lambda *args:writes.append(args))
        return ledger,state,writes
    def test_per_batch_guards_do_not_scan_and_progress_throttles(self):
        ledger,state,writes=self.fixture();ledger.guard(sync_disk=True);ledger.checkpoint('running_finite_cutoff_tails')
        for _ in range(1000):ledger.guard();ledger.checkpoint('running_finite_cutoff_tails')
        self.assertEqual(state['scans'],1);self.assertEqual(ledger.counts['resource_checks'],1001);self.assertEqual(len(writes),1)
        state['time']=.999;self.assertFalse(ledger.checkpoint('running_finite_cutoff_tails'))
        state['time']=1.;self.assertTrue(ledger.checkpoint('running_finite_cutoff_tails'))
        self.assertTrue(ledger.checkpoint('running_finite_cutoff_tails',{'complete':True},force=True))
        self.assertTrue(ledger.checkpoint('finite_cutoff_failed_raw_evidence_preserved',cause='physical control failure'))
        self.assertEqual(writes[-1][0],'finite_cutoff_failed_raw_evidence_preserved');self.assertEqual(len(writes),4)
        self.assertEqual(writes[-1][3]['checkpoint_writes'],4)
    def test_wall_rss_and_shard_disk_growth_fail_at_correct_guard(self):
        for kind,message in (('time','wall'),('rss','RSS')):
            ledger,state,writes=self.fixture();state[kind]=1001
            with self.assertRaisesRegex(RuntimeError,message):ledger.guard()
            ledger.checkpoint('finite_cutoff_failed_raw_evidence_preserved',cause=message)
            self.assertEqual(writes[-1][0],'finite_cutoff_failed_raw_evidence_preserved')
        ledger,state,writes=self.fixture();ledger.guard(sync_disk=True);state['disk']=1001
        ledger.guard()  # No output sync: no directory scan.
        with self.assertRaisesRegex(RuntimeError,'disk cap'):ledger.guard(sync_disk=True)
        ledger.checkpoint('finite_cutoff_failed_raw_evidence_preserved',cause='oversized written shard')
        self.assertEqual(writes[-1][2],'oversized written shard')
    def test_atomic_index_peak_cannot_silently_exceed_disk_and_failure_persists(self):
        with tempfile.TemporaryDirectory() as td:
            index=Path(td)/'index.json';index.write_text('old index')
            state=dict(time=0.);limits=dict(max_wall_seconds=10,max_RSS_bytes=100,max_disk_bytes=500)
            def writer(status,current,cause,statistics):
                text=json.dumps(dict(status=status,cause=cause,current=current));size=len(text.encode());old=index.stat().st_size
                delta=ledger.reserve_index_write(size,old,0,allow_failure=status=='finite_cutoff_failed_raw_evidence_preserved')
                index.write_text(text);ledger.accounted_disk_bytes+=delta
            ledger=TailProgress(limits,lambda:state['time'],lambda:1,lambda:index.stat().st_size,writer)
            ledger.guard(sync_disk=True);ledger.checkpoint('running_finite_cutoff_tails')
            state['time']=1.
            with self.assertRaisesRegex(RuntimeError,'atomic checkpoint'):ledger.checkpoint('running_finite_cutoff_tails',current='x'*1000)
            # Failure bypasses progress throttling, including immediately after a write.
            ledger.checkpoint('finite_cutoff_failed_raw_evidence_preserved',cause='disk budget')
            self.assertEqual(json.loads(index.read_text())['status'],'finite_cutoff_failed_raw_evidence_preserved')
            self.assertEqual(ledger.counts['checkpoint_writes'],2)
            self.assertEqual(ledger.counts['checkpoint_write_attempts'],3)
            # Explicit final synchronization detects a newly written oversized shard.
            ledger.disk_measure=lambda:1001
            with self.assertRaisesRegex(RuntimeError,'disk cap'):ledger.guard(sync_disk=True)

if __name__=='__main__':unittest.main()
