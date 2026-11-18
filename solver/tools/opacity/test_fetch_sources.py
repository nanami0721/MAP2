"""Acquisition cap/short-read and independently pinned extraction regressions."""
import os,unittest
from pathlib import Path
from fetch_sources import bounded_response,extract_h1,digest,H1_SUBSET_SHA,H1_PREFIX_BYTES


class SyntheticServer:
    def __init__(self,size=None):self.size=size;self.total=0;self.requests=[]
    def read(self,n):
        self.requests.append(n)
        count=n if self.size is None else min(n,self.size-self.total)
        self.total+=count
        return b'x'*count


class FetchTests(unittest.TestCase):
    def test_server_ignoring_range_cannot_trigger_full_archive_read(self):
        server=SyntheticServer();data=bounded_response(server,H1_PREFIX_BYTES,True)
        self.assertEqual(len(data),H1_PREFIX_BYTES);self.assertEqual(server.total,H1_PREFIX_BYTES)
        self.assertLessEqual(max(server.requests),65536)
        self.assertTrue(all(n>0 for n in server.requests))

    def test_short_prefix_and_unpinned_prefix_fail(self):
        with self.assertRaises(ValueError):bounded_response(SyntheticServer(1000),H1_PREFIX_BYTES,True)
        with self.assertRaises(ValueError):extract_h1(b'not-a-frozen-ZIP-prefix')

    @unittest.skipUnless(os.environ.get('MAP_H1_PREFIX'),'requires independently acquired pinned HI prefix')
    def test_complete820record_extraction_matches_independent_source_hash(self):
        subset,receipt=extract_h1(Path(os.environ['MAP_H1_PREFIX']).read_bytes())
        self.assertEqual(digest(subset),H1_SUBSET_SHA);self.assertEqual(receipt['records'],820)
        self.assertFalse(receipt['archive_crc_verified']);self.assertFalse(receipt['deflate_stream_complete'])


if __name__=='__main__':unittest.main()
