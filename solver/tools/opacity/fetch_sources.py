#!/usr/bin/env python3
"""Bounded, hash-pinned acquisition into an ignored/external raw cache.

Never downloads the complete1.58GB HI archive. HI application reads are capped
at the independently verified8,000,001byte prefix even if HTTP ignores Range.
Whole ZIP CRC is explicitly not verified. Existing mismatched files are never
overwritten. Raw papers/Korg notices stay in the cache, outside tracked data.
"""
import argparse,datetime,hashlib,json,re,struct,tempfile,urllib.request,uuid,zlib
from pathlib import Path

REPO=Path(__file__).resolve().parents[3]
KORG='https://raw.githubusercontent.com/ajwheeler/Korg.jl/6eae59ac03a595d94317b4ca32fb97415bee97a0/'
H1_URL='https://norad.astronomy.osu.edu/h1/px.h1.1-800.user.zip'
H1_PREFIX_BYTES=8000001
H1_PREFIX_SHA='04369dc804104087cff69608ef500660258786c768dbd0d0f3c5a7c7e5c2dd94'
H1_SUBSET_SHA='b8bf667b54ada12e72c3a3fecf94b3d49ed5b933743aa5db0ee293a81775973c'
SOURCES={
 'h1.px.1-40.extracted.txt':(H1_URL,30389629,H1_SUBSET_SHA),
 'he1.px.ls.txt':('https://norad.astronomy.osu.edu/he1/he1.px.ls.txt',7723106,'8ee47074a6ad2af98ae7e21d4c7464f8b2c89d286c2f2c0163d8fef243ebd552'),
 'he1.en.ls.txt':('https://norad.astronomy.osu.edu/he1/he1.en.ls.txt',13954,'79ed8b8f9f2cdf0c455d35fefa1f41cc564222d67eb211e3256d2dfc8fc0b3ec'),
 'gauntff.dat':('https://data.nublado.org/gauntff/gauntff.dat',333105,'07312b2068393c39acac6fb7478003060210b936b0547e8569749a792b851cf7'),
 'McLaughlin2017Hminusbf.dat':(KORG+'data/McLaughlin2017Hminusbf.dat',1903022,'ae9e87c5be653e617355f94fd3468cfc09a97cd0adca819417c48360e48586ac'),
 'John1988.pdf':('https://articles.adsabs.harvard.edu/pdf/1988A%26A...193..189J',92926,'0690edd97eebfa79fd6390a5385422ab9fdff555b7a51b35ae547409d37875ce'),
 'Korg-LICENSE':(KORG+'LICENSE',1520,'dccdd7f727d55b9a42e42ed7c98e58a24bae3aacc276f55d4fc72ff855d3dae2'),
 'gauntff-license.txt':('https://data.nublado.org/gauntff/license.txt',None,'68a5ea05577479ebae97b9a2c388b305a159dc408fe80c77382b45a9c4579b34'),
 'norad-index.html':('https://norad.astronomy.osu.edu/',156086,'ba94f2310f90e89a85445195d67cb83607c0edcaa6e383b37fb5af36b5a7ca3f')}


def digest(data):return hashlib.sha256(data).hexdigest()


def bounded_response(response,limit,exact_prefix=False):
    """Only ask for remaining permitted bytes, never response.read() unbounded."""
    chunks=[];total=0
    while total<limit:
        block=response.read(min(1<<16,limit-total))
        if not block:break
        chunks.append(block);total+=len(block)
    if exact_prefix and total!=limit:raise ValueError('incomplete verified HI prefix')
    return b''.join(chunks)


def download(url,limit,prefix=False):
    headers={'Accept-Encoding':'identity','User-Agent':'MAP-continuum-source-fetch/1.0'}
    if prefix:headers['Range']=f'bytes=0-{H1_PREFIX_BYTES-1}'
    request=urllib.request.Request(url,headers=headers)
    with urllib.request.urlopen(request,timeout=60) as response:
        status=response.status
        if status not in (200,206):raise ValueError(f'HTTP status{status}')
        if prefix and status==206:
            content_range=response.headers.get('Content-Range','')
            if not content_range.startswith(f'bytes 0-{H1_PREFIX_BYTES-1}/'):
                raise ValueError('unexpected HI Content-Range: '+content_range)
        data=bounded_response(response,limit,exact_prefix=prefix)
        receipt=dict(url=url,final_url=response.url,http_status=status,application_bytes_read=len(data),
                     application_read_limit=limit,content_range=response.headers.get('Content-Range'),
                     content_length=response.headers.get('Content-Length'),Range_ignored=bool(prefix and status==200))
    return data,receipt


def extract_h1(prefix):
    if len(prefix)!=H1_PREFIX_BYTES or digest(prefix)!=H1_PREFIX_SHA:raise ValueError('unverified HI ZIP prefix')
    if len(prefix)<30:raise ValueError('short ZIP local header')
    sig,version,flags,method,mtime,mdate,crc,compressed_size,size,filename_n,extra_n=struct.unpack('<4s5H3I2H',prefix[:30])
    if sig!=b'PK\x03\x04' or method!=8:raise ValueError('unexpected HI ZIP first-member header')
    member=prefix[30:30+filename_n].decode('ascii')
    if member!='px.h1.1-800.user':raise ValueError('unexpected HI ZIP member '+member)
    offset=30+filename_n+extra_n
    decoder=zlib.decompressobj(-zlib.MAX_WBITS)
    decoded=decoder.decompress(prefix[offset:],64<<20)
    if decoder.unconsumed_tail:raise ValueError('HI prefix expansion exceeded64MiB cap')
    lines=decoded.splitlines(keepends=True)
    start=next(i for i,s in enumerate(lines) if b':Z,nc,isc,ilc,ipc' in s)+1
    found=set();i=start;stop=None
    while i<len(lines):
        if not lines[i].strip():i+=1;continue
        header=re.match(rb'\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*:',lines[i])
        if header is None:raise ValueError('bad HI block header')
        spin,L,parity,n=map(int,header.groups())
        if n>40:stop=i;break
        binding,count=lines[i+1].split();count=int(count)
        if spin!=2 or parity!=L%2 or not(1<=n<=40 and 0<=L<n) or not 2<=count<=100000:
            raise ValueError('invalid HI block identity/count')
        if (n,L) in found:raise ValueError('duplicate HI state')
        end=i+2+count
        if end>len(lines):raise ValueError('incomplete required HI block')
        for line in lines[i+2:end]:
            if len(line.split())!=3:raise ValueError('incomplete HI numeric record')
        found.add((n,L));i=end
        if len(found)==820:stop=i;break
    if found!={(n,L) for n in range(1,41) for L in range(n)} or stop is None:raise ValueError('prefix lacks complete n1..40')
    subset=b''.join(lines[:stop])
    if len(subset)!=30389629 or digest(subset)!=H1_SUBSET_SHA:raise ValueError('HI subset byte identity mismatch')
    return subset,dict(compressed_member=member,method='raw DEFLATE verified prefix; all820 complete nl blocks',
       prefix_bytes=len(prefix),prefix_sha256=digest(prefix),decoded_prefix_bytes=len(decoded),
       subset_bytes=len(subset),subset_sha256=digest(subset),records=len(found),
       archive_crc_verified=False,deflate_stream_complete=decoder.eof)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--destination',type=Path,default=REPO/'build/rt-stage3-opacity-sources')
    ap.add_argument('--only',nargs='+',choices=list(SOURCES));ap.add_argument('--validate-cache',action='store_true')
    ap.add_argument('--local-h1-prefix',type=Path,help='offline extraction test using the exact verified prefix')
    args=ap.parse_args();destination=args.destination.resolve()
    if destination.is_relative_to(REPO) and not destination.is_relative_to(REPO/'build'):
        raise ValueError('raw data/papers/notices must go to an ignored build or external cache')
    destination.mkdir(parents=True,exist_ok=True)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    receipt_path=destination/f'acquisition-{stamp}-{uuid.uuid4().hex[:8]}.json'
    receipt=dict(status='acquiring',tool_sha256=digest(Path(__file__).read_bytes()),sources=[],
        research_data_terms='NORAD CC BY-NC4.0; original/Korg notices retained in cache; do not infer upstream Hminus terms from Korg BSD3',
        Hminus_archive_history='Frozen Korg.dat already removed one out-of-monotonic-order source line; no additional changes by this fetcher')
    try:
        for name in args.only or list(SOURCES):
            url,size,expected=SOURCES[name];target=destination/name
            row=dict(file=name,url=url,sha256=expected)
            if target.exists():
                if digest(target.read_bytes())!=expected:raise ValueError('existing cache hash mismatch; retained '+str(target))
                row['status']='reused_verified'
            else:
                if args.validate_cache:raise ValueError('missing cache input '+name)
                if name=='h1.px.1-40.extracted.txt':
                    if args.local_h1_prefix:
                        prefix=args.local_h1_prefix.read_bytes();http=dict(source='verified_local_prefix',path=str(args.local_h1_prefix))
                    else:prefix,http=download(url,H1_PREFIX_BYTES,True)
                    data,extraction=extract_h1(prefix);row.update(http=http,extraction=extraction)
                else:
                    data,http=download(url,(size+1) if size else (1<<20));row['http']=http
                    if size is not None and len(data)!=size:raise ValueError('source byte count mismatch '+name)
                if digest(data)!=expected:
                    part=destination/(name+'.mismatched-'+uuid.uuid4().hex[:8]+'.part');part.write_bytes(data)
                    raise ValueError('download hash mismatch; bytes retained '+str(part))
                if name.endswith('.pdf') and not data.startswith(b'%PDF-'):raise ValueError('not the pinned original PDF')
                with target.open('xb') as output:output.write(data)
                row['status']='downloaded_verified'
            receipt['sources'].append(row);receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
            print(name,row['status'],flush=True)
        receipt['status']='complete_selected_cache_verified'
    except Exception as error:
        receipt.update(status='failed_no_unverified_input_published',error=repr(error));raise
    finally:receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
    print('acquisition receipt '+str(receipt_path))


if __name__=='__main__':main()
