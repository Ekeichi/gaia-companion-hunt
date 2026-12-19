"""Pull one source's rows from a DR4 CDN parquet table (EpochPhotometry, RvsEpochParametersSingle) by HTTP range reads.
usage: cdn_epoch.py <Folder/Table> <source_id> <out.parquet>"""
import io, sys, urllib.request
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
sys.path.insert(0, '/Users/antoine/perso/gaia-companion-hunt/step3_dr4')
from dr4_fetch import _Range, _region  # reuse the project's range reader + HEALPix region mapping

table, sid, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
base = f'https://cdn.gea.esac.esa.int/Gaia/gdr4/{table}'
files = {}
for line in urllib.request.urlopen(f'{base}/_data_file_sizes.txt', timeout=120).read().decode().splitlines():
    path, size = line.split()
    files.setdefault(path.split('/')[2].removeprefix('region='), []).append((path[2:], int(size)))
reg = _region(sid >> 47, files)
print('region', reg, len(files.get(reg, [])), 'files')
for path, size in files.get(reg, []):
    f = pq.ParquetFile(io.BufferedReader(_Range(f'{base}/{path}', size), 1 << 16))
    m, i = f.metadata, f.schema_arrow.get_field_index('source_id')
    for g in range(m.num_row_groups):
        st = m.row_group(g).column(i).statistics
        if st.min <= sid <= st.max:
            t = f.read_row_group(g)
            t = t.filter(pc.equal(t['source_id'], pa.scalar(sid, pa.int64())))
            if t.num_rows:
                pq.write_table(t, out)
                print('found', path, t.num_rows, 'rows')
                sys.exit(0)
print('not found')
