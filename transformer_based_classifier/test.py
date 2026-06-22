import gzip
import json
with gzip.open('training-data.jsonl.gz', 'rt') as fp:
    for line in fp:
        data = json.loads(line)
        assert len(data['formulas']) == 10





