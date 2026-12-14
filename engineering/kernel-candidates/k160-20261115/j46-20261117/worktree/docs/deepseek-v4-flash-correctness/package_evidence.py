#!/usr/bin/env python3
"""CPU-only allowlisted evidence copier. Source files are always read-only.

Usage: python3 package_evidence.py mapping.json aliases.json
Or: python3 package_evidence.py --json '<mapping JSON>' '<aliases JSON>'
mapping: published relative path -> original absolute path
aliases: original path/host -> stable alias, longest substitutions first
The mapping and aliases stay local; only the sanitized manifest is published.
"""
import hashlib
import difflib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(mapping, aliases, append=False, refresh=False):
    def sanitize(text):
        for original in sorted(aliases, key=len, reverse=True):
            text = text.replace(original, aliases[original])
        return text

    entries = json.loads((ROOT / 'MANIFEST.json').read_text())['files'] if append or refresh else []
    if refresh:
        entries = [entry for entry in entries if entry['published_path'] not in mapping]
    for target, original in mapping.items():
        if any(entry['published_path'] == target for entry in entries):
            raise ValueError('Duplicate manifest destination; rebuild full allowlist instead')
        if isinstance(original, dict):
            parts, parents = [], []
            for pair in original['diff']:
                before = Path(pair['before']).read_bytes() if pair.get('before') else b''
                after = Path(pair['after']).read_bytes()
                parts.extend(difflib.unified_diff(before.decode().splitlines(True), after.decode().splitlines(True),
                    fromfile='a/' + pair['path'] if pair.get('before') else '/dev/null',
                    tofile='b/' + pair['path']))
                parents.append({'path': pair['path'], 'before_sha256': sha(before) if pair.get('before') else None,
                    'after_sha256': sha(after), 'before_locator': sanitize(pair.get('before', 'new file')),
                    'after_locator': sanitize(pair['after'])})
            raw = ''.join(parts).encode()
            source = Path(target)
            locator = 'generated unified diff; original input hashes recorded below'
        else:
            source = Path(original)
            raw = source.read_bytes()
            parents = None
            locator = sanitize(str(source))
        if len(raw) > 2_000_000:
            raise ValueError(f'Oversized source: {source.name}')
        normalized = sanitize(raw.decode())
        if re.search(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\bhf_[A-Za-z0-9]{25,}|\bghp_[A-Za-z0-9]{25,}', normalized):
            raise ValueError('Credential-like material: exclude source and review')
        if source.suffix == '.json':
            json.loads(normalized)
        output = (ROOT / target).resolve()
        if not output.is_relative_to(ROOT) or (parents is None and source.resolve() == output):
            raise ValueError('Unsafe output or source overwrite')
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(normalized)
        entries.append({
            'published_path': target,
            'source_locator': locator,
            'original_sha256': sha(raw), 'original_bytes': len(raw),
            'published_sha256': sha(output.read_bytes()),
            'published_bytes': output.stat().st_size,
            'transformation': 'private path/host alias substitution' if raw != output.read_bytes() else 'byte-identical',
        })
        if parents is not None:
            entries[-1]['diff_inputs'] = parents
            entries[-1]['transformation'] = 'generated unified diff, then private path/host alias substitution'
    (ROOT / 'MANIFEST.json').write_text(json.dumps({
        'format': 1,
        'purpose': 'Sanitized source-and-evidence publication; NOT a complete sealed recovery archive',
        'snapshot_date_utc': '2026-11-03',
        'files': entries,
    }, indent=2) + '\n')


if __name__ == '__main__':
    if sys.argv[1] == '--verify-originals':
        aliases = json.loads(sys.argv[2])
        def resolve(locator):
            for original, alias in sorted(aliases.items(), key=lambda item: len(item[1]), reverse=True):
                locator = locator.replace(alias, original)
            return Path(locator)
        entries = json.loads((ROOT / 'MANIFEST.json').read_text())['files']
        checks = 0
        for entry in entries:
            if 'diff_inputs' in entry:
                for pair in entry['diff_inputs']:
                    for prefix in ('before', 'after'):
                        if pair[prefix + '_sha256'] is not None:
                            assert sha(resolve(pair[prefix + '_locator']).read_bytes()) == pair[prefix + '_sha256'], entry['published_path']
                            checks += 1
            else:
                assert sha(resolve(entry['source_locator']).read_bytes()) == entry['original_sha256'], entry['published_path']
                checks += 1
        print(json.dumps({'original_source_hash_checks': checks, 'all_unchanged': True}))
    elif sys.argv[1] in ('--json', '--append-json', '--refresh-json'):
        build(json.loads(sys.argv[2]), json.loads(sys.argv[3]), append=sys.argv[1] == '--append-json', refresh=sys.argv[1] == '--refresh-json')
    else:
        build(json.loads(Path(sys.argv[1]).read_text()), json.loads(Path(sys.argv[2]).read_text()))
