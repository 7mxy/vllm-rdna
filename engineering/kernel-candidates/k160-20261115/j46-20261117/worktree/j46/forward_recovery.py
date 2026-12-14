"""Finite diagnostic correction protocol. Never retries unsafe/model failures."""
import hashlib,json,time
from pathlib import Path
import urllib.error

HERE=Path(__file__).resolve().parent
RECOVERABLE={'memory_accounting','diagnostic_metadata','diagnostic_event_budget','diagnostic_retention_budget','diagnostic_attribution','harness_telemetry','harness_http_schema'}
class DiagnosticFailure(RuntimeError): pass


def classify(exc,directory):
    text=str(exc)
    if 'Strict diagnostic output comparison failed' in text:
        return dict(recoverable=False,failure_class='numerical_mismatch',reason=text)
    admissions=[]
    for path in (directory/'evidence').glob('*admission-step*-pid*.json'):
        try: admissions.append(json.loads(path.read_text()))
        except ValueError: return dict(recoverable=False,failure_class='unknown_worker_failure',reason='Unreadable admission evidence')
    if any(row.get('unsafe') for row in admissions):
        return dict(recoverable=False,failure_class='unsafe_memory',reason=text)
    markers=[]
    for path in (directory/'evidence').glob('diagnostic-failure-*.json'):
        markers.append(json.loads(path.read_text()))
    classes={row.get('failure_class') for row in markers}
    invalid=('Out-of-range active index','Nonmonotonic row pointer','not materialized','Physical block out of bounds','not the native sparse consumer')
    if any(any(token in row.get('error','') for token in invalid) for row in markers):
        return dict(recoverable=False,failure_class='unresolved_csr_or_model_state',reason=text,markers=markers)
    if isinstance(exc,DiagnosticFailure) and markers and all(row.get('diagnostic_only') and not row.get('unsafe') for row in markers) and classes<=RECOVERABLE:
        return dict(recoverable=True,failure_class=sorted(classes)[0],reason=text,markers=markers,classes=sorted(classes))
    if 'Cache metrics did not provide fresh request evidence' in text:
        return dict(recoverable=True,failure_class='harness_telemetry',reason=text)
    if isinstance(exc,urllib.error.HTTPError) and exc.code in (404,405):
        return dict(recoverable=True,failure_class='harness_http_schema',reason=text)
    return dict(recoverable=False,failure_class='unknown_worker_or_runtime_failure',reason=text)


def validate_response(response,pending,root):
    if response.get('failure_id')!=pending['failure_id'] or response.get('action')!='retry':
        raise ValueError('Correction response does not match pending failure')
    report_path=Path(response['cpu_test_report']).resolve()
    if not report_path.is_relative_to(root.resolve()): raise ValueError('Test evidence outside J46')
    report=json.loads(report_path.read_text())
    if report.get('passed') is not True or report.get('torch_imported') is not False:
        raise ValueError('Focused CPU-only tests must pass')
    permitted={HERE/'runtime-site/j46_diagnostics'/name for name in ('memory_admission.py','observer.py','core.py')}
    permitted.add(HERE/'request_case.py')
    changes=response.get('diagnostic_file_updates',{})
    if not changes: raise ValueError('A demonstrated correction is required; no blind retry')
    for name,digest in changes.items():
        path=Path(name).resolve()
        if path not in permitted: raise ValueError('Correction would change numerical/runtime/supervisor source')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest or report.get('source_sha256',{}).get(str(path))!=digest:
            raise ValueError('Corrected source/test hash mismatch')
    return report


def wait_for_correction(classification,cell,directory,out,plan,atomic,deadline):
    ledger_path=out/'correction-ledger.json'
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    category=classification['failure_class'];used=ledger.get(category,0)
    if used>=min(2,plan['max_corrective_retries_per_class']) or sum(ledger.values())>=4:
        raise RuntimeError('Corrective retry budget exhausted for '+category)
    failure_id=cell['name']+'-'+category+'-'+str(used+1)
    pending=dict(status='WAITING_FOR_DIAGNOSTIC_CORRECTION',failure_id=failure_id,cell=cell,
        failure_class=category,evidence=str(directory),classification=classification,
        retries_used=used,retries_max=2,deadline_monotonic=deadline,
        constraint='Numerical/driver/ownership/unknown failures are never retryable')
    folder=out/'forward';folder.mkdir(exist_ok=True)
    atomic(folder/'pending.json',pending)
    end=min(deadline-180,time.monotonic()+min(300,plan['correction_wait_seconds']))
    response_path=folder/(failure_id+'-response.json')
    while time.monotonic()<end:
        if response_path.exists():
            response=json.loads(response_path.read_text())
            if response.get('action')=='stop': raise RuntimeError('Diagnostic correction stopped by coordinator')
            validate_response(response,pending,HERE.parents[1])
            ledger[category]=used+1;atomic(ledger_path,ledger)
            pending.update(status='CORRECTION_ACCEPTED',response=str(response_path));atomic(folder/'pending.json',pending)
            return
        time.sleep(2)
    raise RuntimeError('Bounded correction wait expired; restore J40')
