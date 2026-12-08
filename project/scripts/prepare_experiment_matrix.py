"""Declare/check a CPU preparation matrix, never launch financial optimization."""
import argparse
import hashlib
import json
from pathlib import Path

from validation_io import new_private_directory, sha256, write_json

MODES = ('price_only','full','concat','ordinary_gate','standard_moe','no_event','no_graph',
         'no_market','no_sector','no_quality','no_age','no_context_attention')
INPUT_TRANSFORMS_PENDING = ('degree_sector_preserving_graph_rewire', 'anonymous_text_cache',
                            'native_vs_predicted_fields_information_controls')
REQUIRED_GATE_KEYS = {'historical_universe_certified','target_valuation_reviewed','accepted_human_gold',
                      'accepted_graph_versions_and_entities','real_frozen_event_cache',
                      'complete_real_multimodal_batches','formal_optimizer_entry_reviewed'}


def matrix(protocol):
    if protocol.get('version') != 'actual-loss-four-bin-v1-2026-11-26':
        raise ValueError('Matrix must bind the existing numerical protocol')
    folds, seeds = protocol['folds'], protocol['seeds']
    if len(folds)!=4 or len(seeds)!=5 or len(set(seeds))!=5:
        raise ValueError('Expected four distinct folds and five protocol seeds')
    jobs=[]
    for fold in folds:
        for seed in seeds:
            for mode in MODES:
                key=json.dumps({'fold':fold['name'],'seed':seed,'mode':mode},sort_keys=True)
                jobs.append({'job_id':hashlib.sha256(key.encode()).hexdigest(), 'fold':fold['name'],
                             'seed':seed,'mode':mode,'status':'declared_not_executed',
                             'shared_target':'four_bin_Dret_cumulative_loss','formal_training_allowed':False})
    return jobs


def check_gates(gates):
    if type(gates) is not dict or set(gates)!=REQUIRED_GATE_KEYS or any(type(v) is not bool for v in gates.values()):
        raise ValueError('Stage gates require exact boolean fields, not self-confidence or partial metadata')
    return [name for name in sorted(gates) if not gates[name]]


def preflight(protocol_path, output_dir, manifests=None, gates=None, input_controls_receipt=None):
    controls = None
    controls_sha = None
    if input_controls_receipt is not None:
        from input_control_receipts import load_receipt
        controls_sha = sha256(input_controls_receipt)
        controls = load_receipt(input_controls_receipt)
    path=Path(protocol_path).resolve()
    protocol=json.loads(path.read_text())
    jobs=matrix(protocol)
    gates={name:False for name in REQUIRED_GATE_KEYS} if gates is None else gates
    blockers=check_gates(gates)
    validations=[]
    for manifest in manifests or []:
        from risk_batch_contract import RiskBatchContract
        contract=RiskBatchContract(manifest)
        for item in contract.items:
            contract.load(item,'cpu','price_only')
        contract.assert_unchanged()
        validations.append({'manifest_sha256':sha256(manifest),'schema_validation_passed':True,
                            'scope':contract.manifest['scope'],'limited_validation_only':contract.validation_only,
                            'formal_training_allowed':False})
        if contract.validation_only:
            blockers.append('limited_validation_manifest_not_full_training_batches')
        if contract.manifest['scope']!='synthetic_cpu_only':
            blockers.append('candidate_scope_is_not_financial_certification')
    # Even true externally supplied flags are not themselves a formal optimizer.
    blockers.append('this_program_is_preparation_only_not_a_training_approval_authority')
    if controls is not None:
        blockers.extend(controls['runtime_dependencies'])
        if sha256(input_controls_receipt) != controls_sha:
            raise ValueError('CPU input-control receipt changed during preflight')
    out=new_private_directory(output_dir)
    write_json(out/'declared_jobs.json', {'scope':'planned_protocol_matrix_not_execution',
                                        'protocol_sha256':sha256(path),'jobs':jobs})
    report={'scope':'CPU_protocol_and_inputs_preflight_not_financial_results',
            'protocol_sha256':sha256(path),'declared_neural_jobs':len(jobs),
            'implemented_encoder_modes':list(MODES),
            'pending_input_transform_controls':list(INPUT_TRANSFORMS_PENDING) if controls is None else [],
            'validated_input_transform_controls':[] if controls is None else controls['implemented_controls'],
            'input_controls_receipt_sha256':controls_sha,
            'input_transform_runtime_dependencies':[] if controls is None else controls['runtime_dependencies'],
            'input_controls_scope':'not_supplied' if controls is None else controls['scope'],
            'declared_tabular_families':['multiclass_logit','multiclass_lightgbm'],
            'tabular_selection_budget':8,'selection_and_calibration_roles_separate':True,
            'folds':len(protocol['folds']),'seeds':protocol['seeds'],'validated_inputs':validations,
            'external_stage_gates':gates,'blockers':sorted(set(blockers)),
            'formal_optimization_launched':False,'GPU_required_now':False,
            'not_legacy420_run_count':True,'execution_checkpoints':{j['job_id']:'not_launched' for j in jobs}}
    write_json(out/'matrix_preflight.json', report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--manifests',type=Path,nargs='*')
    p.add_argument('--gates',type=Path)
    p.add_argument('--input-controls-receipt',type=Path,
                   help='validated CPU control receipt, never a formal training approval')
    a=p.parse_args()
    gates=json.loads(a.gates.read_text()) if a.gates else None
    result=preflight(a.protocol,a.output_dir,a.manifests,gates,a.input_controls_receipt)
    print(json.dumps({k:v for k,v in result.items() if k!='execution_checkpoints'},indent=2))


if __name__=='__main__':main()
