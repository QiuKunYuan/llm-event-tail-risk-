"""Explicit code ownership and read-only module inventory, no model execution."""
from pathlib import Path
import ast

MODULES = {
    '00': '总览与研究合同', '01': '来源与资料核查', '02': '五日标签索引与缓存',
    '03': '标注与监督数据', '04': 'Qwen与事件缓存', '05': '候选关系与控制',
    '06': '风险模型与限时执行', '07': '独立评价与统计', '08': '文稿与交付',
    '09': '历史复现与安全发布',
}
GROUPS = {
 '00': '''module_catalog build_module_review_views build_agent_handoff_index cpu_preparation_progress preparation_progress''',
 '01': '''audit_data audit_delivery_inventory audit_source_mapping normalize_daily_market merge_candidate_sources validation_io prepare_resset resset_xlsx_audit''',
 '02': '''build_candidate_fold_cache build_candidate_price_batches build_candidate_quote_batches build_cleaned_data_catalog build_fold_index build_loss_index build_loss_panel candidate_fold_dataset loss_targets point_in_time risk_batch_contract run_candidate_pipeline verify_fold_index verify_loss_index verify_optimized_stage12_inputs''',
 '03': '''annotation_validation annotation_workbench annotation_workbook_io apply_annotation_pilot_rules audit_annotation_text_sources build_sft_dataset prepare_announcement_annotations prepare_confirmed_annotation_materials prepare_extraction_dataset rebuild_textchecked_annotation_pilot''',
 '04': '''build_event_version_panel evaluate_event_extractor event_producer_sources event_producer_tokens extraction_runtime_contract extraction_schema frozen_event_cache_io local_event_producer local_revised_event_producer preflight_extraction_tokens prepare_extraction_launch train_qlora''',
 '05': '''audit_shareholder_disclosures audit_shareholder_rank_duplicates build_holdings_candidate_graph input_control_receipts input_transform_controls prepare_expanded_stage12_graphs prepare_experiment_matrix prepare_stage12_graphs render_candidate_graph_diagnostics validate_input_controls verify_stage12_relations''',
 '06': '''diagnose_stage12_volatility distributional_stage12_model financial_relation_bounded_training financial_relation_stage12_data financial_relation_stage12_model optimized_stage12_data optimized_stage12_model prepare_optimized_stage12_inputs research_model run_candidate_cpu_baselines run_financial_relation_segment run_financial_relation_stage12 run_optimized_stage12_final run_optimized_stage12_search run_stage12_experiments stage12_model_data train_research_model execution_contract_v2 checkpoint_store_v2 bounded_training_v2 run_financial_relation_v2''',
 '07': '''evaluate_financial_relation_segments evaluate_financial_relation_stage12 evaluate_optimized_stage12 evaluate_predictions evaluate_stage12_results probability_calibration verify_optimized_selection evaluation_contract_v2 evaluate_stage12_results_v2 audit_financial_results_v2''',
 '08': '''build_stage12_presentation build_long_proposal export_bit_school_docs''',
 '09': '''audit_label_panel audit_processed_inputs build_labels build_tail_risk_labels compare_rebuilt_labels model_execution_policy run_loss_baselines training_journal training_journal_hook validate_tail_labels run_safe_regression publication_guard''',
}
OWNERS = {name: group for group, names in GROUPS.items() for name in names.split()}
TEST_OWNERS = {
 'actual_loss_data':'02', 'agent_handoff_index':'00', 'annotation_source_newlines':'03', 'annotation_text_sources':'03',
 'apply_annotation_pilot_rules':'03', 'bit_school_docs':'08', 'candidate_cpu_baselines':'06',
 'candidate_fold_cache':'02', 'candidate_pipeline':'02', 'candidate_price_batches':'02',
 'candidate_quote_batches':'02', 'cleaned_data_catalog':'02', 'confirmed_annotation_materials':'03',
 'data_validation':'01', 'delivery_inventory':'01', 'distributional_stage12':'06',
 'evaluation':'07', 'event_version_panel':'04', 'experiment_matrix':'05',
 'extraction_preparation':'04', 'extractor_evidence':'04', 'financial_relation_segments':'06',
 'financial_relation_stage12':'06', 'github_annotation_workspace':'03', 'graph_diagnostic_plot':'05',
 'handoff_contract':'00', 'holdings_candidate_graph':'05', 'input_control_validation':'05',
 'input_transform_controls':'05', 'long_proposal':'08', 'loss_baselines':'09',
 'merge_candidate_sources':'01', 'optimized_stage12':'06', 'optimized_stage12_final':'06',
 'probability_risk':'07', 'protocol':'00', 'source_mapping':'01', 'source_recovery':'01',
 'stage12_evaluation':'07', 'stage12_experiments':'06', 'stage12_presentation':'08',
 'textchecked_annotation_revision':'03', 'training_journal_hook':'09', 'contracts_v2':'06',
 'evaluation_contract_v2':'07', 'publication_guard':'09',
}
HISTORICAL = {'audit_label_panel','audit_processed_inputs','build_labels','build_tail_risk_labels',
              'compare_rebuilt_labels','run_loss_baselines','validate_tail_labels'}
FROZEN = {'run_financial_relation_segment','run_financial_relation_stage12','financial_relation_bounded_training',
          'evaluate_financial_relation_segments','evaluate_financial_relation_stage12','run_stage12_experiments',
          'run_optimized_stage12_search','run_optimized_stage12_final'}
DEFAULT_SAFE_TESTS = {'test_training_journal','test_training_journal_hook','test_model_execution_policy',
                      'test_stage12_evaluation','test_financial_relation_segments','test_financial_relation_stage12',
                      'test_optimized_stage12','test_distributional_stage12','test_agent_handoff_index',
                      'test_stage12_experiments','test_contracts_v2','test_evaluation_contract_v2',
                      'test_publication_guard','test_module_catalog'}


def owner(path):
    name=Path(path).stem
    if name.startswith('test_'):
        base=name[5:]
        if base in TEST_OWNERS:return TEST_OWNERS[base]
        if base in OWNERS:return OWNERS[base]
    if name in OWNERS:return OWNERS[name]
    raise ValueError('Code has no explicitly registered module: '+str(path))


def catalog(repository):
    root=Path(repository);rows=[]
    for folder in ('project/scripts','scripts'):
        for path in sorted((root/folder).glob('*.py')):
            tree=ast.parse(path.read_text(encoding='utf-8'));name=path.stem
            status=('历史兼容，非当前风险结果' if name in HISTORICAL else
                    '已完成实验绑定v1，不硬接v2身份' if name in FROZEN else
                    '版本化v2加固，验证范围见模块说明' if name.endswith('_v2') else '实现/测试，按模块说明区分验证层级')
            rows.append({'path':str(path.relative_to(root)),'module':owner(path),'status':status,
                         'kind':'test' if name.startswith('test_') else 'implementation',
                         'default_safe_test':name in DEFAULT_SAFE_TESTS,
                         'functions':[n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))],
                         'summary':(ast.get_docstring(tree) or '').split('\n')[0]})
    return rows
