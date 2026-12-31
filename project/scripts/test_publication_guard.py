"""Public path/content fixtures, no credentials or network calls."""
import hashlib
import unittest
from unittest.mock import patch
from publication_guard import check_path,model_release_files,MODEL_RELEASE


class PublicationTests(unittest.TestCase):
    def test_public_code_and_module_docs(self):
        check_path('project/scripts/loss_targets.py',b'# synthetic code');check_path('docs/模块/00_总览与研究合同/README.md','模块说明'.encode());check_path('标注工作区/已标注_200条_A_正文核查v2.xlsx',b'synthetic workbook fixture')
    def test_private_data_and_unapproved_binary_refused(self):
        for path in ['.thesis-validation/manifest.json','训练实验记录/record.json','data/raw/panel.csv','project/outputs/model.json','project/scripts/weights.npy','标注工作区/全量1500.xlsx','other.zip']:
            with self.assertRaises(ValueError,msg=path):check_path(path,b'fixture',{path})
    def test_consolidated_archive_is_private_even_if_tracked(self):
        check_path('研究资料/README.md','归档状态说明'.encode(),{'研究资料/README.md'})
        for path in ['研究资料/论文/reference.pdf','研究资料/source.json','研究资料/训练实验记录/record.md']:
            with self.assertRaises(ValueError,msg=path):check_path(path,b'fixture',{path})
        secret=b'-----BEGIN '+b'PRIVATE KEY-----\nsynthetic invalid body\n'
        with self.assertRaises(ValueError):check_path('研究资料/README.md',secret,{'研究资料/README.md'})
    def test_model_release_requires_exact_path_and_hash(self):
        path=MODEL_RELEASE+'/2021/price/seed_42.pt';content=b'synthetic weight fixture'
        with patch('publication_guard.model_release_files',return_value={path:hashlib.sha256(content).hexdigest()}):
            check_path(path,content)
            with self.assertRaises(ValueError):check_path(path,content+b'changed',{path})
            for other in [MODEL_RELEASE+'/2021/price/checkpoint.pt',MODEL_RELEASE+'/raw_predictions.csv.gz','models/other/weights.pt']:
                with self.assertRaises(ValueError,msg=other):check_path(other,content,{other})
    def test_model_release_manifest_is_hash_pinned(self):
        content=b'{"artifacts":[]}'
        with self.assertRaises(ValueError):check_path(MODEL_RELEASE+'/manifest.json',content)
        with patch('publication_guard.Path.read_bytes',return_value=content):
            with self.assertRaises(ValueError):model_release_files()
    def test_model_exception_does_not_bypass_secret_checks(self):
        path=MODEL_RELEASE+'/2021/price/seed_42.pt';content=b'-----BEGIN '+b'PRIVATE KEY-----\nsynthetic invalid body\n'
        with patch('publication_guard.model_release_files',return_value={path:hashlib.sha256(content).hexdigest()}):
            with self.assertRaises(ValueError):check_path(path,content,{path})
    def test_existing_empty_placeholder_is_not_private_data(self):
        check_path('project/outputs/.gitkeep',b'',{'project/outputs/.gitkeep'});check_path('project/outputs/.gitkeep',b'\n',{'project/outputs/.gitkeep'})
        with self.assertRaises(ValueError):check_path('project/outputs/.gitkeep',b'private payload',{'project/outputs/.gitkeep'})
    def test_local_authorization_never_published(self):
        with self.assertRaises(ValueError):check_path('project/config/model_execution_policy.json',b'{"training_allowed":true}')
        check_path('project/config/model_execution_policy.json',b'{"training_allowed":false,"model_inference_allowed":false}',historical=True)
    def test_example_has_no_execution_permission(self):
        check_path('project/config/model_execution_policy.example.json',b'{"training_allowed":false,"model_inference_allowed":false,"allowed_execution_profiles":[]}')
        with self.assertRaises(ValueError):check_path('project/config/model_execution_policy.example.json',b'{"training_allowed":true,"model_inference_allowed":false}')
    def test_secret_and_private_full_batch_details_refused(self):
        secret=b'-----BEGIN '+b'PRIVATE KEY-----\nsynthetic invalid body\n'
        with self.assertRaises(ValueError):check_path('README.md',secret,{'README.md'})
        with self.assertRaises(ValueError):check_path('docs/模块/private.md',b'B145 synthetic private row')


if __name__=='__main__':unittest.main()
