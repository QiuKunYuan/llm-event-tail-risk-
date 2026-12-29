"""Explicit non-fitting regression suite; never defaults to full discovery."""
import argparse
import ast
import json
from pathlib import Path
import sys
import unittest
from module_catalog import DEFAULT_SAFE_TESTS


FORBIDDEN_CALLS={'fit','fit_transform','partial_fit','step','train_group','train_qlora'}


def checked_tests(root):
    names=sorted(DEFAULT_SAFE_TESTS);missing=[]
    for name in names:
        path=root/(name+'.py')
        if not path.is_file():missing.append(name);continue
        tree=ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.Call):
                called=node.func.attr if isinstance(node.func,ast.Attribute) else node.func.id if isinstance(node.func,ast.Name) else ''
                if called in FORBIDDEN_CALLS:raise ValueError('Fitting/optimizer call in default suite: '+name+':'+called)
    if missing:raise ValueError('Safe test modules missing: '+','.join(missing))
    return names


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--list',action='store_true');p.add_argument('--output');args=p.parse_args();root=Path(__file__).resolve().parent;names=checked_tests(root)
    if args.list:print(json.dumps({'safe_modules':names,'full_discover_not_used':True},ensure_ascii=False));return
    suite=unittest.TestLoader().loadTestsFromNames(names);result=unittest.TextTestRunner(verbosity=1).run(suite);doc={'complete':result.wasSuccessful(),'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),'modules':names,'no_real_financial_training_requested':True,'unlisted_tests_not_run':True}
    if args.output:
        path=Path(args.output)
        if path.exists():raise FileExistsError('Never overwrite regression attempt')
        path.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(doc,ensure_ascii=False));raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__=='__main__':main()
