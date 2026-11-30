"""Prepare an allowlisted experiment archive; leave the complete local delivery intact."""
import hashlib
import json
import shutil
from pathlib import Path

home = Path(__file__).resolve().parent.parent
source = home / '新阶段_20261018/MUSA整模型优化'
repo = home / 'GitHub提交/FlagGems'
dest = repo / 'experimental_tests/protenix_musa_20261019'
dest.mkdir(parents=True, exist_ok=True)


def write(name, obj):
    p = dest / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


copied = []
names = ['benchmark.py', 'bias_softmax.py', 'bias_softmax_storage.py', 'amp_compat.py',
         'attention_compat.py', 'ablation_benchmark.py', 'crossover_benchmark.py',
         'crossover_hybrid.py', 'storage_crossover.py', 'profiling.py', 'triangle_safe.py',
         'quality_selfcheck.py', 'plot_research.py', 'packed_adaln.py', 'packed_transition.py',
         '正式实验报告.md', '汇报摘要.md', '研究分析.json', 'ablation.json',
         'ablation_complete.json', 'precision_audit_unit.json', 'candidate_screening.json',
         'softmax_screening.json', 'softmax_screening_tf32.json', 'final_protocol.json',
         '单块内核分析.json', 'triangle_safe_unit.json', 'final_protocol_v1.json',
         'probe_pv_0.json', 'probe_pv_1.json', 'probe_pv_2.json', 'probe_pv_3.json',
         '逐输入正式对照.csv', 'H100全量参照.csv', 'h100_baseline.csv',
         '多种子性能与质量.csv', '交替顺序复测.csv', 'TF32独立配置对照.csv', '模块收益分解.csv',
         '四路径完整模型消融.csv', '原地融合完整模型消融.csv', '原地路径交替复测.csv',
         '原地路径多种子对照.csv', '7bb8质量复核.csv']
for name in names:
    p = source / name
    if not p.is_file():
        raise FileNotFoundError(p)
    shutil.copyfile(p, dest / name)
    copied.append(dict(path=name, original_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
for p in sorted((source / '图表').glob('*.png')):
    q = dest / '图表' / p.name
    q.parent.mkdir(exist_ok=True)
    shutil.copyfile(p, q)
    copied.append(dict(path=str(q.relative_to(dest)), original_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))

groups = []
for p in sorted((source / 'results').glob('*/*/*/measurements.json')):
    mode, gpu, pdb = p.parts[-4:-1]
    measurement = json.loads(p.read_text())
    config = json.loads((p.parent / 'config.json').read_text())
    feature_file = p.parent / 'features.json'
    features = json.loads(feature_file.read_text()) if feature_file.exists() else None
    counted = (mode.startswith(('aligned_', 'precision_', 'final_', 'hybrid_control_',
                               'quality_review_', 'recovery_'))
               or mode in ('crossover', 'hybrid_crossover', 'storage_crossover'))
    groups.append(dict(mode=mode, gpu=gpu, pdb=pdb, seed=config['seeds'][0],
                       counted_in_647=counted, primary=mode in ('final_native', 'final_hybrid'),
                       features=features, measurement=measurement))
write('measurements.json', dict(scope='Scalar timing/memory and feature hashes only. Warmups, legacy and exploratory groups retain their labels; primary statistics use final_native/final_hybrid only.', groups=groups))
q = json.loads((source / 'quality/summary.json').read_text())
assert len(q['records']) == 843
write('quality.json', dict(scope='All 843 evaluation summaries, including labelled historical evaluations. Tool PASS means successful evaluation, not biological quality acceptance. No coordinates or structures.', records=q['records']))
env = json.loads((source / 'environment_final.json').read_text())
hashes = {str(Path(k).name): v for k, v in env['hashes'].items()
          if str(k).endswith(('protenix/model/protenix.py', 'runner/inference.py', '.pt'))}
write('environment.json', dict(python=env['python'], platform=env['platform'], versions=env['versions'],
      hardware='MTT S5000', model=env['model'], dtype=env['dtype'],
      mudnn_allow_tf32=env['mudnn_allow_tf32'], reference_hashes=hashes,
      source_note='Protenix model/inference source and checkpoint hashes; paths and login metadata omitted.',
      runtime_visibility_to_host_gpu=env['runtime_visibility_to_host_gpu']))
for p in list((dest/'图表').glob('*.png')):
    p.rename(dest/p.name)
(dest/'图表').rmdir()
for name in ['正式实验报告.md', '汇报摘要.md']:
    p=dest/name
    p.write_text(p.read_text().replace('](图表/', '](').replace('  \n', '<br>\n'))
for item in copied:
    if item['path'].startswith('图表/'):
        item['path']=Path(item['path']).name
        item['packaging_change']='Image moved to flat upload directory; bytes unchanged.'
    elif item['path']=='正式实验报告.md':
        item['packaging_change']='Relative figure links and Markdown hard breaks updated for flat archive; measured numbers and narrative unchanged.'
    item['published_sha256']=hashlib.sha256((dest/item['path']).read_bytes()).hexdigest()
write('source_provenance.json', dict(scope='Original experiment snapshots with SHA256 provenance. Only report image links and image locations are adjusted for the public flat directory. Public launch/audit/reproduction utilities are new packaging, not GPU re-benchmarked.', files=copied))

print('Experiment archive prepared:', dest)
print('Raw measurement groups:', len(groups))
