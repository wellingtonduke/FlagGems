"""Full-budget FlagGems repository candidate. No native benchmark and no silent fallback.

The first call is an explicitly excluded cold/coverage run; subsequent calls
retain the same registered functions with counters disabled for timing.
"""
import argparse
import copy
from contextlib import nullcontext
import functools
import gzip
import hashlib
import importlib
import inspect
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from collections import Counter

p = argparse.ArgumentParser()
p.add_argument('--root', required=True)
p.add_argument('--output', required=True)
p.add_argument('--task', choices=['7bca', '6zsv', '7bb8'], required=True)
p.add_argument('--label', default='flaggems_repository_v1')
p.add_argument('--vendor-group', choices=['all', 'bmm', 'other', 'none'], required=True)
p.add_argument('--reuse-diffusion', action='store_true')
p.add_argument('--pack-projections', action='store_true')
p.add_argument('--graph-diffusion', action='store_true')
p.add_argument('--cache-mul-metadata', action='store_true')
p.add_argument('--scatter-floor', action='store_true')
p.add_argument('--stage-profile', action='store_true')
p.add_argument('--stage-only', action='store_true', help='Run coverage and a separate stage diagnostic')
p.add_argument('--token-profile', action='store_true')
p.add_argument('--linear-rhs-layout', action='store_true')
p.add_argument('--linear-reuse-packed', action='store_true', help='Reuse RHS packing within one prediction')
p.add_argument('--token-linear-layout', action='store_true')
p.add_argument('--token-linear-grouped', action='store_true')
p.add_argument('--lai-triangle', action='store_true')
p.add_argument('--lai-triangle-warps', type=int, choices=(1, 4), default=1)
p.add_argument('--screen', action='store_true', help='Full-budget seed 101 screening')
p.add_argument('--repository-root', type=Path, required=True)
p.add_argument('--exclude', action='append', default=[])
p.add_argument('--compat-one-hot', action='store_true')
p.add_argument('--compat-empty-any', action='store_true')
p.add_argument('--compat-uniform-unique', action='store_true')
args = p.parse_args()
if args.stage_only and not (args.screen and args.stage_profile):
    p.error('--stage-only requires --screen and --stage-profile')
if args.token_profile and not args.stage_profile:
    p.error('--token-profile requires --stage-profile')
if args.linear_reuse_packed and not args.linear_rhs_layout:
    p.error('--linear-reuse-packed requires --linear-rhs-layout')
if args.token_linear_layout and not args.linear_reuse_packed:
    p.error('--token-linear-layout requires --linear-reuse-packed')
if args.token_linear_grouped and not args.token_linear_layout:
    p.error('--token-linear-grouped requires --token-linear-layout')
root = Path(args.root)
out = Path(args.output) / args.label / args.task
out.mkdir(parents=True, exist_ok=False)
(out / 'runner_source.py').write_bytes(Path(__file__).read_bytes())
os.environ['LAYERNORM_TYPE'] = 'torch'

import numpy as np
import torch
import torch_musa
from amp_compat import install
install()
from ml_collections import ConfigDict
from runner.inference import InferenceRunner, seed_everything
from shared_random import SharedRandom
from bounded_triangle import install as install_bounded
import flag_gems
from repository_adapter import RepositoryAdapter
from reference_geometry import align
import triton

def plain(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x

def write(name, value, parent=out):
    path = parent / name
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(plain(value), indent=2))
    temporary.replace(path)

assert torch.musa.device_count() == 1
free, total = torch.musa.mem_get_info()
assert total - free < 1024**3, 'GPU occupied'
assert flag_gems.vendor_name == 'mthreads'
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.mudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True)

gems_root = Path(flag_gems.__file__).resolve().parents[2]
def git(*xs):
    return subprocess.check_output(['git', '-C', str(gems_root), *xs], text=True).strip()
source_hashes = {str(f.relative_to(gems_root)): hashlib.sha256(f.read_bytes()).hexdigest()
                 for f in sorted((gems_root / 'src').rglob('*.py'))}
write('environment.json', {
    'hostname': os.uname().nodename, 'python': sys.version,
    'torch': torch.__version__, 'torch_musa': torch_musa.__version__,
    'triton': triton.__version__, 'flag_gems_version': flag_gems.__version__,
    'flag_gems_file': flag_gems.__file__, 'flag_gems_commit': git('rev-parse', 'HEAD'),
    'flag_gems_branch': git('branch', '--show-current'),
    'flag_gems_remote': git('remote', '-v'), 'flag_gems_dirty': git('status', '--porcelain'),
    'source_sha256': source_hashes, 'vendor': flag_gems.vendor_name,
    'device': str(torch.musa.get_device_properties(0)),
    'visible_devices': os.environ.get('MUSA_VISIBLE_DEVICES'),
    'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'weight_sha256': hashlib.sha256((root / 'model_data/checkpoint/protenix_base_default_v1.0.0.pt').read_bytes()).hexdigest(),
    'cpu_random_policy': 'all shared_random.py CPU draws; no native benchmark',
    'precision': 'FP32, TF32 disabled; kernel implementation audited separately',
})

config = ConfigDict(json.loads((root / 'configs' / (args.task + '.json')).read_text()))
config.dump_dir = str(out / 'unused_dumper')
config.load_checkpoint_dir = str(root / 'model_data' / 'checkpoint')
config.dtype = 'fp32'
config.enable_tf32 = False
config.deterministic = True
config.enable_efficient_fusion = False
config.triangle_attention = 'torch'
config.triangle_multiplicative = 'torch'
if args.task == '7bb8':
    config.infer_setting.dynamic_chunk_size = False
    config.infer_setting.chunk_size = 64
assert config.model.N_cycle == 10
assert config.sample_diffusion.N_step == 200 and config.sample_diffusion.N_sample == 5
write('config.json', config.to_dict())
runner = InferenceRunner(config)
adapter = RepositoryAdapter(args.repository_root, excluded=args.exclude, vendor_group=args.vendor_group, artifact_root=out)
adapter.install_model_fusions(runner.model)
install_bounded()
noise = SharedRandom()
noise.install()
precision = {}
handles = []
for stage, prefix in [('trunk', 'pairformer_stack.'), ('diffusion', 'diffusion_module.'),
                      ('confidence', 'confidence_head.')]:
    for name, module in runner.model.named_modules():
        if name.startswith(prefix) and isinstance(module, torch.nn.Linear):
            def hook(mod, inputs, result, stage=stage, name=name):
                if stage not in precision:
                    precision[stage] = {'module': name, 'input_dtype': str(inputs[0].dtype),
                                        'output_dtype': str(result.dtype),
                                        'autocast': torch.is_autocast_enabled('musa')}
            handles.append(module.register_forward_hook(hook))
            break

from flag_gems.runtime.op_registrar import GeneralOpRegistrar
registration_errors = []
class RegistrationLog(logging.Handler):
    def emit(self, record):
        if 'register' in record.getMessage().lower():
            registration_errors.append(record.getMessage())
logging.getLogger().addHandler(RegistrationLog())
counts, completed, kernels, dispatch = Counter(), Counter(), Counter(), Counter()
shapes = {}
dispatch_shapes = {}
audit_active = False
active_ops = []
compatibility_sources = {}
confirmed_registered = []
registered_sources = {}
linear_rhs = None
if args.linear_rhs_layout:
    assert not adapter.linear_mm_enabled and not args.pack_projections and not args.graph_diffusion
    from linear_rhs_layout import LinearRhsLayout
    linear_rhs = LinearRhsLayout(
        reuse_packed=args.linear_reuse_packed, token_layout=args.token_linear_layout,
        token_grouped=args.token_linear_grouped,
    )
    if args.token_linear_layout:
        linear_rhs.scope_token_transformer(runner.model.diffusion_module.diffusion_transformer)
    adapter.info['linear_rhs_layout'] = linear_rhs.info

class AuditedRegistrar(GeneralOpRegistrar):
    def register_impl(self, key, fn, extra_dispatch_keys=()):
        fn = adapter.override(key, fn)
        if linear_rhs and key == 'linear':
            fn = linear_rhs.select(fn, trace_external)
        if args.compat_one_hot and key == 'one_hot':
            source = inspect.getsource(fn)
            if 'if not tensor.is_cuda:' in source:
                patched = source.replace('if not tensor.is_cuda:', "if tensor.device.type != 'musa':")
                namespace = dict(fn.__globals__)
                exec(compile(patched, '<flaggems_musa_one_hot_device_guard>', 'exec'), namespace)
                fn = namespace[fn.__name__]
                compatibility_sources[key] = {'original': source, 'patched': patched, 'reason': 'MUSA device guard only'}
            else:
                compatibility_sources[key] = {'reason': 'repository MUSA implementation; no CUDA-only guard to rewrite'}
        if args.compat_empty_any and key == 'any':
            original_any = fn
            @functools.wraps(original_any)
            def empty_any(inp, _original=original_any):
                if inp.numel() == 0:
                    return torch.full((), False, device=inp.device, dtype=torch.uint8 if inp.dtype == torch.uint8 else torch.bool)
                return _original(inp)
            fn = empty_any
            compatibility_sources[key] = {'reason': 'empty identity via registered FlagGems full; nonempty repository implementation'}
        if args.compat_uniform_unique and key == '_unique2':
            import compat_unique
            fn = compat_unique.repair(fn)
            compatibility_sources[key] = {'adapter_source': Path(compat_unique.__file__).read_text(),
                'reason': 'only confirmed uniform contiguous int64 metadata, 1025..8192 elements; '
                          'reuse registered FlagGems min/max/zero/full, no native unique retry'}
        @functools.wraps(fn)
        def call(*xs, **kw):
            if not audit_active:
                return fn(*xs, **kw)
            counts[key] += 1
            if key not in shapes:
                shapes[key] = [{'shape': list(x.shape), 'stride': list(x.stride()),
                                'dtype': str(x.dtype), 'device': str(x.device)}
                               for x in xs if isinstance(x, torch.Tensor)]
            active_ops.append(key)
            try:
                result = fn(*xs, **kw)
                completed[key] += 1
                return result
            finally:
                active_ops.pop()
        super().register_impl(key, call, extra_dispatch_keys)
        confirmed_registered.append(key)
        registered_sources[key] = {'module': getattr(fn, '__module__', None),
            'code_file': getattr(getattr(fn, '__code__', None), 'co_filename', None)}

def trace_external(key, fn, xs, kwargs):
    if not audit_active:
        return fn(*xs, **kwargs)
    counts[key] += 1
    if key not in shapes:
        shapes[key] = [{'shape':list(x.shape),'stride':list(x.stride()),'dtype':str(x.dtype),'device':str(x.device)} for x in xs if isinstance(x,torch.Tensor)]
    active_ops.append(key)
    try:
        result = fn(*xs, **kwargs); completed[key] += 1; return result
    finally:
        active_ops.pop()
adapter.trace = trace_external
reuse = None
if args.reuse_diffusion:
    from diffusion_reuse import DiffusionReuse
    reuse = DiffusionReuse(runner.model, trace_external)
    adapter.custom_keys.append(reuse.op)
    adapter.info['diffusion_reuse'] = reuse.patches
packed = None
if args.pack_projections:
    from packed_projections import PackedProjections
    packed = PackedProjections(runner.model, trace_external)
    adapter.custom_keys.append(packed.op)
    adapter.info['packed_projections'] = {
        'qkv_modules': len(packed.qkv), 'kv_modules': len(packed.kv),
        'transition_modules': len(packed.transition),
    }
graph = None
if args.graph_diffusion:
    from diffusion_graph import DiffusionGraph
    graph = DiffusionGraph(runner.model, lambda: audit_active)
    adapter.info['diffusion_graph'] = 'fixed-shape f_forward capture; full predict includes capture overhead'
mul_metadata = None
if args.cache_mul_metadata:
    from mul_metadata import MulMetadata
    mul_metadata = MulMetadata()
    adapter.info['mul_metadata_cache'] = mul_metadata.patch
scatter_floor = None
if args.scatter_floor:
    from scatter_floor import ScatterFloor
    scatter_floor = ScatterFloor(trace_external)
    adapter.custom_keys.append(scatter_floor.op)
    adapter.info['scatter_floor'] = scatter_floor.patch
lai_triangle = None
if args.lai_triangle:
    assert not args.graph_diffusion
    from lai_triangle_musa import LaiTriangleMusa
    lai_triangle = LaiTriangleMusa(trace_external, out, args.lai_triangle_warps)
    adapter.custom_keys.append(lai_triangle.op)
    adapter.info['lai_triangle'] = lai_triangle.info
probe = None
if args.stage_profile:
    assert args.screen
    from stage_probe import StageProbe
    probe = StageProbe(runner.model)
    if args.token_profile:
        probe.instrument_token(runner.model.diffusion_module.diffusion_transformer)


libentry_module = importlib.import_module('flag_gems.utils.libentry')
libentry_class = libentry_module.LibEntry
original_run = libentry_class.run
def traced_run(self, *xs, **kw):
    result = original_run(self, *xs, **kw)
    if audit_active:
        name = getattr(self.fn, '__name__', type(self.fn).__name__)
        kernels[('>'.join(active_ops) if active_ops else 'direct') + ':' + name] += 1
    return result
libentry_class.run = traced_run

from torch.utils._python_dispatch import TorchDispatchMode
class DispatchAudit(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, xs=(), kwargs=None):
        schema = func._schema
        key = (schema.name.split('::')[-1] if schema.name.startswith('aten::') else schema.name) + ('.' + schema.overload_name if schema.overload_name else '')
        dispatch[key] += 1
        if key not in dispatch_shapes:
            dispatch_shapes[key] = [{'shape': list(x.shape), 'stride': list(x.stride()),
                'dtype': str(x.dtype), 'device': str(x.device)} for x in xs if isinstance(x, torch.Tensor)]
        return func(*xs, **(kwargs or {}))

ctx = flag_gems.use_gems()
ctx.registrar = AuditedRegistrar
registered = []
def audit_receipt():
    return {'registered_keys': registered, 'registration_errors': registration_errors,
            'function_calls': dict(counts), 'completed_function_calls': dict(completed),
            'libentry_completed_launch_calls': dict(kernels), 'first_input_shapes': shapes,
            'dispatch_calls': dict(dispatch),
            'first_dispatch_input_shapes': dispatch_shapes,
            'dispatch_without_registration': {k: v for k, v in dispatch.items() if k not in registered},
            'precision_observed': precision,
            'repository_integration': adapter.info,
            'scope': 'first full-budget cold prediction; counters disabled for hot timings; '
                     'LibEntry.run completion plus device synchronization is equivalent launch tracing; '
                     'unregistered dispatch includes metadata/view ops and is not all fallback'}

try:
    with ctx:
        registered = list(confirmed_registered) + adapter.custom_keys
        write('registration.json', {'registered_keys': registered, 'errors': registration_errors,
                                    'registrar_attempted_keys': list(flag_gems.all_registered_keys()),
                                    'mode': 'use_gems() with repository adapter; explicit choices/exclusions recorded separately',
                                    'registered_function_sources': registered_sources,
                                    'compatibility_patches': compatibility_sources})
        adapter.write(out / 'repository_integration.json')
        if linear_rhs:
            write('linear_rhs_fp64_diagnostic.json', linear_rhs.check())
        if lai_triangle:
            write('lai_triangle_fp64_diagnostic.json', lai_triangle.check())
        assert len(registered) > 0
        seeds = [101] if args.screen else [101, 203, 307]
        for seed in seeds:
            dest = out / ('seed_' + str(seed))
            dest.mkdir(exist_ok=False)
            source = root / 'frozen_features' / ('seed_' + str(seed)) / (args.task + '.pt.gz')
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            manifest = json.loads((root / 'pilot_input_manifest.json').read_text())['files']
            expected = next(x for x in manifest if x['task'] == args.task and x['seed'] == seed)
            assert digest == expected['sha256']
            with gzip.open(source, 'rb') as stream:
                data = torch.load(stream, map_location='cpu', weights_only=False)
            write('input_identity.json', {'frozen_sha256': digest, 'N_token': int(data['N_token']),
                                         'N_atom': int(data['N_atom']), 'N_msa': int(data['N_msa'])}, dest)
            seed_everything(seed, deterministic=True)
            state = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.musa.get_rng_state_all())
            rows = []
            iterations = [0, 3] if args.stage_only else (
                ([0, 1, 2, 3] if probe else [0, 1, 2]) if seed == 101 else [1, 2]
            )
            for iteration in iterations:
                batch = copy.deepcopy(data)
                random.setstate(state[0]); np.random.set_state(state[1])
                torch.set_rng_state(state[2]); torch.musa.set_rng_state_all(state[3])
                noise.reset_audit()
                mul_before = mul_metadata.stats() if mul_metadata else None
                audit_active = iteration == 0
                if probe:
                    probe.active = iteration == 3
                if lai_triangle:
                    tri_before = lai_triangle.module._PHYSICAL_FORWARD_CALLS
                torch.musa.synchronize(); torch.musa.reset_peak_memory_stats()
                started_wall = time.time()
                started = time.perf_counter()
                with (reuse.prediction() if reuse else nullcontext()), (graph.prediction() if graph else nullcontext()), (
                    linear_rhs.prediction() if args.linear_reuse_packed else nullcontext()
                ) as rhs_stats:
                    if audit_active:
                        with DispatchAudit():
                            pred = runner.predict(batch)
                    else:
                        pred = runner.predict(batch)
                torch.musa.synchronize()
                elapsed = time.perf_counter() - started
                ended_wall = time.time()
                if rhs_stats is not None:
                    write('linear_rhs_reuse_' + str(iteration) + '.json', rhs_stats, dest)
                    assert rhs_stats['hits'] > 0 and rhs_stats['packs'] > 0
                if lai_triangle:
                    tri_calls = lai_triangle.module._PHYSICAL_FORWARD_CALLS - tri_before
                    write('lai_triangle_' + str(iteration) + '.json',
                          {'physical_forward_calls': tri_calls, 'precision': 'ieee'}, dest)
                    assert tri_calls > 0, 'Lai TriangleAttention kernel did not run'
                if mul_metadata:
                    mul_after = mul_metadata.stats()
                    delta = {name: mul_after[name] - mul_before[name] for name in ('hits', 'misses')}
                    write('mul_metadata_' + str(iteration) + '.json', delta, dest)
                    assert delta['hits'] > 0, 'FlagGems Mul metadata reuse was not hit'
                if probe and probe.active:
                    write('stage_profile.json', {
                        'scope': 'nested same-stream stage spans, excluded from hot timing',
                        'stages': probe.read_synchronized(),
                        'token_sample_shapes': probe.token_shape_receipt(),
                    }, dest)
                if reuse:
                    write('reuse_' + str(iteration) + '.json', dict(reuse.counts), dest)
                    assert reuse.counts['atom_conditioning_hit'] > 0
                    assert reuse.counts['pair_bias_hit'] > 0
                    if audit_active:
                        assert completed[reuse.op] > 0
                if graph:
                    write('graph_' + str(iteration) + '.json', graph.receipt, dest)
                    assert graph.receipt['replays'] == 200
                    assert graph.receipt['captures'] == 1
                    if audit_active:
                        assert len(graph.receipt['device_replay_probes']) == 2

                coords = pred['coordinate'].detach().float().cpu().numpy()
                assert coords.shape == (5, int(data['N_atom']), 3) and np.isfinite(coords).all()
                np.savez_compressed(dest / ('coordinates_' + str(iteration) + '.npz'), coordinate=coords)
                write('random_' + str(iteration) + '.json', noise.audit(), dest)
                write('confidence_' + str(iteration) + '.json', {
                    'raw_generation_order': pred['summary_confidence'],
                    'rank_by_raw_index': [int(x) for x in runner.dumper._get_ranker_indices(pred)]}, dest)
                assert np.isfinite([float(row[key]) for row in pred['summary_confidence']
                    for key in ['plddt', 'gpde', 'ptm', 'iptm', 'ranking_score']]).all()
                rows.append({'iteration': iteration, 'phase': {0: 'cold_coverage_excluded', 3: 'stage_diagnostic_excluded'}.get(iteration, 'paired_numerical_repeat'),
                             'started_unix_seconds': started_wall, 'ended_unix_seconds': ended_wall,
                             'predict_seconds': elapsed, 'peak_allocated_bytes': torch.musa.max_memory_allocated(),
                             'peak_reserved_bytes': torch.musa.max_memory_reserved(),
                             'coordinate_sha256': hashlib.sha256(coords.tobytes()).hexdigest()})
                write('measurements.json', {'task': args.task, 'seed': seed, 'label': args.label, 'rows': rows,
                    'scope': 'synchronized predict including H2D and CPU RNG; excludes model loading, deepcopy, export; '
                             'cold coverage excluded, later unseen autotune must be checked before performance acceptance'}, dest)
                reference_dir = args.repository_root / 'retained_h100_reference' / args.task / ('seed_' + str(seed))
                assert json.loads((reference_dir / 'input_identity.json').read_text()) == json.loads((dest / 'input_identity.json').read_text())
                assert noise.audit() == json.loads((reference_dir / 'random.json').read_text())
                reference_coords = np.load(reference_dir / 'coordinates_2.npz')['coordinate']
                check = [dict(raw_index=index, **align(coords[index], reference_coords[index])) for index in range(5)]
                write('coordinate_gate_' + str(iteration) + '.json', {'reference': 'retained H10041 strict FP32', 'rows': check,
                    'scope': 'whole-complex corresponding raw candidates; original boundary script and confidence tolerances still pending'}, dest)
                print('BENCH', args.task, seed, iteration, elapsed, 'RMSD', [x['kabsch_rmsd_angstrom'] for x in check], flush=True)
                if any(x['kabsch_rmsd_angstrom'] >= 0.1 for x in check):
                    write('execution_audit.json', audit_receipt())
                    raise RuntimeError('Coordinate precision gate failed; retain outputs and stop expanding this candidate task')
                if iteration == 0:
                    write('execution_audit.json', audit_receipt())
                    if packed:
                        assert completed[packed.op] > 0, 'Packed Linear was not hit'
                    if scatter_floor:
                        assert completed[scatter_floor.op] > 0 and completed['clamp_min_'] > 0
                    if linear_rhs:
                        assert completed[linear_rhs.implementation] > 0, 'Packed RHS Linear did not run'
                        assert any(linear_rhs.implementation in key and key.endswith(':linear_kernel')
                                   for key in kernels), 'Packed RHS did not hit the FlagGems Linear kernel'
                    if args.token_linear_layout:
                        implementation = 'token_linear_grouped' if args.token_linear_grouped else 'token_linear_rhs_layout'
                        kernel = 'token_linear_kernel' if args.token_linear_grouped else 'linear_kernel'
                        assert completed[implementation] > 0
                        assert any(implementation in key and key.endswith(f':{kernel}') for key in kernels)
                    assert sum(completed.values()) > 0 and sum(kernels.values()) > 0
                    hits = adapter.info['registration_choices'].keys() & completed.keys()
                    if args.vendor_group in ('all', 'bmm'):
                        assert 'bmm' in hits, 'Selected BMM implementation was not hit'
                    if args.vendor_group in ('all', 'other'):
                        assert hits - {'bmm'}, 'Other vendor implementations were not hit'
                    if adapter.silu_enabled:
                        assert completed['flaggems_protenix::silu_and_mul'] > 0, 'Fusion was not hit'
                    assert all(x['output_dtype'] == 'torch.float32' for x in precision.values())
                    for handle in handles:
                        handle.remove()
                del pred, batch
            write('complete.json', {'status': 'PREDICTION_COMPLETE', 'quality': 'PENDING_REFERENCE_COMPARISON'}, dest)
        write('complete.json', {'status': 'REPOSITORY_CANDIDATE_PREDICTIONS_COMPLETE', 'quality': 'PENDING_REFERENCE_COMPARISON',
                                'seeds': seeds,
                                'full_budget_calls': 2 if args.stage_only else (
                                    (4 if probe else 3) if args.screen else 7
                                )})
except BaseException:
    write('execution_audit.json', audit_receipt())
    write('failure.json', {'status': 'FAILED_NO_NATIVE_RETRY', 'traceback': traceback.format_exc()})
    raise
