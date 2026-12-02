#!/usr/bin/env python3
"""Freeze a point and render (or submit) its Slurm job.

The recipe documents what runs: the launcher copies the recipe folder into the run, sets RECIPE_DIR to that copy (so a
queued job is unaffected by later recipe edits) and overrides nothing else. sflow reads every value from the copied
slurm_env.yaml, vllm_disagg_perf_acc.yaml and the point's disagg_config.yaml. An aggregated point has agg_config.yaml
and its own workflow template, vllm_agg_perf_acc.yaml, in the point folder instead.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess

import yaml


# The job builds a fresh sflow venv at this revision on the compute node (as the agg recipe pins it).
SFLOW_REVISION = 'b8afb5b86b3f46d9fa771531990fc7afaefc69b9'
VARIABLE_REFERENCE = re.compile(r'\$\{\{\s*variables\.([A-Z0-9_]+)\s*\}\}')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def variable_values(config):
    variables = config.get('variables', {})
    if isinstance(variables, list):
        variables = {item['name']: item for item in variables}
    return {name: item.get('value') for name, item in variables.items()}


def resolve_value(name, values):
    value = values[name]
    for _ in range(len(values) + 1):
        if not isinstance(value, str) or '${{' not in value:
            return value
        expanded = VARIABLE_REFERENCE.sub(lambda match: str(values[match[1]]), value)
        if expanded == value:
            break
        value = expanded
    raise ValueError(f'{name} must resolve to a literal value, got {value!r}')


def run_logged(command, path):
    with path.open('w') as log:
        log.write(shlex.join(map(str, command)) + '\n')
        log.flush()
        result = subprocess.run(list(map(str, command)), stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'Command failed ({result.returncode}); see {path}')


def allocation_options(values, nodes):
    """Resolve site-specific GPU and NVLink placement without host assumptions."""
    values = {**values, 'SLURM_NODES': nodes}
    extras = values.get('SLURM_EXTRA_ARGS', [])
    if not isinstance(extras, list) or not all(isinstance(arg, str) for arg in extras):
        raise ValueError('SLURM_EXTRA_ARGS must be a YAML list of argument strings')
    extras = [str(resolve_value('ARG', {**values, 'ARG': arg})) for arg in extras]
    constraint = str(resolve_value('SLURM_CONSTRAINT', values)) if values.get('SLURM_CONSTRAINT') else ''
    if constraint:
        extras.append('--constraint=' + constraint)
    if not any(arg.startswith(('--segment=', '--constraint=')) for arg in extras):
        raise ValueError('Set SLURM_CONSTRAINT or --segment in SLURM_EXTRA_ARGS (slurm_env.yaml)')
    limit = values.get('SLURM_MAX_SINGLE_DOMAIN_NODES')
    if limit is not None and nodes > int(limit):
        raise ValueError(f'{nodes} nodes exceed the configured single-NVLink-domain limit {limit}')
    return list(dict.fromkeys(extras))


def render_runtime(reference, run_dir, recipe_dir, workflow, point_config, values, skip_swebench):
    """Retain the reviewed bootstrap/finalizer, with read-only service checks."""
    body = reference.read_text()
    start = body.index('# GB300 checks the checkpoint index')
    end = body.index('# Resolve a real system python3', start)
    checks = '''# Shared services are provisioned separately; never reinstall during a campaign.
test -f @MODEL_CHECKPOINT_INDEX@
if ! @SERVICE_PYTHON@ -c 'import swebench_service' > @SERVICE_CHECK_LOG@ 2>&1; then
    echo "ERROR: SWE-bench service import failed; see "@SERVICE_CHECK_LOG@ >&2
    echo "Provision the recipe's ARM64 SWE-bench service once before launching jobs." >&2
    exit 1
fi

'''
    if skip_swebench:
        service_start = checks.index('if ! @SERVICE_PYTHON@')
        checks = checks[:service_start]
    body = body[:start] + checks + body[end:]
    substitutions = {
        'INPUT_SLURM': recipe_dir / 'slurm_env.yaml',
        'INPUT_WORKFLOW': workflow,
        'INPUT_POINT': point_config,
        'SBATCH_OUT': run_dir / 'slurm_%j.out',
        'SBATCH_ERR': run_dir / 'slurm_%j.err',
        'OUTPUT_DIR': run_dir / 'output',
        'WORKSPACE_DIR': run_dir / 'workspace',
        'MERGED_YAML': run_dir / 'slurm_job.yaml',
        'RECIPE_DIR': recipe_dir,
        'MODEL_CHECKPOINT_INDEX': Path(resolve_value('MODEL_PATH', values)) / 'model.safetensors.index.json',
    }
    if not skip_swebench:
        substitutions.update({
            'SERVICE_PYTHON': Path(resolve_value('SERVICE_VENV', values)) / 'bin/python',
            'SERVICE_CHECK_LOG': run_dir / 'swebench_service_check.log',
        })
    for tag, value in substitutions.items():
        body = body.replace('@' + tag + '@', shlex.quote(str(value)))
    body = body.replace('@SFLOW_VERSION@', SFLOW_REVISION)
    if re.search(r'@[A-Z_]+@', body):
        raise ValueError('Unresolved reference batch runtime placeholder')
    script = run_dir / 'slurm_job.sh'
    lines = script.read_text().splitlines(keepends=True)
    last = max(index for index, line in enumerate(lines) if line.startswith('#SBATCH'))
    script.write_text(''.join(lines[:last + 1]) + '\n' + body)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('point_dir', type=Path, help='point_<C> folder of this recipe')
    parser.add_argument('--sflow', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, help='Runs land in <run-root>/<run name>; default <recipe>/run_logs/runs')
    parser.add_argument('--dependency', help='Optional sbatch dependency expression')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--dry-run', action='store_true')
    action.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    point_dir = args.point_dir.resolve()
    recipe = point_dir.parent
    agg = (point_dir / 'agg_config.yaml').is_file()
    point_config_name = 'agg_config.yaml' if agg else 'disagg_config.yaml'
    if not (point_dir / point_config_name).is_file() or recipe != Path(__file__).resolve().parents[1]:
        parser.error(f'{point_dir} is not a point folder of this recipe')
    run_name = point_dir.name + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_dir = (args.run_root or recipe / 'run_logs/runs').resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    for path in (run_dir / 'workspace', run_dir / 'output'):
        path.mkdir()
    # The job reads this frozen copy; run_logs and caches are not part of the recipe.
    frozen = run_dir / 'recipe'
    shutil.copytree(recipe, frozen, ignore=shutil.ignore_patterns('run_logs', '__pycache__'))
    frozen_point = frozen / point_dir.name
    manifest_path = run_dir / 'job_manifest.json'
    manifest = {'schema': 2, 'run_name': run_name, 'run_dir': str(run_dir), 'point': str(point_dir),
                'recipe': str(recipe), 'frozen_recipe': str(frozen),
                'created_utc': datetime.now(timezone.utc).isoformat(), 'state': 'preparing',
                'sflow_revision': SFLOW_REVISION, 'job_id': None, 'commands': {}}
    write_json(manifest_path, manifest)
    try:
        workflow = frozen_point / 'vllm_agg_perf_acc.yaml' if agg else frozen / 'vllm_disagg_perf_acc.yaml'
        files = [frozen / 'slurm_env.yaml', workflow, frozen_point / point_config_name]
        # The one launch-time value: where the frozen recipe is (slurm_env.yaml defaults it to the live recipe).
        recipe_dir_file = run_dir / 'recipe_dir.yaml'
        recipe_dir_file.write_text(yaml.safe_dump({'variables': {'RECIPE_DIR': {'value': str(frozen)}}}))
        values = {}
        for path in files + [recipe_dir_file]:
            values.update(variable_values(yaml.safe_load(path.read_text())))
        nodes = int(resolve_value('SLURM_NODES', values))
        mode = str(resolve_value('MODE', values))
        if mode not in ('perf', 'acc', 'both'):
            raise ValueError(f'MODE must be perf, acc or both, got {mode!r}')
        if agg:  # one DEP server per node
            backend_gpus = nodes * int(resolve_value('GPUS_PER_NODE', values))
        else:
            counts = {name: int(resolve_value(name, values)) for name in (
                'PREFILL_WORKERS', 'PREFILL_GPUS_PER_WORKER', 'DECODE_WORKERS', 'DECODE_GPUS_PER_WORKER')}
            backend_gpus = sum(counts[f'{r}_WORKERS'] * counts[f'{r}_GPUS_PER_WORKER'] for r in ('PREFILL', 'DECODE'))
        image = str(resolve_value('VLLM_CONTAINER_IMAGE', values))
        if not image or (mode != 'perf' and not resolve_value('SWE_IMAGE_REGISTRY', values)):
            raise ValueError('Set VLLM_CONTAINER_IMAGE and, for accuracy, SWE_IMAGE_REGISTRY')
        # A docker:// image is pulled by pyxis on the compute nodes; a local image must exist before submitting.
        if args.submit and not image.startswith('docker://'):
            image_path = Path(image)
            if not image_path.is_file() or image_path.stat().st_size == 0:
                raise FileNotFoundError(f'Runtime image is not ready: {image_path}')
        reference = recipe.parents[1] / 'tools/reference_batch_runtime.sh.in'
        shutil.copy2(reference, run_dir / reference.name)
        allocation_args = allocation_options(values, nodes)
        account = str(resolve_value('SLURM_ACCOUNT', values))
        batch_command = [args.sflow, 'batch']
        for path in files + [recipe_dir_file]:
            batch_command += ['--file', path]
        batch_command += ['--workspace-dir', run_dir / 'workspace', '--output-dir', run_dir / 'output',
                          '--job-name', account + ('-dsv41.agg-' if agg else '-dsv41.disagg-') + run_name,
                          '--account', account,
                          '--partition', resolve_value('SLURM_PARTITION', values),
                          '--time', resolve_value('SLURM_TIME', values),
                          '--nodes', nodes, '--sflow-version', SFLOW_REVISION,
                          '--sbatch-output', run_dir / 'slurm_%j.out',
                          '--sbatch-error', run_dir / 'slurm_%j.err',
                          '--sbatch-path', run_dir / 'slurm_job.sh']
        batch_command += ['--sbatch-extra-args=' + value for value in allocation_args]
        manifest['commands']['sflow_batch'] = list(map(str, batch_command))
        run_logged(batch_command, run_dir / 'sflow_batch.log')
        # perf skips SWE-bench, so the batch script does not require the SWE service venv.
        render_runtime(run_dir / reference.name, run_dir, frozen, workflow, frozen_point / point_config_name, values,
                       skip_swebench=mode == 'perf')
        run_logged(['bash', '-n', run_dir / 'slurm_job.sh'], run_dir / 'bash_validation.log')
        plan_command = [args.sflow, 'run', '--file', run_dir / 'slurm_job.yaml',
                        '--workspace-dir', run_dir / 'workspace',
                        '--output-dir', run_dir / 'output', '--dry-run']
        manifest['commands']['sflow_plan'] = list(map(str, plan_command))
        run_logged(plan_command, run_dir / 'sflow_plan_validation.log')
        manifest.update({'nodes': nodes, 'mode': mode, 'concurrency': int(resolve_value('CONCURRENCY', values)),
                         'backend_gpus': backend_gpus,
                         'allocation_args': allocation_args,
                         'runtime_image': image,
                         'recipe_sha256': {str(p.relative_to(frozen)): sha256(p)
                                           for p in sorted(frozen.rglob('*')) if p.is_file()},
                         'batch_sha256': sha256(run_dir / 'slurm_job.sh'),
                         'merged_yaml_sha256': sha256(run_dir / 'slurm_job.yaml'),
                         'state': 'dry_run_complete'})
        write_json(manifest_path, manifest)
        if args.submit:
            submit = ['sbatch', '--parsable']
            if args.dependency:
                submit.append('--dependency=' + args.dependency)
            submit.append(str(run_dir / 'slurm_job.sh'))
            manifest['commands']['sbatch'] = submit
            result = subprocess.run(submit, text=True, capture_output=True, check=True)
            job_id = result.stdout.strip().split(';')[0]
            if not job_id.isdigit():
                raise RuntimeError(f'Unexpected sbatch output: {result.stdout!r}')
            (run_dir / 'submission_job_id.txt').write_text(result.stdout)
            manifest.update({'state': 'submitted', 'job_id': job_id})
            (run_dir / 'SUBMITTED').touch()
        else:
            (run_dir / 'DRY_RUN_COMPLETE').touch()
        write_json(manifest_path, manifest)
        print(json.dumps({'run_dir': str(run_dir), 'state': manifest['state'],
                          'job_id': manifest['job_id'], 'nodes': nodes}))
    except Exception as error:
        manifest.update({'state': 'preparation_failed', 'error': str(error)})
        write_json(manifest_path, manifest)
        raise


if __name__ == '__main__':
    main()
