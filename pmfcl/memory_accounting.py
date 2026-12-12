"""Consistent post-task memory accounting for continual-learning experiments.

The retained CL-state metric is an information-representation cost: it excludes
one predictor, charges compact matrix/manifold coordinates, and represents each
required sample count as an unsigned 64-bit integer. Tensor-storage diagnostics
instead count unique backing allocations. Python container overhead is reported
separately because it is interpreter/platform dependent.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, Iterable, List, Set, Tuple

import numpy as np
import torch


MIB = 1024 ** 2
SAMPLE_COUNT_BYTES = 8
MEMORY_ACCOUNTING_VERSION = 1
MEMORY_FIELDS = (
    'retained_cl_state_bytes',
    'allocated_live_tensor_bytes',
    'allocated_unused_tensor_bytes',
    'python_metadata_bytes',
    'excluded_predictor_bytes',
)


def symmetric_dof(dimension: int) -> int:
    """Number of scalars in a compact symmetric matrix."""
    return dimension * (dimension + 1) // 2


def stiefel_dof(rows: int, columns: int) -> int:
    """Intrinsic dimension of the real Stiefel manifold St(rows, columns)."""
    return rows * columns - columns * (columns + 1) // 2


def _tensor_storage_key(tensor: torch.Tensor) -> Tuple[Any, ...]:
    storage = tensor.untyped_storage()
    return ('torch', str(tensor.device), storage.data_ptr(), storage.nbytes())


def _array_storage_key(array: np.ndarray) -> Tuple[Any, ...]:
    root = array
    while isinstance(root.base, np.ndarray):
        root = root.base
    address = root.__array_interface__['data'][0]
    return ('numpy', address, root.nbytes)


def unique_storage_bytes(values: Iterable[Any], seen: Set[Tuple[Any, ...]] | None = None) -> int:
    """Count unique tensor/array backing allocations recursively."""
    seen = set() if seen is None else seen
    total = 0

    def visit(value: Any) -> None:
        nonlocal total
        if isinstance(value, torch.Tensor):
            key = _tensor_storage_key(value)
            if key not in seen:
                seen.add(key)
                total += value.untyped_storage().nbytes()
        elif isinstance(value, np.ndarray):
            key = _array_storage_key(value)
            if key not in seen:
                seen.add(key)
                total += key[-1]
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for value in values:
        visit(value)
    return total


def _python_size(value: Any) -> int:
    if isinstance(value, list):
        return sys.getsizeof(value) + sum(sys.getsizeof(item) for item in value)
    return sys.getsizeof(value)


def _empty_breakdown() -> Dict[str, int]:
    return {field: 0 for field in MEMORY_FIELDS}


def _tensor_element_size(value: Any, default: int = 8) -> int:
    return value.element_size() if isinstance(value, torch.Tensor) else default


def _pmf_task_representation_bytes(task_info: Dict[str, Any], kind: str) -> int:
    singular_values = task_info['S']
    basis = task_info['V']
    rank = int(task_info.get('rank', singular_values.numel()))
    feature_dim = int(basis.shape[0])
    basis_scalars = stiefel_dof(feature_dim, rank)
    if kind == 'linear':
        output_dim = int(task_info['y_tilde'].shape[-1])
        target_scalars = rank * output_dim
        target_size = _tensor_element_size(task_info['y_tilde'])
    else:
        class_count = int(task_info['theta_min'].shape[-1])
        target_scalars = feature_dim * (class_count - 1)
        target_size = _tensor_element_size(task_info['theta_min'])
    return (
        basis_scalars * _tensor_element_size(basis)
        + rank * _tensor_element_size(singular_values)
        + target_scalars * target_size
    )


def _measure_pmf(model: Any, kind: str) -> Dict[str, int]:
    result = _empty_breakdown()
    seen: Set[Tuple[Any, ...]] = set()
    task_data = getattr(model, 'task_data', []) or []
    current_task_info = getattr(model, 'current_task_info', None)
    task_sizes = getattr(model, 'task_sizes', []) or []
    saturated = bool(getattr(model, 'rank_saturated', False))

    predictor = getattr(model, 'theta', None)
    result['excluded_predictor_bytes'] = unique_storage_bytes([predictor], seen)

    if saturated:
        A_matrix = getattr(model, 'A_matrix', None)
        if isinstance(A_matrix, torch.Tensor):
            dimension = int(A_matrix.shape[0])
            result['retained_cl_state_bytes'] += symmetric_dof(dimension) * A_matrix.element_size()
            result['allocated_live_tensor_bytes'] += unique_storage_bytes([A_matrix], seen)

        if kind == 'logistic':
            b_vector = getattr(model, 'b_vector', None)
            if isinstance(b_vector, torch.Tensor):
                class_count = int(b_vector.shape[1])
                result['retained_cl_state_bytes'] += dimension * (class_count - 1) * b_vector.element_size()
                result['allocated_live_tensor_bytes'] += unique_storage_bytes([b_vector], seen)
        else:
            result['allocated_unused_tensor_bytes'] += unique_storage_bytes(
                [getattr(model, 'b_vector', None)], seen
            )

        # Sample-proportional recursion needs one cumulative count. Fixed-alpha
        # logistic recursion depends on neither past nor current sample totals.
        fixed_alpha = kind == 'logistic' and getattr(getattr(model, 'args', None), 'pmf_alpha', None) is not None
        if not fixed_alpha:
            result['retained_cl_state_bytes'] += SAMPLE_COUNT_BYTES
        result['allocated_unused_tensor_bytes'] += unique_storage_bytes(
            [task_data, current_task_info], seen
        )
    else:
        for task_info in task_data:
            result['retained_cl_state_bytes'] += _pmf_task_representation_bytes(task_info, kind)
        result['retained_cl_state_bytes'] += len(task_sizes) * SAMPLE_COUNT_BYTES
        result['allocated_live_tensor_bytes'] += unique_storage_bytes([task_data], seen)
        result['allocated_unused_tensor_bytes'] += unique_storage_bytes(
            [getattr(model, 'A_matrix', None), getattr(model, 'b_vector', None), current_task_info], seen
        )

    result['python_metadata_bytes'] = _python_size(task_sizes)
    # PMF prediction uses theta directly, leaving the inherited backbone unused.
    net = getattr(model, 'net', None)
    if net is not None:
        result['allocated_unused_tensor_bytes'] += unique_storage_bytes(list(net.parameters()), seen)
    return result


def _measure_replay(model: Any, fields: List[str]) -> Dict[str, int]:
    result = _empty_breakdown()
    result['excluded_predictor_bytes'] = unique_storage_bytes(
        list(getattr(model, 'net', torch.nn.Module()).parameters())
    )
    buffer = getattr(model, 'buffer', None)
    if buffer is None:
        return result
    valid_count = len(buffer)
    tensors = [getattr(buffer, field, None) for field in fields]
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor):
            result['retained_cl_state_bytes'] += tensor[:valid_count].numel() * tensor.element_size()
        elif isinstance(tensor, np.ndarray):
            result['retained_cl_state_bytes'] += tensor[:valid_count].nbytes
    result['retained_cl_state_bytes'] += SAMPLE_COUNT_BYTES
    result['allocated_live_tensor_bytes'] = unique_storage_bytes(tensors)
    result['python_metadata_bytes'] = _python_size(getattr(buffer, 'num_seen_examples', 0))
    return result


def _measure_si(model: Any) -> Dict[str, int]:
    result = _empty_breakdown()
    result['excluded_predictor_bytes'] = unique_storage_bytes(
        list(getattr(model, 'net', torch.nn.Module()).parameters())
    )
    fields = [getattr(model, 'checkpoint', None), getattr(model, 'big_omega', None)]
    result['retained_cl_state_bytes'] = sum(
        value.numel() * value.element_size() for value in fields if isinstance(value, torch.Tensor)
    )
    result['allocated_live_tensor_bytes'] = unique_storage_bytes(fields)
    # small_omega is reset to the Python integer zero at the post-task boundary.
    result['python_metadata_bytes'] = _python_size(getattr(model, 'small_omega', 0))
    return result


def _measure_ewc_on(model: Any) -> Dict[str, int]:
    """Count the consolidated Fisher and checkpoint used by online EWC."""
    result = _empty_breakdown()
    result['excluded_predictor_bytes'] = unique_storage_bytes(
        list(getattr(model, 'net', torch.nn.Module()).parameters())
    )
    fields = [getattr(model, 'checkpoint', None), getattr(model, 'fish', None)]
    result['retained_cl_state_bytes'] = sum(
        value.numel() * value.element_size() for value in fields if isinstance(value, torch.Tensor)
    )
    result['allocated_live_tensor_bytes'] = unique_storage_bytes(fields)
    return result


def measure_method_memory(model: Any, method: str, pmf_kind: str | None = None) -> Dict[str, int]:
    """Measure memory immediately after ``meta_end_task`` in bytes."""
    if method in {'pmf_cl', 'pmf_cl_logistic'}:
        return _measure_pmf(model, pmf_kind or ('logistic' if method.endswith('logistic') else 'linear'))
    if method == 'er':
        return _measure_replay(model, ['examples', 'labels'])
    if method == 'der':
        return _measure_replay(model, ['examples', 'logits'])
    if method == 'si':
        return _measure_si(model)
    if method == 'ewc_on':
        return _measure_ewc_on(model)
    result = _empty_breakdown()
    net = getattr(model, 'net', None)
    if net is not None:
        result['excluded_predictor_bytes'] = unique_storage_bytes(list(net.parameters()))
    return result


def assert_pmf_post_saturation_flat(trace: List[Dict[str, int]]) -> None:
    """Verify the retained representation and live tensor state stop growing."""
    if len(trace) < 2:
        return
    retained = [entry['retained_cl_state_bytes'] for entry in trace]
    live = [entry['allocated_live_tensor_bytes'] for entry in trace]
    assert len(set(retained)) == 1, f'PMF retained state grew after saturation: {retained}'
    assert len(set(live)) == 1, f'PMF live tensor storage grew after saturation: {live}'


def bytes_to_mib(value: float) -> float:
    return value / MIB
