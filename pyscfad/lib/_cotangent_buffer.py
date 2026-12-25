# Copyright 2026 The PySCFAD Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

'''
In-place accumulation of the cotangent of a large array, e.g., the
density fitting tensor.

The cotangent of an array used by several custom VJPs is the sum of their
contributions, and JAX allocates every contribution and every partial sum,
each as large as the array. Instead, the custom VJP producing the array
registers it in its forward rule (:func:`register`). The backward rule of a
consumer then adds its contribution to the buffer of the array
(:func:`get`) and returns ``None`` (zero) as its cotangent. The backward
rule of the producer, which runs after those of all its consumers, takes the
buffer (:func:`pop`) along with the cotangent passed by JAX.

A consumer must only use the buffer for an array that it differentiates
(perturbed) and whose cotangent goes unchanged to the producer, as in a
reverse pass through the producer, including the nested VJPs whose
cotangents are returned to it, e.g., the implicit differentiation of SCF.

The array is identified by the address of its data, so the backward rules must
get the array itself. But since version 0.12.2, JAX passes them a copy, of type
``jax.Array``, of every numpy array in the residuals; only a ``jax.Array`` is passed
as it is. The array is thus allocated by :func:`empty`, in memory that JAX can
share, and every forward rule that keeps it for the backward pass, including the
one of implicit differentiation, returns its residuals through :func:`residuals`.
Any other large array that a forward rule saves can avoid the copy, which JAX makes
in the memory of the GPU if there is one, by :func:`empty` and :func:`share`.
'''

import weakref
import numpy
import jax
from jax.tree_util import tree_map

# alignment in bytes for which JAX shares the memory of a numpy array on CPU
_ALIGN = 64

_buffers = {}

def empty(shape):
    '''``numpy.empty(shape)`` in memory that JAX can share'''
    size = int(numpy.prod(shape))
    buf = numpy.empty(size + _ALIGN//8)
    p0 = -buf.ctypes.data % _ALIGN // 8
    return buf[p0:p0+size].reshape(shape)

def _owner(x):
    # the array owning the data of x, kept alive by all the views of x
    while isinstance(x.base, numpy.ndarray):
        x = x.base
    return x

class _Buffer:
    def __init__(self, x):
        self.ref = weakref.ref(_owner(x))
        self.shape = x.shape
        self.dtype = x.dtype
        self.data = None

def _data_ptr(x):
    if isinstance(x, numpy.ndarray):
        return x.__array_interface__['data'][0]
    if (isinstance(x, jax.Array) and not isinstance(x, jax.core.Tracer)
            and len(x.devices()) == 1):
        return x.unsafe_buffer_pointer()
    return None

def register(x):
    '''Register the numpy array ``x`` for the in-place accumulation of
    its cotangent, until ``x`` is deleted.'''
    key = _data_ptr(x)
    _buffers[key] = _Buffer(x)
    weakref.finalize(_owner(x), _buffers.pop, key, None)

def _lookup(x):
    if not _buffers:
        return None
    buf = _buffers.get(_data_ptr(x))
    if (buf is None or buf.ref() is None
            or buf.shape != x.shape or buf.dtype != x.dtype):
        return None
    return buf

def registered(x):
    '''Whether the cotangent of ``x`` is accumulated in a buffer'''
    return _lookup(x) is not None

def share(x):
    '''A ``jax.Array`` on the CPU that shares the memory of the numpy array ``x``,
    allocated by :func:`empty`, for a forward rule to return among its residuals.
    The backward rule gets ``x`` back, read-only, by ``numpy.asarray``.
    '''
    try:
        cpu = jax.local_devices(backend='cpu')[0]
    except RuntimeError: # no CPU backend, e.g., JAX_PLATFORMS=cuda
        return x
    # NOTE not committed to the CPU, unlike with device_put(x, cpu)
    with jax.default_device(cpu):
        return jax.device_put(x, may_alias=True)

def residuals(tree):
    '''``tree`` with every registered numpy array replaced by :func:`share` of it,
    for a forward rule to return as its residuals.'''
    if not _buffers:
        return tree

    def alias(x):
        if isinstance(x, numpy.ndarray) and registered(x):
            return share(x)
        return x
    return tree_map(alias, tree)

def get(x):
    '''The buffer to add the cotangent of ``x`` to, or ``None`` if ``x``
    is not registered.'''
    buf = _lookup(x)
    if buf is None:
        return None
    if buf.data is None:
        buf.data = numpy.zeros(buf.shape, dtype=buf.dtype)
    return buf.data

def pop(x):
    '''The cotangent of ``x`` accumulated so far, or ``None`` if nothing
    was added, and empty the buffer for the next reverse pass.'''
    buf = _lookup(x)
    if buf is None:
        return None
    data, buf.data = buf.data, None
    return data
