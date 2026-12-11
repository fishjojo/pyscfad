import numpy
import pytest
import jax

def test_import():
    try:
        from pyscfadlib import lapack as lp
    except ImportError as e:
        raise ImportError(e)

@pytest.mark.parametrize(
    "dtype", [numpy.float32, numpy.float64, numpy.complex64, numpy.complex128])
def test_sygvd_ffi(dtype):
    """Run the LAPACK FFI targets under the installed jax.

    jax registers the targets, and checks them against the FFI API version of
    jaxlib, only when the backend is initialized, so importing the module does
    not catch a wheel built against FFI headers newer than the installed jaxlib.
    """
    jax.config.update("jax_enable_x64", True)
    from pyscfadlib import lapack as lp

    n = 4
    rng = numpy.random.default_rng(0)
    cplx = numpy.iscomplexobj(numpy.zeros(1, dtype))
    def rand():
        x = rng.standard_normal((n, n))
        return x + 1j * rng.standard_normal((n, n)) if cplx else x
    a = rand()
    a = (a + a.conj().T).astype(dtype)
    b = rand()
    b = (b @ b.conj().T + n * numpy.eye(n)).astype(dtype)
    real = numpy.float32 if dtype in (numpy.float32, numpy.complex64) else numpy.float64

    target = lp.prepare_lapack_call("hegvd_ffi" if cplx else "sygvd_ffi",
                                    numpy.dtype(dtype))
    call = jax.ffi.ffi_call(
        target,
        (jax.ShapeDtypeStruct((n, n), dtype),
         jax.ShapeDtypeStruct((n, n), dtype),
         jax.ShapeDtypeStruct((n,), real),
         jax.ShapeDtypeStruct((), numpy.int32)),
        input_layouts=[(0, 1), (0, 1)],
        output_layouts=[(0, 1), (0, 1), (0,), ()],
        input_output_aliases={0: 0, 1: 1},
    )
    # the LAPACK targets are registered for the CPU only
    cpu = jax.devices("cpu")[0]
    _, _, w, info = call(jax.device_put(a, cpu), jax.device_put(b, cpu),
                         itype=numpy.int32(1),
                         jobz=numpy.uint8(ord("V")), uplo=numpy.uint8(ord("L")))
    assert int(info) == 0

    l = numpy.linalg.cholesky(b.astype(numpy.complex128 if cplx else numpy.float64))
    linv = numpy.linalg.inv(l)
    w0 = numpy.linalg.eigvalsh(linv @ a @ linv.conj().T)
    tol = 1e-4 if real == numpy.float32 else 1e-10
    assert abs(numpy.asarray(w) - w0).max() < tol
