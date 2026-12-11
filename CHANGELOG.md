# Change log

## pyscfad 0.3.5 (December 10, 2026)

* Changes
  * Update supported jax version (`>=0.10.1,<0.13`), adding jax 0.11 and 0.12.
  * Build pyscfadlib and the CUDA plugins against the FFI headers of jax 0.10.1, the oldest supported version, so that the same wheels work with jax 0.10.1 through 0.12.
  * Support PySCF's SCF initial guesses in `SCFLite` (#172).
  * Speed up the density-fitted HF, MP2 and CCSD paths with `pyscfad_moleintor_opt` and reduce their memory use, with new pyscfadlib kernels for the DF-MP2 energy and its derivative and for the low-rank exchange cotangent (#178, #179, #180).
  * Precondition the implicit differentiation of density-fitted HF (#178).

* Bug fixes
  * Fix NaN in Anderson mixing at FP32 working precision near SCF convergence.
  * Fix the SP2 SCF gradient dropping the density-matrix response (#174).
  * Fix periodic GFN1-xTB for supercells: the EHT contribution between an atom and its periodic images, the per-cell target charge of qbroyden, and the Ewald background charge (#173).

## pyscfad 0.3.4 (September 17, 2026)

* Changes
  * Add basis parameter derivatives for the `MoleLite` paths.
  * Deprecate the `trace_coords`/`trace_basis` flags for the `MoleLite` paths.
  * Add derivatives of the packed two-electron integrals (`aosym` s4/s8) for the `MoleLite` paths.
  * Add fully jittable RHF and DIIS/CDIIS.
  * Add fully jittable RCCSD.
  * Add batched (padded) periodic GFN1-xTB with k-point sampling.
  * Add FP32 working precision for periodic GFN1-xTB.
  * Add UMP2 (`Mole` path).
  * Report the spin-component correlation energies for MP2 methods.

* Bug fixes
  * Fix pbc SCF derivatives with pyscf >= 2.12 (#161).
  * Fix data races in the pyscfadlib VJP drivers, int32 stride overflow for large integral arrays, and crashes with more than 128 OpenMP threads (#168).
  * Fix the CCSD(T) VJP cotangent layout for `ovvv` (#165).
  * Fix `mol.dumps()` warning once per traced attribute (#165).
  * Fix `ml.gto.basis_array` for generally contracted basis sets and `int2e`.
  * Fix the coordination numbers (`xtb.param.cn_d3`) for periodic GFN1-xTB.
  * Fix NaN gradients from the smearing chemical-potential solve for zero-electron (fully padded) systems.

## pyscfad 0.3.3 (June 29, 2026)

* Changes
  * Add GHF and its density-fitted variant.
  * Add cuint GPU backend for lattice overlap integrals.
  * Add FP32 working precision for XTB.
  * Add `numpy.safe_sqrt` and `numpy.safe_reciprocal` for stable derivatives at singularities.
  * Build the CUDA plugin with CMake (replacing Bazel) and add a CUDA 13 plugin.
  * Add opt-in cuSOLVER FP32/FP64 tensor-core emulation for the generalized eigensolver.
  * Pool cuSOLVER handles to speed up the CUDA generalized eigensolver.
  * Reduce memory use of integral nuclear derivatives.
  * Update `eigh` for compatibility with pyscf 2.13.
  * Update `scipy.logm` for compatibility with newer scipy (drop deprecated `disp` argument).

* Bug fixes
  * Fix NaN in XTB QMMM gradients, and improve qbroyden stability.
  * Fix repeated recompilation in `dft.RKS` AO-grid gradients.
  * Fix CUDA-plugin runtime dependencies for the `with_cuda` extra (CUDA 12 and 13).
  * Fix missing numpy and packaging runtime dependencies for pyscfadlib.

## pyscfad 0.3.2 (April 24, 2026)

* Changes
  * Update supported jax version (>=0.9.1)

## pyscfad 0.3.1 (April 20, 2026)

* Changes
  * Fix 0.3.0 wheel (add missing data files)

## pyscfad 0.3.0 (April 19, 2026)

* Changes
  * Add GFN1-XTB (molecular and PBC, with batching, no dispersion or halogen corrections).
  * Add QM/MM for XTB.
  * Add interface to [cuint](https://github.com/fishjojo/cuint).
  * Add SP2 SCF solver.
  * Add Anderson SCF solve.
  * Add Broyden charge self-consistency solver.
  * Add light version Mole/Cell class.
  * Add light version SCF/KSCF class.

## pyscfad 0.2.0 (December 18, 2025)

* Changes
  * Add support to Python 3.14.
  * Update for compatibility with jax 0.8.

* Bug fixes
  * Fix stress tensor

## pyscfad 0.1.11 (August 13, 2025)

* Changes
  * Drop support to Python 3.10.
  * Update for compatibility with pyscf 2.10.
  * Update for compatibility with jax 0.7.
  * Add int3c2e auxiliary basis response.
  * Update rcut estimation for lattice sum.

* Bug fixes
  * Fix optimized DF-CCSD(T)
  * Fix implicit differentiation for PBC methods

## pyscfad 0.1.10 (April 12, 2025)

* Changes
  * Fix 0.1.9 wheel

## pyscfad 0.1.9 (April 11, 2025)

* Changes
  * Drop support to Python 3.9.
  * Refactor code for dynamic polarizability.
  * Update for compatibility with pyscf 2.7, and 2.8.
  * Add unrestricted KS-DFT.
  * Add CUDA support.

* Bug fixes
  * Fix 1e integral high-order derivatives

## pyscfad 0.1.8 (October 30, 2024)

* Changes
  * Add support to Python 3.13.
  * Add `scipy.logm` ensuring real results when possible.

* Bug fixes
  * Fix `logger.flush` not catching certain formats.

## pyscfad 0.1.7 (July 26, 2024)

* Changes
  * Drop support to Python 3.8.
  * Add `pytree.PytreeNode`.
  * Adapt class definition using `PytreeNode`.
  * Add `util.to_pyscf`.
  * Update `gto.mole._moleintor_jvp` for shell slicing.
  * Add `scipy.linalg.eigh` JAX primitive for CPU.
  * Improve `lo.orth.lowdin` gradient stability.

* Bug fixes
  * Fix example `dft/01-DFT+U.py`.
  * Fix `scf.addons.canonical_orth_`.
  * Fix GMRES solver for scipy versions before 1.12.

## pyscfad 0.1.6 (June 27, 2024)
* Changes
  * Update GMRES solver according to scipy updates.

* Bug fixes
  * Fix minor import error in `lo.pipek`.
  * Fix PBC lattice response.
  * Fix pyscfadlib runtime link issue.

## pyscfad 0.1.5 (June 22, 2024)
* Changes
  * pyscfad is now compatable with pyscf 2.6.
  * Add `backend` module (experimental).
  * Add GCCSD(T).
  * Add interface to Jabobi sweep for Pipek-Mezey localization.

* Bug fixes
  * Fix LRC hybrid density functionals.

## pyscfad 0.1.4 (Mar 5, 2024)
* Changes
  * pyscfad is now compatable with pyscf 2.3.
  * Drop support for python 3.7.
  * Drop dependence on jaxopt.
  * Update JAX custom pytree node auxiliary data for safe comparison.
  * Add `pyscfadlib`, fast C codes for custom VJPs.
  * Add dynamic configuration.
  * Allow `implicit_diff` to use preconditioners.
  * Improve `scipy.linalg.eigh`.
  * Add `scipy.linalg.svd`.
  * Improve `lib.unpack_tril`, `lib.pack_tril`.
  * Refactor `gto.moleintor`.
  * Add fast VJP for molecular integrals.
  * Improve `gto.eval_gto` performance.
  * Add `gto.eval_gto` gradient w.r.t. `Mole.ctr_coeff` and `Mole.exp`.
  * Avoid `df.DF` to create temperary files.
  * Optimize `df.df_jk`.
  * Add `scf.cphf`.
  * Add `ao2mo._ao2mo`.
  * Add `lo.iao`, `lo.boys`, `lo.pipek`, `lo.orth`.
  * Add `geomopt`.
  * Add `mp.dfmp2`, MP2 one-RDM.
  * Consider permutation symmetry for CCSD.
  * Disable `jit` for CCSD which causes memory leak.
  * Simplify implementation of `cc.ccsd_t_slow`.
  * Add optimized `cc.ccsd_t`.
  * Add iterative CCSD(T) solver.
  * Add `cc.dfccsd`, `cc.dcsd`.
  * Add `tools.timer`.

* Bug fixes
  * Fix integral derivatives w.r.t. `Mole.ctr_coeff` and `Mole.exp`.

## pyscfad 0.1.3 (Sep 13, 2023)
* Bug fixes
  * Fix installation issues.

## pyscfad 0.1.2 (Mar 13, 2023)
* Changes
  * Add AD support for ROHF.

## pyscfad 0.1.1 (Jan 25, 2023)
* Changes
  * pyscfad is now compatable with pyscf 2.1.

## pyscfad 0.1.0 (Aug 3, 2022)
* Changes
  * First release.
