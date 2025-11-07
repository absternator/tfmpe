# Implementation Plan: Bottom-Up Training Algorithm

## Task Overview

Implementation follows a test-driven approach: first write the E2E test to establish expected behavior, then implement the algorithm incrementally to make the test pass. The approach prioritizes completing a working end-to-end test before implementation details, enabling rapid iteration and validation.

## Steering Document Compliance

- **Functions over Classes** (tech.md): `fit_bottom_up()` is a standalone function, not a class
- **Type Annotations** (tech.md): Full jaxtyping with `Array`, `PRNGKeyArray`, `Callable` types
- **Code Quality** (tech.md): <80 char lines, reuse existing components, clear logic
- **Project Structure** (structure.md): Single file addition to `tfmpe/estimators/training.py`; tests in existing `test_e2e_training.py`

## Atomic Task Requirements

Each task is scoped to 1-3 related files, completable in 15-30 minutes, with a single testable outcome.

## Tasks

### Task 1: Create E2E Test for Bottom-Up Training (TEST FIRST)

- [ ] 1. Write `TestE2ETrainingBottomUp` test class in test_e2e_training.py
  - File: `test/test_estimators/test_e2e_training.py`
  - Create new test class `TestE2ETrainingBottomUp` after existing `TestE2ETrainingFast` class
  - Add test method `test_fit_bottom_up_trains_successfully()` that:
    - Uses `create_hierarchical_gaussian_data()` to generate 2 rounds of data (n_samples=10 per round)
    - Calls `fit_bottom_up(tfmpe, y_obs, simulator_fn, prior_fn, n_rounds=2, n_samples_per_round=10, opt, n_iter=5, rng)`
    - Asserts returned TFMPE is valid (not None, has expected attributes)
    - Asserts losses is list of 2 tuples (one per round)
    - Asserts all losses are finite: `jnp.all(jnp.isfinite(losses[i][j]))` for each round and train/val pair
  - Add test method `test_fit_bottom_up_loss_decreases()` that:
    - Verifies no catastrophic divergence by checking train loss in later iterations < 10x first iteration per round
  - Add minimal test helper `create_simulator_fn()` that wraps existing model simulator
  - Add minimal test helper `create_prior_fn()` that returns sampled parameters from prior
  - _Requirements: 1.1_
  - _Leverage: test/test_estimators/test_e2e_training.py (existing test patterns), tfmpe/preprocessing/tokens.py_

### Task 2: Implement Core `fit_bottom_up()` Function Skeleton

- [ ] 2. Add `fit_bottom_up()` function stub to tfmpe/estimators/training.py
  - File: `tfmpe/estimators/training.py`
  - Add import statements at top: `from typing import Dict, List, Callable`, `Labeller` from preprocessing, `TFMPE` if not already imported
  - Add function signature matching design doc (full type annotations)
  - Add docstring (numpy style) with Parameters, Returns, Examples sections
  - Implement function body as stub: `pass` or minimal logic
  - Add type annotation imports needed: `Callable`, `Tuple`, `List`
  - Purpose: Establish function interface and type contract for E2E test to call
  - _Requirements: 4.1_
  - _Leverage: fit_fast() signature and docstring pattern in same file_

### Task 3: Implement Round 0 (Prior Sampling + Local Likelihood Training)

- [ ] 3. Implement Round 0 initialization in `fit_bottom_up()` function
  - File: `tfmpe/estimators/training.py`
  - Replace stub with implementation:
    - Split PRNG key for round 0: `rng_round0, rng_fit = jax.random.split(rng)`
    - Sample parameters from prior: `theta_samples = prior_fn(rng_round0)` (returns Dict[str, Array])
    - Simulate observations: `y_simulated = {**y_obs}` (copy structure, overwrite values by calling simulator_fn per sample)
    - Create context tokens: `Tokens.from_pytree(y_simulated, sample_ndims=1)` (1 sample dim for stacked samples)
    - Create param tokens: `Tokens.from_pytree(theta_samples, sample_ndims=1)`
    - Call fit_fast: `tfmpe_r0, (train_loss_r0, val_loss_r0) = fit_fast(tfmpe, theta_samples_tokens, y_simulated_tokens, ...)`
    - Collect losses: `all_losses = [(train_loss_r0, val_loss_r0)]`
  - Handle PRNG key splitting for fit_fast call
  - Add inline comments explaining round 0 purpose
  - Purpose: Train initial local likelihood estimator
  - _Requirements: 2.1_
  - _Leverage: fit_fast() in same file, Tokens.from_pytree() from preprocessing_

### Task 4: Implement Rounds 1+ (Posterior Sampling + Local Likelihood + Global Posterior)

- [ ] 4. Implement iterative round logic in `fit_bottom_up()` function
  - File: `tfmpe/estimators/training.py`
  - After Round 0, add loop: `for round_idx in range(1, n_rounds):`
  - **Step 4a - Posterior Sampling**:
    - Sample posterior: `theta_samples = tfmpe.sample_posterior(context_tokens, n_samples_per_round, rng_posterior)`
    - where context_tokens is Tokens of y_obs (create once before loop, reuse)
  - **Step 4b - Local Likelihood Training**:
    - Simulate new observations for sampled thetas: `y_new = simulator_fn(theta_samples)`
    - Create context tokens from y_new: `context_tokens_local = Tokens.from_pytree(y_new, ...)`
    - Create param tokens from thetas: `param_tokens_local = Tokens.from_pytree(theta_samples, ...)`
    - Call fit_fast for local likelihood: `tfmpe, (train_loss_local, val_loss_local) = fit_fast(...)`
  - **Step 4c - Global Posterior Training**:
    - Decode parameter estimates from local likelihood: `theta_improved = tfmpe.sample_posterior(context_tokens_local, n_samples_per_round, rng_decode)`
    - Re-create context tokens from original y_obs (fixed observed context)
    - Create param tokens for global posterior (theta + z):
      - Need to construct dict with both theta keys and latent z keys
      - Use `Tokens.from_pytree()` with expanded key set
    - Call fit_fast for global posterior: `tfmpe, (train_loss_global, val_loss_global) = fit_fast(...)`
  - Append losses: `all_losses.append((train_loss_global, val_loss_global))` (or combine local+global per round as needed)
  - Add inline comments for each step
  - Purpose: Iteratively refine posteriors through rounds
  - _Requirements: 2.2_
  - _Leverage: TFMPE.sample_posterior(), fit_fast(), Tokens.from_pytree()_

### Task 5: Handle Return Value and Finalize Function

- [ ] 5. Complete `fit_bottom_up()` return value and error handling
  - File: `tfmpe/estimators/training.py`
  - Add validation at function start:
    - Check `n_rounds >= 1`: raise ValueError with message
    - Check optimizer is valid (basic type check)
  - Ensure all_losses is properly formatted: list of (train_losses, val_losses) tuples, one per round
  - Return statement: `return tfmpe, all_losses`
  - Add docstring section documenting non-jittable behavior and expected usage
  - Add error scenarios to docstring: ValueError cases
  - Purpose: Establish complete, validated function with error handling
  - _Requirements: 4.1, 3.1_
  - _Leverage: error handling patterns in fit_fast() docstring_

### Task 6: Run E2E Test and Debug Integration Issues

- [ ] 6. Execute E2E test and fix integration issues
  - Files: `test/test_estimators/test_e2e_training.py`, `tfmpe/estimators/training.py`
  - Run: `python -m pytest test/test_estimators/test_e2e_training.py::TestE2ETrainingBottomUp::test_fit_bottom_up_trains_successfully -xvs`
  - Expected failures/issues:
    - Import errors: Add missing imports in training.py (e.g., Labeller, Tokens)
    - Shape mismatches: Debug simulator_fn output shapes vs. expected token shapes
    - PRNG key management: Fix key splitting if needed
    - Token reconstruction: Verify decode/encode consistency
  - Debug by:
    - Adding print statements for token shapes and data structure
    - Checking y_simulated structure matches y_obs keys
    - Validating theta_samples dict keys match labeller expectations
  - Stop when test runs without import/attribute errors (test assertions may still fail)
  - Purpose: Identify and fix integration issues before final validation
  - _Requirements: 1.1_
  - _Leverage: pytest runner, existing test patterns_

### Task 7: Validate Loss Computation and Convergence

- [ ] 7. Fix loss computation and verify convergence behavior
  - Files: `tfmpe/estimators/training.py`, `test/test_estimators/test_e2e_training.py`
  - Run full E2E test: `python -m pytest test/test_estimators/test_e2e_training.py::TestE2ETrainingBottomUp -xvs`
  - Debug assertions:
    - If losses is wrong type/shape: Fix all_losses construction in loop
    - If losses are NaN: Check token creation (all keys present, shapes consistent)
    - If losses diverge catastrophically: Reduce learning rate in test setup or n_iter
    - If test passes but seems wrong: Verify loss values make sense (should decrease over iterations within each round)
  - Verify test_fit_bottom_up_loss_decreases passes (no 10x divergence per round)
  - Add assertion for losses list length: `len(all_losses) == n_rounds`
  - Purpose: Ensure training is numerically stable and converging
  - _Requirements: 1.2, 1.3_
  - _Leverage: cfm_loss() validation patterns_

### Task 8: Add Documentation and Comments

- [ ] 8. Add inline documentation and docstring enhancements
  - File: `tfmpe/estimators/training.py`
  - Add inline comments explaining:
    - Token creation for each round (why context vs params)
    - PRNG key splitting strategy
    - Difference between local likelihood and global posterior objectives
    - Non-jittable nature and why (Python loop over rounds)
  - Enhance docstring with:
    - Note about non-jittable behavior
    - Example usage section showing typical call pattern
    - Description of returned loss structure
  - Add section in docstring about when to use fit_bottom_up vs fit_fast (multi-round refinement scenario)
  - Purpose: Make implementation maintainable and usable
  - _Requirements: 4.1_
  - _Leverage: fit_fast() docstring as reference_

---

## Testing Approach

1. **Test-First**: Task 1 writes E2E test before implementation
2. **Iterative Debugging**: Tasks 3-5 implement incrementally; Task 6 runs test and fixes issues
3. **Validation**: Task 7 verifies loss behavior and convergence
4. **Integration**: Tasks verify end-to-end flow with real TFMPE and hierarchical Gaussian data

## Expected Implementation Complexity

- **Straightforward Sequential Logic**: No complex algorithms; reuse existing fit_fast and TFMPE methods
- **Token API Mastery Required**: Understanding Tokens.from_pytree(), decode_keys(), and Labeller is critical
- **PRNG Management**: Standard JAX pattern; split key per round and fit_fast call
- **Minimal New Code**: ~100-150 lines of fit_bottom_up implementation (rest is existing component reuse)
