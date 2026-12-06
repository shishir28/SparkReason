## Implementation, tests, and runnable scripts

Follow the same working pattern as SparkLM:

| Location | Responsibility |
|---|---|
| src/spark_reason/ | Handcrafted implementations |
| tests/ | Automated pytest tests |
| scripts/ | Runnable demonstrations and experiments |
| notebooks/ | Optional exploration and visualisation |

Core logic belongs in src/spark_reason/. Scripts, tests, and notebooks
import that code rather than maintaining separate implementations.

### Workflow for each milestone

1. Choose a small function or component.
2. Write a few examples with known expected results.
3. Implement the component myself.
4. Add unit tests for normal cases and important edge cases.
5. Add a script that invokes the component and displays useful results.
6. Run the tests and script on DGX Spark.
7. Record observations before moving to the next component.

### Suggested file mapping

These are future files to create as each concept is implemented.
Do not generate empty implementations or tests in advance.

| Concept | Implementation | Unit tests | Runnable script |
|---|---|---|---|
| Device selection | device.py | test_device.py | environment_smoke.py |
| Text generation (greedy, EOS stop, streaming, stats) | generation.py | test_generation.py | generation_smoke.py |
| KV cache and model compilation | generation.py | test_generation.py | generation_smoke.py |
| Answer extraction | extraction.py | test_extraction.py | extraction_smoke.py |
| Normalization | normalization.py | test_normalization.py | normalization_smoke.py |
| Verification | verification.py | test_verification.py | verification_smoke.py |
| Sampling | sampling.py | test_sampling.py | sampling_smoke.py |
| Self-consistency voting | voting.py | test_voting.py | self_consistency_demo.py |
| Rule-based scoring | heuristic_scoring.py | test_heuristic_scoring.py | heuristic_scoring_smoke.py |
| Token probabilities | probabilities.py | test_probabilities.py | token_probabilities_smoke.py |
| Log-probability scoring | logprob_scoring.py | test_logprob_scoring.py | logprob_scoring_smoke.py |
| Self-refinement | refinement.py | test_refinement.py | self_refinement_demo.py |

Implementation filenames are relative to src/spark_reason/.
Test filenames are relative to tests/.
Script filenames are relative to scripts/.

### Unit test principles

- Use pytest.
- Keep ordinary unit tests small and deterministic.
- Use handcrafted strings and small tensors with known expected results.
- Check numerical values, shapes, and relevant invariants.
- Include malformed inputs and boundary cases where appropriate.
- Use floating-point tolerances for numerical comparisons.
- Avoid requiring model downloads or a loaded LLM for unit tests.
- Keep model-dependent and GPU integration checks separate.
- Run GPU checks explicitly on DGX Spark.
- Do not assert exact generated wording from a sampled model.

Examples of useful tests:

- Extraction handles nested braces and missing boxes.
- Normalization converts supported notation as intended.
- Verification accepts equivalent fractions and rejects incorrect values.
- Softmax probabilities sum to one along the vocabulary dimension.
- Top-p filtering retains the expected candidates for a small known distribution.
- Voting handles ties and missing answers according to a documented policy.
- Log-probability scoring excludes prompt and padding tokens.
- Refinement selection behaves correctly using predetermined candidate scores.

### Script principles

Each script should:

- Import its implementation from spark_reason.
- Have a main() function and a __main__ guard.
- Use a small example before scaling up.
- Print relevant inputs, outputs, shapes, or score contributions.
- Clearly report the device when performing model or tensor operations.
- Keep reusable logic in src/spark_reason/.
- Save generated experiment results under outputs/.

### Package setup

Add a minimal pyproject.toml with src-layout package discovery before
running scripts that import spark_reason.

Use an editable installation so scripts and tests import the same code.
Avoid adding sys.path modifications to individual files.

Verify DGX Spark-compatible dependencies before installing them.
Do not copy SparkLM's dependency list wholesale.

After package setup, example commands from the repository root are:

    python -m pytest tests/
    python -m pytest tests/test_extraction.py -q
    python scripts/extraction_smoke.py

These commands become runnable as the corresponding files are implemented.

### Updated milestone completion criteria

A code milestone is complete when:

- [ ] I can explain the implementation.
- [ ] Its meaningful unit tests pass.
- [ ] Its demonstration script runs on DGX Spark.
- [ ] I have inspected the results and recorded what I learned.