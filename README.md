# ART Nest — local inheritance pilot

> **MIT-licensed source-only research preview.** The reusable Nest numerical merger, local CLI, synthetic tests and offline demo are open source. This is not the hosted service or an ART training engine.

Nest combines learning changes in two full-precision checkpoints descended from one common base. It performs CPU-local, streaming safetensors arithmetic; it is neither a model-training service nor an inference engine.

## What is included

- **Merge engine:** the bounded Nest safetensors implementation. Supports native BF16, F16 and F32 tensor files, matching tensor names, dimensions, precision, model configuration and tokenizer fingerprints, and allowlisted input-file fingerprints plus the output weight-file hash. Compatibility checks parsed configuration, tokenizer fingerprints and tensor inventory, not architecture loading or checkpoint completeness.
- **Local CLI:** typed inputs, explicit ownership/common-base attestation, three distinct source folders, no-overwrite child publication, isolated temporary staging and receipt verification. Linux and Windows publication paths; tested on Linux only. Other platforms or systems without a supported atomic no-replace rename fail closed.
- **Synthetic fixture generator/tests:** tiny four-coordinate numerical arrays; these are deliberately not inference-capable models. No real weights, personal records or model downloads.
- **Offline demo:** code-native geometric visual illustration with no network or backend. The animation is not an actual merge.
- **Nurturing notes:** a reproducible next-stage experiment protocol, not a claim that automatic ART training or inference is included.

## Setup and example

Python 3.10+ and NumPy installed from a trusted package source (no dependencies or model binaries are bundled). The synthetic qualification was run on Linux with Python 3.12.16 and NumPy 2.3.5; the demo test used Node.js 24.24.0. Windows has an intended no-replace publication implementation but was not tested. Run commands from this folder. A virtual environment is recommended; the only external runtime dependency is NumPy:

```sh
python -m venv .venv
# Linux
. .venv/bin/activate
# On Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Generate synthetic fixtures and run only the arithmetic:

```sh
python examples/make_fixture.py examples/generated
python -m art_nest --base examples/generated/base --mom examples/generated/parent-a --dad examples/generated/parent-b --out examples/generated/child --method average --attest-shared-base
python -m unittest discover -s tests -v
node tests/demo.test.cjs
```

For your own authorized full-precision checkpoints, store all real inputs, outputs, data, logs and receipts in private folders **outside the Git repository**, and pass their paths to the CLI; never commit model artifacts or personal records. Choose a **new** output folder. Both parents must actually descend from the exact original shared base. The CLI refuses to run without the attestation flag. It never downloads models, executes arbitrary model Python, loads pickle, runs inference or launches training. Do not feed untrusted model folders to this local pilot; it is not a hardened untrusted-upload service.

Browse `demo/index.html` locally to see the simulation. It cannot merge anything. Actual merging is via the CLI.

## Math and receipts

Let B be the common base checkpoint and M and D be the two parents. Let deviations be ΔM = M − B and ΔD = D − B. Then:

- Additive: C = B + ΔM + ΔD (retains each parent's full change unless they oppose).
- Average: C = B + (ΔM + ΔD)/2 (halves each contribution).

The implementation streams chunks, computes in FP32, re-encodes to the compatible common precision, rejects non-finite results and scans the written inventory. The compatibility check compares parsed model configuration (ignoring a few advisory metadata fields), tensor name/shape/precision/byte-length inventory, and tokenizer-file fingerprints; it does not instantiate an architecture, establish a complete checkpoint, or prove a loadable language model. It fingerprints allowlisted auxiliary files, safetensors weight files and the recognized shard index for each base and parent before and after processing. The receipt hashes the output `model.safetensors` only, not every copied auxiliary file or the entire output directory. It also records overlap, opposition and changed coordinate count in `nest-lineage.json`. This receipt is numerical lineage evidence, **not proof of actual ancestry, learning, correct behavior or semantic transfer**. Exact base ancestry is an owner attestation. Compute precision/rounding can affect apparent changes.

The tiny synthetic fixture has B=[1,2,3,4], M=[2,2,4,4], D=[1,5,2,4]. Additive gives [2,5,3,4], average [1.5,3.5,3,4]; one overlap has opposing changes. These arrays are test data, not a runnable language model.

## Bounds

The inherited engine enforces a pilot 3 GB weight-file limit per model, validates the supplied unquantized safetensors inventory and shard indices, and checks free storage. This structural check does not certify the inventory has all tensors required by a real architecture. It rejects adapter-only/quantized inputs; fold adapters using your own authorized training workflow first. No GGUF input, no weights or datasets in this release. No account or server, uploader, public hosting, authentication, cloud queue, family profile, saved model registry, or automated training is provided. Output publication uses a same-filesystem temporary directory and refuses overwrite, but cannot protect against adversarial same-user filesystem races or malicious input. Trusted local files only. No tested crash recovery, full-model inference validation, or whole-model behavioral test. No Windows qualification yet.

See `NURTURING.md` for the separate ART experimental workflow. See `LICENSE` for the MIT terms and `RELEASE-STATUS.md` for distribution boundaries.
