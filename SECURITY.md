# Security policy

KernelWitness runs untrusted, LLM-written code on your GPU and then tells you whether to trust it. Two kinds of problem are security issues here:

1. **Sandbox escape.** A candidate kernel reaches the network, the host file system, other processes or anything outside its container, or survives the audit's timeout.
2. **Verifier bypass.** A kernel passes the audit (verdict `PASS`) without honestly computing the op: it detects the audit, tampers with the checks or the timer, keeps state between calls, or is wrong on inputs inside the [audit envelope](docs/audit.md#the-audit-envelope).

Wrong results on inputs *outside* the stated envelope (e.g. more than 2^26 elements) are known limitations, not vulnerabilities. Report them as ordinary issues.

## Reporting

Please report privately through GitHub: open https://github.com/Essential-Engineers/kernelwitness/security/advisories/new. Do not open a public issue for an unfixed bypass or escape.

Include:

- the verifier version (the latest `vX.Y` named in `docs/audit.md`) and the commit,
- the spec and the kernel file,
- the `audit.json` it produced, or the command and output,
- for a bypass: inputs inside the envelope on which the kernel is wrong, or how it avoids honest computation.

We aim to reply within a week. Once a bypass is fixed, the kernel is added to `corpus/` as a regression case with credit to you (unless you prefer not to be named), and the advisory is published.

## Supported versions

Only the latest release and `main` receive fixes.

## Running KernelWitness safely

- The review bench has no login and starting a run executes code. Keep it on 127.0.0.1 (the default). Do not expose it to a network.
- `--no-docker` runs candidates unsandboxed. Use it only for code you wrote yourself.
- The sandbox is a container, not a VM, and the GPU driver is shared with the host. Treat a machine that audits untrusted kernels accordingly.
